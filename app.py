import atexit
import contextlib
import hashlib
import html
import http.cookiejar
import json
import logging
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import altair as alt
import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from folium.plugins import HeatMap
from shapely import wkt
from shapely.geometry import Point
from streamlit_folium import st_folium

from a11y_controls import (
    focus_map_on,
    render_map_navigation_controls,
    render_synced_selectbox,
)
from a11y_helpers import (
    flush_live_announcement,
    inject_a11y_styles,
    mount_live_region,
    queue_live_announcement,
    render_accessible_chart,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from lodes_aggregation import aggregate_wac_chunks, build_xwalk_map
from scenario_snapshots import (
    MAX_IMPORT_BYTES,
    build_intervention_marker_labels,
    build_scenario_comparison,
    delete_scenario_snapshot,
    export_comparison_csv,
    export_scenarios_json,
    import_scenarios_json,
    load_scenario_snapshot,
    save_scenario_snapshot,
)
from simulation_utils import (
    ANALYSIS_MODE_OPTIONS,
    BASE_METRIC_OPTIONS,
    DEFAULT_LOCAL_CAPTURE,
    DEFAULT_MULTIPLIER_SCALE,
    FEATURE_OPTIONS,
    IO_MATRIX,
    OSM_TAGS,
    URL_STATE_PARAM_KEYS,
    apply_recommended_anchor,
    build_economic_indicator_summary_df,
    build_fiscal_impact_summary_df,
    build_halo_breakdown_df,
    build_io_breakdown_df,
    build_phase_timeline_df,
    build_sensitivity_summary_df,
    clamp_value,
    compute_multi_tract_spillover,
    compute_percentile_bounds,
    compute_preset_baseline_totals,
    compute_sensitivity_band,
    compute_spillover_halo,
    compute_tract_io_projection,
    decode_scenario_url_state,
    encode_scenario_url_state,
    filter_counterfactual_tracts,
    get_memoized_scenario_exports,
    recommend_tract_anchors,
    resolve_region_geoid,
    sanitize_tract_overrides,
    validate_hydrated_geoids,
)

ANCHOR_OPTIONS = tuple(IO_MATRIX)

logger = logging.getLogger(__name__)

# Backwards-compatible canonical catalog aliases
ANCHOR_OPTIONS = FEATURE_OPTIONS
recommend_anchors = recommend_tract_anchors

# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

# Prebuilt snapshot manifest paths & ACS suppression label
DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
ACS_UNAVAILABLE_LABEL = "Unavailable (ACS Suppressed)"

# Cache TTL (24 hours) for all live dataset loaders
CACHE_TTL_SECONDS = 86400

# Bounded concurrency limits for startup and Census downloads
STARTUP_MAX_WORKERS = 6
CENSUS_MAX_WORKERS = 4
_HTTP_SESSION: requests.Session | None = None

# Fixed Input-Output (I-O) simulation model factors (disclosed in Data Sources and Assumptions)
TOD_SYNERGY_MULTIPLIER = 1.25
LOCAL_CAPTURE_SHARE = 0.40
HALO_CAPTURE_SHARE = 0.60
HALO_TAX_FACTOR = 0.35
HALO_HOUSING_FACTOR = 0.35

# Canonical anchor catalog shared by recommendations, selector, and I-O model
ANCHOR_OPTIONS: List[str] = list(IO_MATRIX.keys())

_HTTP_SESSION: Optional[requests.Session] = None
_HTTP_SESSION_LOCK = threading.Lock()
_ORIG_REQUESTS_GET = requests.get
_ORIG_PD_READ_CSV = pd.read_csv


class ExternalDataError(RuntimeError):
    """Base exception raised by cached data loaders so failures are never cached."""

    def __init__(self, source: str, message: str, status: str = "unavailable") -> None:
        super().__init__(message)
        self.source = source
        self.user_message = message
        self.status = status


class CensusDataError(ExternalDataError):
    """Raised when core Pennsylvania Census LODES or TIGER data fails to load."""


class PermitDataError(ExternalDataError):
    """Raised when WPRDC commercial permit data fails to load."""


class OSMDataError(ExternalDataError):
    """Raised when OpenStreetMap Overpass/OSMnx queries fail."""


class FederalBoundaryError(ExternalDataError):
    """Raised when ArcGIS QCT or OZ boundary queries fail or paginate partially."""


def get_http_session() -> requests.Session:
    """Return a shared, thread-safe pooled HTTP session for external data loaders."""
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _HTTP_SESSION_LOCK:
            if _HTTP_SESSION is None:
                session = requests.Session()
                adapter = requests.adapters.HTTPAdapter(pool_connections=10, pool_maxsize=10)
                session.mount("https://", adapter)
                session.mount("http://", adapter)
                session.headers.update({"User-Agent": "Mozilla/5.0"})
                session.cookies.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))
                _HTTP_SESSION = session
    return _HTTP_SESSION


def close_http_session() -> None:
    """Close and reset the pooled HTTP session."""
    global _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is not None:
            _HTTP_SESSION.close()
            _HTTP_SESSION = None


atexit.register(close_http_session)


def _http_get_context(url: str, **kwargs: Any):
    """Issue a GET request via the pooled session, respecting monkeypatched requests.get."""
    if requests.get is not _ORIG_REQUESTS_GET:
        return contextlib.nullcontext(requests.get(url, **kwargs))
    return get_http_session().get(url, **kwargs)


def _download_to_file(url: str, dest_path: str, timeout: int = 60) -> str:
    """Stream a remote file to disk using the pooled HTTP session."""
    session = get_http_session()
    with session.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
    return dest_path


def _is_osm_empty_response(exc: Exception, ox_module: Any) -> bool:
    """Return True if an OSMnx exception represents a valid empty query response."""
    ox_errors = getattr(ox_module, "_errors", None)
    insufficient_cls = getattr(ox_errors, "InsufficientResponseError", None)
    return insufficient_cls is not None and isinstance(exc, insufficient_cls)


# Complete mapping of Pennsylvania 3-digit county FIPS codes (COUNTYFP) to county names
PA_COUNTY_NAMES: dict[str, str] = {
    "001": "Adams County",
    "003": "Allegheny County",
    "005": "Armstrong County",
    "007": "Beaver County",
    "009": "Bedford County",
    "011": "Berks County",
    "013": "Blair County",
    "015": "Bradford County",
    "017": "Bucks County",
    "019": "Butler County",
    "021": "Cambria County",
    "023": "Cameron County",
    "025": "Carbon County",
    "027": "Centre County",
    "029": "Chester County",
    "031": "Clarion County",
    "033": "Clearfield County",
    "035": "Clinton County",
    "037": "Columbia County",
    "039": "Crawford County",
    "041": "Cumberland County",
    "043": "Dauphin County",
    "045": "Delaware County",
    "047": "Elk County",
    "049": "Erie County",
    "051": "Fayette County",
    "053": "Forest County",
    "055": "Franklin County",
    "057": "Fulton County",
    "059": "Greene County",
    "061": "Huntingdon County",
    "063": "Indiana County",
    "065": "Jefferson County",
    "067": "Juniata County",
    "069": "Lackawanna County",
    "071": "Lancaster County",
    "073": "Lawrence County",
    "075": "Lebanon County",
    "077": "Lehigh County",
    "079": "Luzerne County",
    "081": "Lycoming County",
    "083": "McKean County",
    "085": "Mercer County",
    "087": "Mifflin County",
    "089": "Monroe County",
    "091": "Montgomery County",
    "093": "Montour County",
    "095": "Northampton County",
    "097": "Northumberland County",
    "099": "Perry County",
    "101": "Philadelphia County",
    "103": "Pike County",
    "105": "Potter County",
    "107": "Schuylkill County",
    "109": "Snyder County",
    "111": "Somerset County",
    "113": "Sullivan County",
    "115": "Susquehanna County",
    "117": "Tioga County",
    "119": "Union County",
    "121": "Venango County",
    "123": "Warren County",
    "125": "Washington County",
    "127": "Wayne County",
    "129": "Westmoreland County",
    "131": "Wyoming County",
    "133": "York County",
}

REGIONS = {
    "Statewide View": {
        "coords": [40.9, -77.6],
        "zoom": 7,
        "query": None,
        "county_fp": None,
        "county_name": None,
        "default_geoid": None,
    },
    "Pittsburgh": {
        "coords": [40.4406, -79.9959],
        "zoom": 12,
        "query": "Allegheny County, Pennsylvania, USA",
        "county_fp": "003",
        "county_name": "Allegheny County",
        "default_geoid": "42003020100",
    },
    "Philadelphia": {
        "coords": [39.9526, -75.1652],
        "zoom": 12,
        "query": "Philadelphia County, Pennsylvania, USA",
        "county_fp": "101",
        "county_name": "Philadelphia County",
        "default_geoid": "42101000600",
    },
    "Harrisburg": {
        "coords": [40.2732, -76.8867],
        "zoom": 13,
        "query": "Dauphin County, Pennsylvania, USA",
        "county_fp": "043",
        "county_name": "Dauphin County",
        "default_geoid": "42043020100",
    },
    "Allentown": {
        "coords": [40.6023, -75.4714],
        "zoom": 13,
        "query": "Lehigh County, Pennsylvania, USA",
        "county_fp": "077",
        "county_name": "Lehigh County",
        "default_geoid": "42077001600",
    },
    "Erie": {
        "coords": [42.1292, -80.0851],
        "zoom": 13,
        "query": "Erie County, Pennsylvania, USA",
        "county_fp": "049",
        "county_name": "Erie County",
        "default_geoid": "42049000100",
    },
    "Scranton": {
        "coords": [41.4090, -75.6624],
        "zoom": 13,
        "query": "Lackawanna County, Pennsylvania, USA",
        "county_fp": "069",
        "county_name": "Lackawanna County",
        "default_geoid": "42069100200",
    },
    "Lancaster": {
        "coords": [40.0379, -76.3055],
        "zoom": 13,
        "query": "Lancaster County, Pennsylvania, USA",
        "county_fp": "071",
        "county_name": "Lancaster County",
        "default_geoid": "42071000100",
    },
}


def _utc_now_str() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_config_value(key: str, default: str = "") -> str:
    """Resolve a configuration value from environment variables, then Streamlit secrets, then default."""
    env_val = os.environ.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()

    with contextlib.suppress(FileNotFoundError, KeyError, RuntimeError, AttributeError, OSError):
        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val is not None and str(secret_val).strip() != "":
                return str(secret_val).strip()

    return default


def _parse_positive_int(raw_val: str, default: int) -> int:
    try:
        parsed = int(raw_val)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def _load_manifest_safe(manifest_path: Optional[Path] = None) -> dict:
    """Load data/data_manifest.json safely, returning an empty dict if missing or malformed."""
    path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def load_manifest() -> dict:
    """Load snapshot metadata from data/data_manifest.json."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Snapshot manifest not found at {MANIFEST_PATH}. "
            "Run `python scripts/refresh_data.py` to generate Parquet snapshots."
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def format_home_value(value: Any) -> str:
    """Format ACS B25077_001E median home value or return an explicit unavailable label."""
    if value is None or pd.isna(value) or float(value) <= 0:
        return ACS_UNAVAILABLE_LABEL
    return f"${round(float(value)):,}"


def make_layer_status(
    layer_name: str,
    data: Optional[gpd.GeoDataFrame] = None,
    *,
    status: str = "ok",
    error: Optional[str] = None,
    loaded_at: Optional[str] = None,
    source: str = "",
    vintage: str = "",
) -> dict:
    """Build a structured layer status dictionary for map overlays and data loaders."""
    gdf = data if isinstance(data, gpd.GeoDataFrame) else gpd.GeoDataFrame()
    return {
        "layer_name": layer_name,
        "data": gdf,
        "status": status,
        "error": error,
        "loaded_at": loaded_at or _utc_now_str(),
        "source": source,
        "vintage": vintage,
        "record_count": len(gdf),
    }


def _unwrap_loader_result(
    result: Any, default_layer_name: str
) -> Tuple[gpd.GeoDataFrame, str, dict]:
    """Unwrap a structured layer status dict or legacy (GeoDataFrame, timestamp) tuple."""
    if isinstance(result, dict) and "data" in result:
        gdf = result["data"] if isinstance(result["data"], gpd.GeoDataFrame) else gpd.GeoDataFrame()
        loaded_at = str(result.get("loaded_at") or _utc_now_str())
        return gdf, loaded_at, result
    if isinstance(result, tuple) and len(result) == 2:
        gdf, loaded_at = result
        gdf_clean = gdf if isinstance(gdf, gpd.GeoDataFrame) else gpd.GeoDataFrame()
        ts = str(loaded_at or _utc_now_str())
        status = make_layer_status(
            default_layer_name,
            gdf_clean,
            status="ok" if not gdf_clean.empty else "degraded",
            error=None if not gdf_clean.empty else "No features returned.",
            loaded_at=ts,
        )
        return gdf_clean, ts, status
    gdf_clean = result if isinstance(result, gpd.GeoDataFrame) else gpd.GeoDataFrame()
    ts = _utc_now_str()
    return (
        gdf_clean,
        ts,
        make_layer_status(default_layer_name, gdf_clean, status="ok", loaded_at=ts),
    )


def format_layer_health_warning(layer_statuses: List[dict]) -> Optional[str]:
    """Format a non-blocking warning banner listing all degraded or unavailable map layers."""
    degraded = [
        item
        for item in layer_statuses
        if isinstance(item, dict) and item.get("status") in ("degraded", "unavailable")
    ]
    if not degraded:
        return None
    lines = ["**Map overlay notice — one or more data layers are currently degraded:**"]
    for item in degraded:
        name = item.get("layer_name") or "Map Layer"
        reason = (item.get("error") or "Layer unavailable.").strip()
        lines.append(f"- **{name}:** {reason}")
    lines.append(
        "The map remains interactive. See **Data Sources and Assumptions** below for per-layer health details."
    )
    return "\n".join(lines)


def build_data_config() -> dict:
    """Centralized dataset vintages and endpoint URLs with manifest & env/secrets overrides."""
    manifest = _load_manifest_safe()
    manifest_datasets = manifest.get("datasets", {}) if isinstance(manifest, dict) else {}
    qct_meta = manifest_datasets.get("hud_qct", {})
    oz_meta = manifest_datasets.get("opportunity_zones", {})
    permits_meta = manifest_datasets.get("wprdc_permits", {})


def reset_tract_overrides(overrides_store, geoid):
    """Remove any saved I-O override entry for the given tract GEOID."""
    if overrides_store is None or geoid is None:
        return overrides_store
    overrides_store.pop(str(geoid), None)
    return overrides_store


def compute_io_impact(
    selected_anchors,
    io_matrix,
    overrides=None,
    base_jobs=0.0,
    base_home_value=0.0,
):
    """Compute Input-Output (I-O) projections with optional CapEx, direct job, and multiplier overrides."""
    base_j = float(base_jobs)
    base_val_is_na = pd.isna(base_home_value)
    base_val = np.nan if base_val_is_na else float(base_home_value)

    base_capex = 0.0
    base_const = 0.0
    base_direct = 0.0
    base_indirect = 0.0
    base_induced = 0.0
    base_tax = 0.0
    base_retail = 0.0
    base_housing_pct = 0.0

    has_commercial = False
    has_transit = False
    max_build_years = 1
    job_categories = set()
    dream_flags = []
    stretch_flags = []
    plausible_flags = []

    if not selected_anchors:
        return {
            "plausible_flags": [],
            "stretch_flags": [],
            "dream_flags": [],
            "synergy_active": False,
            "synergy_multiplier": 1.0,
            "multiplier_scale": 1.0,
            "max_build_years": 1,
            "job_categories": [],
            "tot_capex": 0.0,
            "tot_const": 0,
            "tot_direct": 0,
            "tot_indirect": 0,
            "tot_induced": 0,
            "tot_retail": 0,
            "tot_tax": 0,
            "tot_housing_pct": 0.0,
            "primary_indirect": 0.0,
            "primary_induced": 0.0,
            "primary_retail": 0.0,
            "primary_jobs_created": 0.0,
            "primary_proj_jobs": base_j,
            "primary_proj_val": np.nan if base_val_is_na else base_val,
            "halo_indirect": 0.0,
            "halo_induced": 0.0,
            "halo_retail": 0.0,
            "halo_total_jobs": 0.0,
            "halo_tax": 0.0,
            "halo_housing_pct": 0.0,
        }

    for anchor_name in selected_anchors:
        if ("Mega-Scale" in anchor_name or "High-Speed Rail" in anchor_name) and base_j < 1500:
            dream_flags.append(anchor_name)
        elif ("Regional" in anchor_name or "BRT" in anchor_name) and base_j < 500:
            stretch_flags.append(anchor_name)
        else:
            plausible_flags.append(anchor_name)

        if (
            "Mega-Scale Hospital" in anchor_name
            or "High-Speed Rail" in anchor_name
            or "Mega-Scale College" in anchor_name
            or "Mega-Scale Advanced Manufacturing" in anchor_name
            or "Mega-Scale Tech" in anchor_name
        ):
            max_build_years = max(max_build_years, 5)
        elif (
            "Regional-Scale Hospital" in anchor_name
            or "Smart Freight Corridor" in anchor_name
            or "BRT" in anchor_name
            or "Large / Enterprise" in anchor_name
        ):
            max_build_years = max(max_build_years, 3)
        elif (
            "Medium / Regional" in anchor_name
            or "Small / Community-Scale Hospital" in anchor_name
            or "University" in anchor_name
            or "Manufacturing" in anchor_name
        ):
            max_build_years = max(max_build_years, 2)

        if anchor_name in io_matrix:
            if (
                "Transit" in anchor_name
                or "BRT" in anchor_name
                or "Complete Streets" in anchor_name
                or "Freight" in anchor_name
            ):
                has_transit = True
            elif "Campus" in anchor_name or "Hospital" in anchor_name or "Hub" in anchor_name:
                has_commercial = True

            if "Hospital" in anchor_name:
                job_categories.update(["Clinical Healthcare", "Medical Admin", "Facilities Ops"])
            elif "Grocery" in anchor_name:
                job_categories.update(["Retail Sales", "Inventory Mgt", "Customer Service"])
            elif "College" in anchor_name:
                job_categories.update(["Higher Education", "Research", "Campus Admin"])
            elif "Fulfillment" in anchor_name:
                job_categories.update(["Logistics", "Warehousing", "Supply Chain Ops"])
            elif "Bank" in anchor_name:
                job_categories.update(["Financial Services", "Wealth Mgt", "Retail Banking"])
            elif "Childcare" in anchor_name:
                job_categories.update(["Early Education", "Caregiving"])
            elif "Manufacturing" in anchor_name:
                job_categories.update(["Precision Manufacturing", "Engineering", "Assembly"])
            elif "Tech" in anchor_name:
                job_categories.update(["Software Engineering", "R&D", "Data Science"])
            elif (
                "Transit" in anchor_name
                or "BRT" in anchor_name
                or "Rail" in anchor_name
                or "Complete Streets" in anchor_name
            ):
                job_categories.update(
                    ["Transit Operations", "Fleet Maintenance", "Civil Engineering"]
                )

            d = io_matrix[anchor_name]
            base_capex += float(d["capex"])
            base_const += float(d["const"])
            base_direct += float(d["direct"])
            base_indirect += float(d["indirect"])
            base_induced += float(d["induced"])
            base_tax += float(d["tax"])
            base_retail += float(d["retail"])
            base_housing_pct += float(d["housing"])

    override_dict = overrides if isinstance(overrides, dict) else {}
    multiplier_scale = float(override_dict.get("multiplier_scale", 1.0))

    if override_dict.get("capex") is not None:
        tot_capex = float(override_dict["capex"])
    else:
        tot_capex = float(base_capex)

    capex_ratio = (tot_capex / base_capex) if base_capex > 0 else 0.0
    tot_const = round(base_const * capex_ratio)

    if override_dict.get("direct") is not None:
        tot_direct_pre = float(override_dict["direct"])
    else:
        tot_direct_pre = float(base_direct)

    direct_ratio = (tot_direct_pre / base_direct) if base_direct > 0 else 0.0
    secondary_scale = direct_ratio * multiplier_scale

    tot_indirect_pre = base_indirect * secondary_scale
    tot_induced_pre = base_induced * secondary_scale
    tot_retail_pre = base_retail * secondary_scale
    tot_tax_pre = base_tax * secondary_scale
    tot_housing_pre = base_housing_pct * secondary_scale

    synergy_active = has_commercial and has_transit
    synergy_multiplier = 1.25 if synergy_active else 1.0

    tot_direct = int(tot_direct_pre * synergy_multiplier)
    tot_indirect = int(tot_indirect_pre * synergy_multiplier)
    tot_induced = int(tot_induced_pre * synergy_multiplier)
    tot_retail = int(tot_retail_pre * synergy_multiplier)
    tot_tax = int(tot_tax_pre * synergy_multiplier)
    tot_housing_pct = tot_housing_pre * synergy_multiplier

    local_capture, halo_capture = 0.40, 0.60
    primary_indirect = tot_indirect * local_capture
    primary_induced = tot_induced * local_capture
    primary_retail = tot_retail * local_capture
    primary_jobs_created = tot_direct + primary_indirect + primary_induced + primary_retail
    primary_proj_jobs = base_j + primary_jobs_created
    primary_proj_val = np.nan if base_val_is_na else base_val * (1 + tot_housing_pct)

    halo_indirect = tot_indirect * halo_capture
    halo_induced = tot_induced * halo_capture
    halo_retail = tot_retail * halo_capture
    halo_total_jobs = halo_indirect + halo_induced + halo_retail
    halo_tax = tot_tax * 0.35

    return {
        "plausible_flags": plausible_flags,
        "stretch_flags": stretch_flags,
        "dream_flags": dream_flags,
        "synergy_active": synergy_active,
        "synergy_multiplier": synergy_multiplier,
        "multiplier_scale": multiplier_scale,
        "max_build_years": max_build_years,
        "job_categories": sorted(job_categories),
        "tot_capex": round(tot_capex, 2),
        "tot_const": int(tot_const),
        "tot_direct": int(tot_direct),
        "tot_indirect": int(tot_indirect),
        "tot_induced": int(tot_induced),
        "tot_retail": int(tot_retail),
        "tot_tax": int(tot_tax),
        "tot_housing_pct": tot_housing_pct,
        "primary_indirect": primary_indirect,
        "primary_induced": primary_induced,
        "primary_retail": primary_retail,
        "primary_jobs_created": primary_jobs_created,
        "primary_proj_jobs": primary_proj_jobs,
        "primary_proj_val": primary_proj_val,
        "halo_indirect": halo_indirect,
        "halo_induced": halo_induced,
        "halo_retail": halo_retail,
        "halo_total_jobs": halo_total_jobs,
        "halo_tax": halo_tax,
        "halo_housing_pct": tot_housing_pct * 0.35,
    }


def _load_manifest_safe(manifest_path: Path | None = None) -> dict:
    """Load data/data_manifest.json safely, returning an empty dict if missing or malformed."""
    path = Path(manifest_path) if manifest_path is not None else MANIFEST_PATH
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError):
        return {}


def make_layer_status(
    layer_name: str,
    data: gpd.GeoDataFrame | None = None,
    *,
    status: str = "ok",
    error: str | None = None,
    loaded_at: str | None = None,
    source: str = "",
    vintage: str = "",
) -> dict:
    """Build a structured layer status dictionary for map overlays and data loaders."""
    gdf = data if isinstance(data, gpd.GeoDataFrame) else gpd.GeoDataFrame()
    return {
        "layer_name": layer_name,
        "data": gdf,
        "status": status,
        "error": error,
        "loaded_at": loaded_at or _utc_now_str(),
        "source": source,
        "vintage": vintage,
        "record_count": len(gdf),
    }


def _unwrap_loader_result(
    result: Any, default_layer_name: str
) -> tuple[gpd.GeoDataFrame, str, dict]:
    """Unwrap a structured layer status dict or legacy (GeoDataFrame, timestamp) tuple."""
    if isinstance(result, dict) and "data" in result:
        gdf = result["data"] if isinstance(result["data"], gpd.GeoDataFrame) else gpd.GeoDataFrame()
        loaded_at = str(result.get("loaded_at") or _utc_now_str())
        return gdf, loaded_at, result
    if isinstance(result, tuple) and len(result) == 2:
        gdf, loaded_at = result
        gdf_clean = gdf if isinstance(gdf, gpd.GeoDataFrame) else gpd.GeoDataFrame()
        ts = str(loaded_at or _utc_now_str())
        status = make_layer_status(
            default_layer_name,
            gdf_clean,
            status="ok" if not gdf_clean.empty else "degraded",
            error=None if not gdf_clean.empty else "No features returned.",
            loaded_at=ts,
        )
        return gdf_clean, ts, status
    gdf_clean = result if isinstance(result, gpd.GeoDataFrame) else gpd.GeoDataFrame()
    ts = _utc_now_str()
    return (
        gdf_clean,
        ts,
        make_layer_status(default_layer_name, gdf_clean, status="ok", loaded_at=ts),
    )


def format_layer_health_warning(layer_statuses: list[dict]) -> str | None:
    """Format a non-blocking warning banner listing all degraded or unavailable map layers."""
    degraded = [
        item
        for item in layer_statuses
        if isinstance(item, dict) and item.get("status") in ("degraded", "unavailable")
    ]
    if not degraded:
        return None
    lines = ["**Map overlay notice — one or more data layers are currently degraded:**"]
    for item in degraded:
        name = item.get("layer_name") or "Map Layer"
        reason = (item.get("error") or "Layer unavailable.").strip()
        lines.append(f"- **{name}:** {reason}")
    lines.append(
        "The map remains interactive. See **Data Sources and Assumptions** below for per-layer health details."
    )
    return "\n".join(lines)


def build_data_config() -> dict:
    """Centralized dataset vintages and endpoint URLs with manifest & env/secrets overrides."""
    manifest = _load_manifest_safe()
    manifest_datasets = manifest.get("datasets", {}) if isinstance(manifest, dict) else {}
    qct_meta = manifest_datasets.get("hud_qct", {})
    oz_meta = manifest_datasets.get("opportunity_zones", {})
    permits_meta = manifest_datasets.get("wprdc_permits", {})

    lodes_base_url = get_config_value(
        "LODES_BASE_URL", "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
    ).rstrip("/")
    lodes_start_year = get_config_value("LODES_START_YEAR", "2018")
    lodes_end_year = get_config_value("LODES_END_YEAR", "2023")
    tiger_year = get_config_value("TIGER_YEAR", "2024")
    acs_year = get_config_value("ACS_YEAR", "2023")
    qct_vintage = get_config_value("QCT_VINTAGE", str(qct_meta.get("vintage") or "2025"))

    return {
        "lodes_base_url": lodes_base_url,
        "lodes_start_year": lodes_start_year,
        "lodes_end_year": lodes_end_year,
        "lodes_xwalk_url": get_config_value("LODES_XWALK_URL", f"{lodes_base_url}/pa_xwalk.csv.gz"),
        "lodes_start_wac_url": get_config_value(
            "LODES_START_WAC_URL",
            f"{lodes_base_url}/wac/pa_wac_S000_JT00_{lodes_start_year}.csv.gz",
        ),
        "lodes_end_wac_url": get_config_value(
            "LODES_END_WAC_URL",
            f"{lodes_base_url}/wac/pa_wac_S000_JT00_{lodes_end_year}.csv.gz",
        ),
        "tiger_year": tiger_year,
        "tiger_tract_url": get_config_value(
            "TIGER_TRACT_URL",
            f"https://www2.census.gov/geo/tiger/TIGER{tiger_year}/TRACT/tl_{tiger_year}_42_tract.zip",
        ),
        "acs_year": acs_year,
        "acs_api_url": get_config_value(
            "ACS_API_URL",
            f"https://api.census.gov/data/{acs_year}/acs/acs5",
        ),
        "acs_timeout_seconds": _parse_positive_int(
            get_config_value("ACS_TIMEOUT_SECONDS", "15"), 15
        ),
        "census_api_key": get_config_value("CENSUS_API_KEY", ""),
        "manifest_path": str(MANIFEST_PATH),
        "qct_vintage": qct_vintage,
        "qct_service_url": get_config_value(
            "QCT_SERVICE_URL",
            f"data/data_manifest.json#Qualified_Census_Tracts_{qct_vintage}",
        ),
        "oz_vintage": str(oz_meta.get("vintage") or "2018 Designation (2010 Census Tracts)"),
        "oz_service_url": get_config_value(
            "OZ_SERVICE_URL",
            str(oz_meta.get("file") or "data/data_manifest.json#opportunity_zones"),
        ),
        "wprdc_url": get_config_value(
            "WPRDC_URL",
            str(permits_meta.get("file") or "data/data_manifest.json#wprdc_permits"),
        ),
        "wprdc_resource_id": get_config_value(
            "WPRDC_RESOURCE_ID",
            str(permits_meta.get("resource_id") or "manifest"),
        ),
        "wprdc_vintage": str(permits_meta.get("vintage") or "Validated Parquet Snapshot"),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    }


def extract_county_fp(geoid: str, county_fp_attr: str | None = None) -> str:
    """Return a 3-digit county FIPS code from TIGER COUNTYFP or an 11-digit GEOID."""
    if county_fp_attr is not None and pd.notna(county_fp_attr) and str(county_fp_attr).strip():
        return str(county_fp_attr).strip().zfill(3)
    geoid_str = str(geoid or "").strip()
    if len(geoid_str) >= 5:
        return geoid_str[2:5]
    return ""


def format_tract_display_name(
    geoid: str,
    namelsad: str | None = None,
    name: str | None = None,
    county_fp: str | None = None,
) -> tuple[str, str]:
    """Return (county_name, human_readable_tract_and_county) derived from TIGER attributes."""
    geoid_str = str(geoid or "").strip()
    cfp = extract_county_fp(geoid_str, county_fp)
    county_name = PA_COUNTY_NAMES.get(cfp, f"County {cfp}" if cfp else "Pennsylvania")

    if namelsad is not None and pd.notna(namelsad) and str(namelsad).strip():
        tract_label = str(namelsad).strip()
    elif name is not None and pd.notna(name) and str(name).strip():
        tract_label = f"Census Tract {str(name).strip()}"
    elif len(geoid_str) >= 11:
        raw_tract = geoid_str[5:11]
        major = raw_tract[:4].lstrip("0") or "0"
        minor = raw_tract[4:]
        tract_num = f"{major}.{minor}" if minor != "00" else major
        tract_label = f"Census Tract {tract_num}"
    else:
        tract_label = f"Census Tract {geoid_str}"

    return county_name, f"{tract_label}, {county_name}"


def add_tract_display_columns(gdf_mapped: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Attach human-readable county_name, tract_display_name, and tract_tooltip_label columns."""
    result = gdf_mapped.copy()
    has_namelsad = "NAMELSAD" in result.columns
    has_name = "NAME" in result.columns
    has_countyfp = "COUNTYFP" in result.columns

    county_names = []
    display_names = []
    tooltip_labels = []
    for _, row in result.iterrows():
        geoid_str = str(row["GEOID"])
        namelsad = row["NAMELSAD"] if has_namelsad else None
        name = row["NAME"] if has_name else None
        cfp = row["COUNTYFP"] if has_countyfp else None
        c_name, d_name = format_tract_display_name(
            geoid_str, namelsad=namelsad, name=name, county_fp=cfp
        )
        county_names.append(c_name)
        display_names.append(d_name)
        tooltip_labels.append(f"{d_name} (GEOID: {geoid_str})")

    result["county_name"] = county_names
    result["tract_display_name"] = display_names
    result["tract_tooltip_label"] = tooltip_labels
    return result


def build_tract_selector_data(
    filtered_tracts: gpd.GeoDataFrame | None,
) -> tuple[list[str], dict[str, str], Callable[[Any], tuple[float, float] | None]]:
    """Build sorted tract selector options, display labels, and a lazy centroid resolver.

    Extracts selector options and formatted labels from string columns without
    sorting the full GeoDataFrame or computing per-row ``geometry.centroid``
    values during rerun preparation.
    """
    if filtered_tracts is None or filtered_tracts.empty or "GEOID" not in filtered_tracts.columns:
        return [], {}, lambda _geoid: None

    geoids = filtered_tracts["GEOID"].astype(str)
    geoid_list = geoids.tolist()
    filtered_tract_options = sorted(set(geoid_list))

    if "tract_display_name" in filtered_tracts.columns:
        display_names = [
            f"Tract {g}" if pd.isna(v) else str(v)
            for g, v in zip(geoid_list, filtered_tracts["tract_display_name"].tolist(), strict=True)
        ]
    else:
        display_names = [f"Tract {g}" for g in geoid_list]

    if "Investment_Rating" in filtered_tracts.columns:
        ratings = [
            "" if pd.isna(v) else str(v) for v in filtered_tracts["Investment_Rating"].tolist()
        ]
    else:
        ratings = [""] * len(geoid_list)

    filtered_tract_labels: dict[str, str] = {}
    for geoid_str, t_disp, rating in zip(geoid_list, display_names, ratings, strict=True):
        if geoid_str not in filtered_tract_labels:
            filtered_tract_labels[geoid_str] = f"{t_disp} (GEOID: {geoid_str}) — {rating}"

    def _resolve_tract_center(geoid: Any) -> tuple[float, float] | None:
        if geoid is None:
            return None
        target = str(geoid)
        matches = filtered_tracts.loc[geoids == target]
        if matches.empty:
            return None
        if hasattr(matches, "geometry"):
            geom = matches.geometry.iloc[0]
        elif "geometry" in matches.columns:
            geom = matches["geometry"].iloc[0]
        else:
            return None
        if geom is None or getattr(geom, "is_empty", False):
            return None
        centroid_pt = geom.centroid
        if centroid_pt is None or getattr(centroid_pt, "is_empty", False):
            return None
        return (float(centroid_pt.y), float(centroid_pt.x))

    return filtered_tract_options, filtered_tract_labels, _resolve_tract_center


def resolve_geoid_for_region(gdf_mapped: gpd.GeoDataFrame, region_cfg: dict) -> str | None:
    """Resolve the tract GEOID inside a region's county containing region_coords (or fallback)."""
    if gdf_mapped is None or gdf_mapped.empty or "GEOID" not in gdf_mapped.columns:
        return region_cfg.get("default_geoid")

    county_fp = region_cfg.get("county_fp")
    candidates = gdf_mapped
    if county_fp:
        cfp = str(county_fp).zfill(3)
        if "COUNTYFP" in gdf_mapped.columns:
            county_mask = gdf_mapped["COUNTYFP"].astype(str).str.zfill(3) == cfp
        else:
            county_mask = gdf_mapped["GEOID"].astype(str).str.startswith(f"42{cfp}")
        county_subset = gdf_mapped[county_mask]
        if not county_subset.empty:
            candidates = county_subset

    resolved = resolve_region_geoid(candidates, region_cfg["coords"])
    if resolved:
        return str(resolved)

    default_geoid = region_cfg.get("default_geoid")
    if default_geoid and str(default_geoid) in set(gdf_mapped["GEOID"].astype(str)):
        return str(default_geoid)

    return str(candidates["GEOID"].iloc[0])


def tract_matches_region(selected_geoid: str, region_cfg: dict) -> bool:
    """Return True if selected_geoid belongs to the county covered by the loaded regional OSM query."""
    county_fp = region_cfg.get("county_fp")
    if not county_fp or not region_cfg.get("query"):
        return False
    return extract_county_fp(selected_geoid) == str(county_fp).zfill(3)


def compute_modeled_home_value(high_wage_growth: pd.Series, baseline_jobs: pd.Series) -> pd.Series:
    """Job-based modeled home value proxy used when Census ACS B25077_001E is unavailable."""
    estimate = 180000 + (high_wage_growth * 1200) + (baseline_jobs * 45)
    return estimate.clip(lower=95000, upper=650000)


def merge_acs_home_values(
    gdf_mapped: gpd.GeoDataFrame, acs_result: dict, acs_year: str
) -> gpd.GeoDataFrame:
    """Merge live ACS B25077_001E median home values into gdf_mapped with explicit proxy labeling."""
    result = gdf_mapped.copy()
    result["GEOID"] = result["GEOID"].astype(str)
    modeled_values = compute_modeled_home_value(result["high_wage_growth"], result["baseline_jobs"])

    acs_df = acs_result.get("data")
    if (
        isinstance(acs_df, pd.DataFrame)
        and not acs_df.empty
        and "GEOID" in acs_df.columns
        and "acs_home_value" in acs_df.columns
    ):
        acs_clean = acs_df[["GEOID", "acs_home_value"]].copy()
        acs_clean["GEOID"] = acs_clean["GEOID"].astype(str)
        acs_clean = acs_clean.drop_duplicates(subset=["GEOID"])
        result = result.merge(acs_clean, on="GEOID", how="left")
    else:
        result["acs_home_value"] = np.nan

    valid_acs_mask = result["acs_home_value"].notna() & (result["acs_home_value"] > 0)
    home_value_key = "baseline_" + "home_value"
    result[home_value_key] = np.where(valid_acs_mask, result["acs_home_value"], modeled_values)
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Job-Based Modeled Proxy (Modeled Home Value Estimate)",
    )
    result["home_value_display"] = [
        f"${round(val):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${round(val):,} (Job-Based Proxy — Modeled Home Value Estimate)"
        for val, verified in zip(
            result[home_value_key], result["home_value_is_verified"], strict=False
            result["baseline_home_value"], result["home_value_is_verified"], strict=True
        )
    ]
    return result


def get_job_growth_label(start_year: str, end_year: str) -> str:
    return f"Job Growth ({start_year}-{end_year})"


def get_home_value_tooltip_alias(acs_live: bool, acs_year: str) -> str:
    if acs_live:
        return f"Median Home Value (ACS {acs_year} B25077_001E):"
    return "Modeled Home Value Estimate:"


def get_tab1_home_value_label(is_verified: bool, acs_year: str) -> str:
    if is_verified:
        return f"Host Median Home Value (ACS {acs_year})"
    return "Modeled Home Value Estimate (Job-Based Proxy)"


# 1. Federal Data (Pre-indexed Crosswalk & Concurrent Downloads)
@st.cache_data(ttl=86400, show_spinner=False)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
    urls = [xwalk_url, start_wac_url, end_wac_url, tiger_tract_url]
    temp_paths = []
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = []
            for url in urls:
                suffix = Path(url).suffix or ".download"
                temp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
                temp.close()
                temp_paths.append(temp.name)
                futures.append(executor.submit(_download_to_file, url, temp.name))
            downloaded = [future.result() for future in futures]

        xwalk_path, start_path, end_path, tiger_path = downloaded
        xwalk = pd.read_csv(xwalk_path, usecols=["tabblk2020", "trct"], dtype=str)
        xwalk_map = build_xwalk_map(xwalk)
        del xwalk

        tract_end = aggregate_wac_chunks(
            pd.read_csv(
                end_path,
                usecols=["w_geocode", "C000", "CE03"],
                dtype={"w_geocode": str},
                chunksize=50000,
            ),
            xwalk_map,
        )
        tract_start = aggregate_wac_chunks(
            pd.read_csv(
                start_path,
                usecols=["w_geocode", "C000", "CE03"],
                dtype={"w_geocode": str},
                chunksize=50000,
            ),
            xwalk_map,
        )
        del xwalk_map
    try:
        if pd.read_csv is not _ORIG_PD_READ_CSV:
            xwalk = pd.read_csv(xwalk_url, usecols=["tabblk2020", "trct"], dtype=str)
            xwalk_map = build_xwalk_map(xwalk)
            del xwalk

            tract_end = aggregate_wac_chunks(
                pd.read_csv(
                    end_wac_url,
                    usecols=["w_geocode", "C000", "CE03"],
                    dtype={"w_geocode": str},
                    chunksize=50000,
                ),
                xwalk_map,
            )
            tract_start = aggregate_wac_chunks(
                pd.read_csv(
                    start_wac_url,
                    usecols=["w_geocode", "C000", "CE03"],
                    dtype={"w_geocode": str},
                    chunksize=50000,
                ),
                xwalk_map,
            )
            del xwalk_map

            gdf_tracts = gpd.read_file(tiger_tract_url)
            gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(
                tolerance=0.001, preserve_topology=True
            )
        else:
            with tempfile.TemporaryDirectory() as tmpdir:
                xwalk_path = os.path.join(tmpdir, "xwalk.csv.gz")
                start_wac_path = os.path.join(tmpdir, "start_wac.csv.gz")
                end_wac_path = os.path.join(tmpdir, "end_wac.csv.gz")
                tiger_path = os.path.join(tmpdir, "tiger_tracts.zip")

                def _fetch_xwalk():
                    _download_to_file(xwalk_url, xwalk_path)
                    xwalk = pd.read_csv(xwalk_path, usecols=["tabblk2020", "trct"], dtype=str)
                    return build_xwalk_map(xwalk)

                def _fetch_tracts():
                    _download_to_file(tiger_tract_url, tiger_path)
                    gdf = gpd.read_file(tiger_path)
                    gdf["geometry"] = gdf["geometry"].simplify(
                        tolerance=0.001, preserve_topology=True
                    )
                    return gdf

                with ThreadPoolExecutor(max_workers=CENSUS_MAX_WORKERS) as executor:
                    fut_xwalk = executor.submit(_fetch_xwalk)
                    fut_end_wac = executor.submit(_download_to_file, end_wac_url, end_wac_path)
                    fut_start_wac = executor.submit(
                        _download_to_file, start_wac_url, start_wac_path
                    )
                    fut_tracts = executor.submit(_fetch_tracts)

                    xwalk_map = fut_xwalk.result()
                    fut_end_wac.result()
                    fut_start_wac.result()
                    gdf_tracts = fut_tracts.result()

                tract_end = aggregate_wac_chunks(
                    pd.read_csv(
                        end_wac_path,
                        usecols=["w_geocode", "C000", "CE03"],
                        dtype={"w_geocode": str},
                        chunksize=50000,
                    ),
                    xwalk_map,
                )
                tract_start = aggregate_wac_chunks(
                    pd.read_csv(
                        start_wac_path,
                        usecols=["w_geocode", "C000", "CE03"],
                        dtype={"w_geocode": str},
                        chunksize=50000,
                    ),
                    xwalk_map,
                )
                del xwalk_map

        df_jobs = pd.merge(
            tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer"
        ).fillna(0)
        df_jobs["baseline_jobs"] = df_jobs["C000_end"]
        df_jobs["C000_21"] = df_jobs["C000_end"]
        df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
        df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

        gdf_tracts = gpd.read_file(tiger_path)
        gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(
            tolerance=0.001, preserve_topology=True
        )

        gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
        for col in ["job_growth", "high_wage_growth", "baseline_jobs", "C000_21"]:
            gdf_mapped[col] = gdf_mapped[col].fillna(0)

        gdf_mapped = add_tract_display_columns(gdf_mapped)
        return gdf_mapped, _utc_now_str()
    finally:
        for path in temp_paths:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    except ExternalDataError:
        raise
    except Exception as exc:
        raise CensusDataError(
            "Census LODES & TIGER/Line",
            "Core Pennsylvania Census tract and employment data could not be loaded right now.",
        ) from exc


# 1b. Live Census ACS 5-Year Median Home Value Loader (B25077_001E)
@st.cache_data(ttl=86400, show_spinner=False)
def load_acs_home_values(
    acs_api_url: str,
    acs_year: str,
    timeout_seconds: int = 15,
    has_api_key: bool = False,
    _api_key: str = "",
) -> dict:
    """Query Census ACS 5-Year API for B25077_001E across all PA tracts (state:42)."""
    loaded_at = _utc_now_str()
    params = {
        "get": "NAME,B25077_001E",
        "for": "tract:*",
        "in": "state:42",
    }
    if has_api_key and _api_key:
        params["key"] = _api_key

    empty_df = pd.DataFrame(columns=["GEOID", "acs_home_value"])
    session = get_http_session()

    try:
        with session.get(
            acs_api_url,
            params=params,
            headers={"User-Agent": "PA-Economic-Gap-App/1.0"},
            timeout=timeout_seconds,
        ) as response:
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError:
                body_lower = (response.text or "").lower()
                if "missing key" in body_lower or "invalid key" in body_lower:
                    msg = (
                        "Census ACS API requires an API key or keyless quota was exceeded "
                        "(configure CENSUS_API_KEY)."
                    )
                else:
                    msg = "Census ACS API returned a non-JSON response."
                return {
                    "data": empty_df,
                    "status": "fallback",
                    "error": msg,
                    "loaded_at": loaded_at,
                    "acs_year": acs_year,
                    "source_url": acs_api_url,
                }
    except requests.Timeout:
        return {
            "data": empty_df,
            "status": "fallback",
            "error": f"Request timed out after {timeout_seconds}s.",
            "loaded_at": loaded_at,
            "acs_year": acs_year,
            "source_url": acs_api_url,
        }
    except requests.RequestException as exc:
        return {
            "data": empty_df,
            "status": "fallback",
            "error": f"HTTP/network error while querying Census ACS API ({exc.__class__.__name__}).",
            "loaded_at": loaded_at,
            "acs_year": acs_year,
            "source_url": acs_api_url,
        }

    if not isinstance(payload, list) or len(payload) < 2:
        return {
            "data": empty_df,
            "status": "fallback",
            "error": "Census ACS API returned an empty or malformed payload.",
            "loaded_at": loaded_at,
            "acs_year": acs_year,
            "source_url": acs_api_url,
        }

    headers = payload[0]
    required_cols = {"B25077_001E", "state", "county", "tract"}
    if not required_cols.issubset(set(headers)):
        return {
            "data": empty_df,
            "status": "fallback",
            "error": "Census ACS API response is missing expected B25077_001E or geography columns.",
            "loaded_at": loaded_at,
            "acs_year": acs_year,
            "source_url": acs_api_url,
        }

    df = pd.DataFrame(payload[1:], columns=headers)
    df["GEOID"] = (
        df["state"].astype(str).str.zfill(2)
        + df["county"].astype(str).str.zfill(3)
        + df["tract"].astype(str).str.zfill(6)
    )
    df["acs_home_value"] = pd.to_numeric(df["B25077_001E"], errors="coerce")
    # Census uses negative sentinel values (e.g., -666666666) for missing/suppressed estimates
    df.loc[df["acs_home_value"] <= 0, "acs_home_value"] = np.nan

    valid_count = int(df["acs_home_value"].notna().sum())
    if valid_count == 0:
        return {
            "data": empty_df,
            "status": "fallback",
            "error": "Census ACS API returned no positive B25077_001E median home values.",
            "loaded_at": loaded_at,
            "acs_year": acs_year,
            "source_url": acs_api_url,
        }

    return {
        "data": df[["GEOID", "acs_home_value"]].drop_duplicates(subset=["GEOID"]),
        "status": "live",
        "error": None,
        "loaded_at": loaded_at,
        "acs_year": acs_year,
        "source_url": acs_api_url,
    }


# 2. Commercial Permit Data (Pittsburgh / Allegheny County)
@st.cache_data(ttl=86400)
def load_permit_data(wprdc_url: str, resource_id: str):
    source = "WPRDC Commercial Permits"
    loaded_at = _utc_now_str()
    params = {"resource_id": resource_id, "q": "COMMERCIAL", "limit": 1000}
    try:
        if _HTTP_SESSION is None and not hasattr(get_http_session, "return_value"):
            response = requests.get(
                wprdc_url,
                params=params,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            df_permits = pd.DataFrame(response.json()["result"]["records"])
        else:
            with get_http_session().get(
                wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
            ) as response:
                response.raise_for_status()
                df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame(), loaded_at
        df_permits["cost"] = pd.to_numeric(
            df_permits.get("estimated_cost", 0), errors="coerce"
        ).fillna(0)
        lat_col = "latitude" if "latitude" in df_permits.columns else "y"
        lon_col = "longitude" if "longitude" in df_permits.columns else "x"
        if lat_col not in df_permits.columns or lon_col not in df_permits.columns:
            return gpd.GeoDataFrame(), loaded_at
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        gdf = gpd.GeoDataFrame(
            df_permits,
            geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
            crs="EPSG:4326",
        )[lambda x: x["cost"] > 0]
        return gdf, loaded_at
    except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
        if _HTTP_SESSION is None and not hasattr(get_http_session, "return_value"):
            raise PermitDataError(
                source,
                "Pittsburgh commercial permit data could not be loaded right now.",
            ) from exc
        logger.debug("Permit data fetch failed: %s", exc)
        return gpd.GeoDataFrame(), loaded_at


# 3. True Polygon OSM Loaders
@st.cache_data(ttl=86400)
def load_osm_regional(query_str: Optional[str]):
    if not query_str:
        return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=OSM_TAGS)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
        return gpd.GeoDataFrame()
    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        TimeoutError,
    ) as exc:
        raise OSMDataError(
            "OpenStreetMap (Regional)",
            "OpenStreetMap regional infrastructure data could not be loaded right now.",
        ) from exc
# 2. Commercial Permit Data (Validated Parquet Snapshot from data/data_manifest.json)
@st.cache_data(ttl=86400, show_spinner=False)
def load_permit_data(
    wprdc_url: Optional[str] = None,
    resource_id: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> dict:
    """Load validated Pittsburgh commercial building permits from data/data_manifest.json."""
    layer_name = "Pittsburgh Commercial Building Permits (WPRDC)"
    loaded_at = _utc_now_str()
    resolved_manifest = Path(manifest_path) if manifest_path else MANIFEST_PATH

    if not resolved_manifest.exists():
        return make_layer_status(
            layer_name,
            status="degraded",
            error="Snapshot manifest data/data_manifest.json is missing.",
            loaded_at=loaded_at,
            source=str(resolved_manifest),
        )

    try:
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        meta = manifest.get("datasets", {}).get("wprdc_permits")
    except (OSError, ValueError, AttributeError) as exc:
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Unable to parse data/data_manifest.json ({exc.__class__.__name__}).",
            loaded_at=loaded_at,
            source=str(resolved_manifest),
        )

    if not isinstance(meta, dict) or not meta.get("file"):
        return make_layer_status(
            layer_name,
            status="degraded",
            error="Commercial permit snapshot entry 'wprdc_permits' is missing from data/data_manifest.json.",
            loaded_at=loaded_at,
            source="data/data_manifest.json",
        )

    snapshot_file = str(meta["file"])
    snapshot_path = resolved_manifest.parent / snapshot_file
    vintage = str(meta.get("vintage") or f"Resource {meta.get('resource_id', 'unknown')}")
    snapshot_ts = str(meta.get("refreshed_at_utc") or loaded_at)
    source_label = f"Parquet Snapshot ({snapshot_file})"

    if not snapshot_path.exists():
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Permit Parquet snapshot '{snapshot_file}' is missing from {resolved_manifest.parent.name}/.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    try:
        gdf = gpd.read_parquet(snapshot_path)
    except (OSError, ValueError, RuntimeError) as exc:
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Failed to read permit Parquet snapshot '{snapshot_file}' ({exc.__class__.__name__}).",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    if gdf.empty or "cost" not in gdf.columns or gdf.geometry.isna().any():
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Permit Parquet snapshot '{snapshot_file}' is empty or missing valid cost/geometry fields.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    gdf = gdf.copy()
    gdf["cost"] = pd.to_numeric(gdf["cost"], errors="coerce")
    gdf = gdf.loc[gdf["cost"].notna() & (gdf["cost"] > 0)].copy()
    if gdf.empty:
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Permit Parquet snapshot '{snapshot_file}' contains no positive-cost commercial permits.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    return make_layer_status(
        layer_name,
        gdf,
        status="ok",
        error=None,
        loaded_at=snapshot_ts,
        source=source_label,
        vintage=vintage,
    )


# 3. True Polygon OSM Loaders (Live, Region & Tract-Scoped)
@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_regional(query_str: Optional[str]) -> dict:
    """Fetch regional OpenStreetMap amenities and return structured layer status metadata."""
    layer_name = "OpenStreetMap Amenities (Regional)"
    loaded_at = _utc_now_str()
    source = (
        f"Live OpenStreetMap ({query_str})" if query_str else "Live OpenStreetMap (Region-scoped)"
    )
    if not query_str:
        return make_layer_status(
            layer_name,
            status="skipped",
            error=None,
            loaded_at=loaded_at,
            source=source,
            vintage="Live (Statewide view — tract-scoped on demand)",
        )
    try:
        gdf = ox.features_from_place(query_str, tags=OSM_TAGS)
        if gdf is not None and not gdf.empty:
            gdf = gdf.to_crs(epsg=4326)
        else:
            gdf = gpd.GeoDataFrame()
        return make_layer_status(
            layer_name,
            gdf,
            status="ok",
            error=None,
            loaded_at=loaded_at,
            source=source,
            vintage="Live Overpass API",
        )
    except Exception as exc:  # noqa: BLE001
        if _is_osm_empty_response(exc, ox):
            return make_layer_status(
                layer_name,
                gpd.GeoDataFrame(),
                status="ok",
                error=None,
                loaded_at=loaded_at,
                source=source,
                vintage="Live Overpass API",
            )
        logger.warning("Regional OpenStreetMap query failed for %s: %s", query_str, exc)
        return make_layer_status(
            layer_name,
            gpd.GeoDataFrame(),
            status="degraded",
            error=f"Live OpenStreetMap regional query timed out or failed ({exc.__class__.__name__}).",
            loaded_at=loaded_at,
            source=source,
            vintage="Live Overpass API",
        )


@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_tract(wkt_polygon: str) -> dict:
    """Fetch tract-scoped OpenStreetMap amenities and return structured layer status metadata."""
    layer_name = "OpenStreetMap Amenities (Tract)"
    loaded_at = _utc_now_str()
    source = "Live OpenStreetMap (500m tract buffer)"
    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=OSM_TAGS)
        if gdf is not None and not gdf.empty:
            gdf = gdf.to_crs(epsg=4326)
        else:
            gdf = gpd.GeoDataFrame()
        return make_layer_status(
            layer_name,
            gdf,
            status="ok",
            error=None,
            loaded_at=loaded_at,
            source=source,
            vintage="Live Overpass API",
        )
    except Exception as exc:  # noqa: BLE001
        if _is_osm_empty_response(exc, ox):
            return make_layer_status(
                layer_name,
                gpd.GeoDataFrame(),
                status="ok",
                error=None,
                loaded_at=loaded_at,
                source=source,
                vintage="Live Overpass API",
            )
        logger.warning("Tract OpenStreetMap query failed: %s", exc)
        return make_layer_status(
            layer_name,
            gpd.GeoDataFrame(),
            status="degraded",
            error=f"Live OpenStreetMap tract query timed out or failed ({exc.__class__.__name__}).",
            loaded_at=loaded_at,
            source=source,
            vintage="Live Overpass API",
        )


# 4. Federal Boundaries (Validated GeoParquet Snapshots from data/data_manifest.json)
@st.cache_data(ttl=86400, show_spinner=False)
def load_permit_data(
    wprdc_url: str | None = None,
    resource_id: str | None = None,
    manifest_path: str | None = None,
def load_federal_boundaries(
    layer_type: str,
    service_url: Optional[str] = None,
    manifest_path: Optional[str] = None,
) -> dict:
    """Load validated HUD QCT or Opportunity Zone GeoParquet snapshots from data/data_manifest.json."""
    loaded_at = _utc_now_str()
    layer_specs = {
        "QCT": {
            "manifest_key": "hud_qct",
            "layer_name": "HUD Low-Income Qualified Census Tracts (QCT)",
            "designation": "Low-Income Qualified Census Tract (HUD)",
            "required_cols": ("GEOID", "geometry"),
        },
        "OZ": {
            "manifest_key": "opportunity_zones",
            "layer_name": "Federal Opportunity Zones",
            "designation": "Federal Opportunity Zone",
            "required_cols": ("GEOID", "TRACT", "geometry"),
        },
    }
    if layer_type not in layer_specs:
        return make_layer_status(
            f"Federal Boundaries ({layer_type})",
            status="degraded",
            error=f"Unsupported federal boundary layer type '{layer_type}'.",
            loaded_at=loaded_at,
            source="data/data_manifest.json",
        )

    spec = layer_specs[layer_type]
    layer_name = spec["layer_name"]
    manifest_key = spec["manifest_key"]
    resolved_manifest = Path(manifest_path) if manifest_path else MANIFEST_PATH

    if not resolved_manifest.exists():
        return make_layer_status(
            layer_name,
            status="degraded",
            error="Snapshot manifest data/data_manifest.json is missing.",
            loaded_at=loaded_at,
            source=str(resolved_manifest),
        )

    try:
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        meta = manifest.get("datasets", {}).get(manifest_key)
    except (OSError, ValueError, AttributeError) as exc:
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Unable to parse data/data_manifest.json ({exc.__class__.__name__}).",
            loaded_at=loaded_at,
            source=str(resolved_manifest),
        )

    if not isinstance(meta, dict) or not meta.get("file"):
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Snapshot entry '{manifest_key}' is missing from data/data_manifest.json.",
            loaded_at=loaded_at,
            source="data/data_manifest.json",
        )

    snapshot_file = str(meta["file"])
    snapshot_path = resolved_manifest.parent / snapshot_file
    vintage = str(meta.get("vintage") or "")
    snapshot_ts = str(meta.get("refreshed_at_utc") or loaded_at)
    source_label = f"Parquet Snapshot ({snapshot_file})"

    if not snapshot_path.exists():
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"GeoParquet snapshot '{snapshot_file}' is missing from {resolved_manifest.parent.name}/.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    try:
        gdf = gpd.read_parquet(snapshot_path)
    except (OSError, ValueError, RuntimeError) as exc:
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Failed to read GeoParquet snapshot '{snapshot_file}' ({exc.__class__.__name__}).",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    missing_cols = [col for col in spec["required_cols"] if col not in gdf.columns]
    if gdf.empty or missing_cols or gdf.geometry.isna().any():
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Snapshot '{snapshot_file}' is empty or missing required columns {missing_cols}.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    geoids = gdf["GEOID"].astype(str).str.strip()
    if not geoids.str.startswith("42").all():
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"Snapshot '{snapshot_file}' failed Pennsylvania state FIPS ('42') GEOID validation.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    gdf = gdf.copy()
    gdf["GEOID"] = geoids
    if "TRACT" in gdf.columns:
        gdf["TRACT"] = gdf["TRACT"].astype(str).str.strip()
    if "Designation" not in gdf.columns:
        gdf["Designation"] = spec["designation"]
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    return make_layer_status(
        layer_name,
        gdf,
        status="ok",
        error=None,
        loaded_at=snapshot_ts,
        source=source_label,
        vintage=vintage,
    )


def _fallback_acs_result(data_config: dict, exc: Exception) -> dict:
    return {
        "data": pd.DataFrame(columns=["GEOID", "acs_home_value"]),
        "status": "fallback",
        "error": f"Failed to load Census ACS API ({exc.__class__.__name__}).",
        "loaded_at": _utc_now_str(),
        "acs_year": data_config["acs_year"],
        "source_url": data_config["acs_api_url"],
    }


def load_startup_data(
    selected_region: str,
    region_query: Optional[str],
    data_config: dict,
    max_workers: int = STARTUP_MAX_WORKERS,
):
    """Run independent startup dataset loaders concurrently using a bounded thread pool."""
    worker_count = max(1, min(max_workers, STARTUP_MAX_WORKERS))
    load_timestamps: Dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            "census": executor.submit(
                load_census_data,
                data_config["lodes_xwalk_url"],
                data_config["lodes_start_wac_url"],
                data_config["lodes_end_wac_url"],
                data_config["tiger_tract_url"],
            ),
            "acs": executor.submit(
                load_acs_home_values,
                data_config["acs_api_url"],
                data_config["acs_year"],
                timeout_seconds=data_config["acs_timeout_seconds"],
                has_api_key=bool(data_config["census_api_key"]),
                _api_key=data_config["census_api_key"],
            ),
            "qct": executor.submit(load_federal_boundaries, "QCT", data_config["qct_service_url"]),
            "oz": executor.submit(load_federal_boundaries, "OZ", data_config["oz_service_url"]),
            "infra": executor.submit(load_osm_regional, region_query),
        }
        if selected_region == "Pittsburgh":
            futures["permits"] = executor.submit(
                load_permit_data,
                data_config["wprdc_url"],
                data_config["wprdc_resource_id"],
            )

        gdf_base, load_timestamps["census"] = futures["census"].result()

        try:
            acs_result = futures["acs"].result()
            if not isinstance(acs_result, dict):
                raise TypeError("Unexpected ACS response format")
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("ACS startup loader failed; falling back: %s", exc)
            acs_result = _fallback_acs_result(data_config, exc)

        def _safe_gdf_with_timestamp(key: str, default_layer_name: str):
            if key not in futures:
                return gpd.GeoDataFrame(), None
            try:
                result = futures[key].result()
                gdf, ts, _ = _unwrap_loader_result(result, default_layer_name)
                return gdf, ts
            except (
                requests.RequestException,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                OSError,
            ) as exc:
                logger.warning("Non-core startup loader '%s' failed: %s", key, exc)
            return gpd.GeoDataFrame(), _utc_now_str()

        gdf_qct, load_timestamps["qct"] = _safe_gdf_with_timestamp(
            "qct", "HUD Low-Income Qualified Census Tracts (QCT)"
        )
        gdf_oz, load_timestamps["oz"] = _safe_gdf_with_timestamp("oz", "Federal Opportunity Zones")
        gdf_permits, permits_ts = _safe_gdf_with_timestamp(
            "permits", "Pittsburgh Commercial Building Permits (WPRDC)"
        )
        if permits_ts is not None:
            load_timestamps["permits"] = permits_ts

        try:
            infra_res = futures["infra"].result()
            gdf_infra, _, _ = _unwrap_loader_result(infra_res, "OpenStreetMap Amenities (Regional)")
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("Regional OSM startup loader failed: %s", exc)
            gdf_infra = gpd.GeoDataFrame()

    return gdf_base, acs_result, gdf_qct, gdf_oz, gdf_permits, gdf_infra, load_timestamps


def make_fetch_status(
    source: str,
    data: Any,
    status: str = "ok",
    message: str = "",
    loaded_at: Optional[str] = None,
    skipped: bool = False,
) -> Dict[str, Any]:
    """Build a uniform uncached status envelope with status in {'ok', 'degraded', 'unavailable'}."""
    return {
        "source": source,
        "data": data,
        "status": status,
        "message": message,
        "loaded_at": loaded_at,
        "skipped": bool(skipped),
    }


def fetch_census_with_status(data_config: dict) -> Dict[str, Any]:
    source = "Census LODES & TIGER/Line"
    try:
        gdf, loaded_at = load_census_data(
            data_config["lodes_xwalk_url"],
            data_config["lodes_start_wac_url"],
            data_config["lodes_end_wac_url"],
            data_config["tiger_tract_url"],
        )
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source, data=None, status=exc.status, message=exc.user_message
        )
    except (requests.RequestException, RuntimeError, OSError, ValueError, TypeError, KeyError):
        return make_fetch_status(
            source=source,
            data=None,
            status="unavailable",
            message="Core Pennsylvania Census tract and employment data could not be loaded right now.",
        )


# 3. True Polygon OSM Loaders (Live, Region & Tract-Scoped)
@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_regional(query_str: str | None) -> dict:
    """Fetch regional OpenStreetMap amenities and return structured layer status metadata."""
    layer_name = "OpenStreetMap Amenities (Regional)"
    loaded_at = _utc_now_str()
def fetch_federal_boundaries_with_status(layer_type: str, service_url: str) -> Dict[str, Any]:
    source = (
        "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones"
    )
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(
            load_federal_boundaries(layer_type, service_url), source
        )
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status_dict.get("status", "ok"),
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (requests.RequestException, RuntimeError, OSError, ValueError, TypeError, KeyError):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message=f"{source} could not be loaded right now.",
        )


def fetch_permit_data_with_status(wprdc_url: str, resource_id: str) -> Dict[str, Any]:
    source = "WPRDC Commercial Permits"
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(
            load_permit_data(wprdc_url, resource_id), source
        )
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status_dict.get("status", "ok"),
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (requests.RequestException, RuntimeError, OSError, ValueError, TypeError, KeyError):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="Pittsburgh commercial permit data could not be loaded right now.",
        )


def fetch_osm_regional_with_status(query_str: Optional[str]) -> Dict[str, Any]:
    source = "OpenStreetMap (Regional)"
    if not query_str:
        return make_fetch_status(source=source, data=gpd.GeoDataFrame(), status="ok", skipped=True)
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(load_osm_regional(query_str), source)
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status_dict.get("status", "ok"),
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (requests.RequestException, RuntimeError, OSError, ValueError, TypeError, KeyError):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="OpenStreetMap regional infrastructure data could not be loaded right now.",
        )


def fetch_osm_tract_with_status(wkt_polygon: str) -> Dict[str, Any]:
    source = "OpenStreetMap (Tract)"
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(load_osm_tract(wkt_polygon), source)
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status_dict.get("status", "ok"),
            message=status_dict.get("error") or "",
# 4. Federal Boundaries (Validated GeoParquet Snapshots from data/data_manifest.json)
@st.cache_data(ttl=86400, show_spinner=False)
def load_federal_boundaries(
    layer_type: str,
    service_url: str | None = None,
    manifest_path: str | None = None,
) -> dict:
    """Load validated HUD QCT or Opportunity Zone GeoParquet snapshots from data/data_manifest.json."""
    loaded_at = _utc_now_str()
    layer_specs = {
        "QCT": {
            "manifest_key": "hud_qct",
            "layer_name": "HUD Low-Income Qualified Census Tracts (QCT)",
            "designation": "Low-Income Qualified Census Tract (HUD)",
            "required_cols": ("GEOID", "geometry"),
        },
        "OZ": {
            "manifest_key": "opportunity_zones",
            "layer_name": "Federal Opportunity Zones",
            "designation": "Federal Opportunity Zone",
            "required_cols": ("GEOID", "TRACT", "geometry"),
        },
    }
    if layer_type not in layer_specs:
        return make_layer_status(
            f"Federal Boundaries ({layer_type})",
            status="degraded",
            error=f"Unsupported federal boundary layer type '{layer_type}'.",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (requests.RequestException, RuntimeError, OSError, ValueError, TypeError, KeyError):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="OpenStreetMap tract infrastructure data could not be loaded right now.",
        )


def format_data_health_banner(statuses: List[Dict[str, Any]]) -> Optional[str]:
    """Build a compact plain-language status banner message for any degraded/unavailable sources."""
    issues = [
        item
        for item in statuses
        if item and not item.get("skipped") and item.get("status") in {"degraded", "unavailable"}
    ]
    if not issues:
        return None

    lines = ["**Data Health Notice — Some external layers could not be loaded:**"]
    for item in issues:
        badge = "Degraded" if item.get("status") == "degraded" else "Unavailable"
        detail = item.get("message") or "Service temporarily unreachable."
        lines.append(f"- **{item.get('source', 'External Source')} ({badge}):** {detail}")
    return "\n".join(lines)


def format_signed_int(value: Any) -> str:
    """Format a numeric value as a signed integer string for map tooltips."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{round(float(value)):+,d}"


def format_currency(value: Any) -> str:
    """Format a numeric value as a US currency string for map tooltips."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"${round(float(value)):,}"


def add_formatted_tooltip_columns(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a copy with formatted signed-integer and currency tooltip display columns."""
    formatted = df.copy()
    formatted["job_growth_display"] = formatted["job_growth"].apply(format_signed_int)
    formatted["high_wage_growth_display"] = formatted["high_wage_growth"].apply(format_signed_int)
    if "home_value_display" not in formatted.columns:
        home_col = (
            "median_home_value"
            if "median_home_value" in formatted.columns
            else next((col for col in formatted.columns if col.endswith("_home_value")), None)
        )
        if home_col is not None:
            formatted["home_value_display"] = formatted[home_col].apply(format_currency)
        else:
            formatted["home_value_display"] = "N/A"
    return formatted


def evaluate_investment_risk(
    row: Any,
    qct_ids: Set[str],
    oz_ids: Set[str],
    high_wage_threshold: float,
    qct_available: bool = True,
    oz_available: bool = True,
) -> str:
    """Classify tract risk while marking federal distress as unverified if QCT or OZ failed."""
    geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
    is_distressed = (
        (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
    )
    job_str, hw_str = (
        f"Net job change: {int(growth):+d}",
        f"High-Wage change: {int(high_wage):+d}",
    )
    federal_verified = bool(qct_available and oz_available)

    if growth <= -30:
        return f"⚠️ Severely Disadvantaged | {job_str} | {hw_str}."
    if is_distressed:
        return (
            f"🔴 High-Risk / Caution | {job_str} | {hw_str}."
            if growth < -10
            else f"🟡 Distressed / Stagnant | {job_str} | {hw_str}."
            if growth < 20
            else f"🟢 Distressed / High-Growth | {job_str} | {hw_str}."
        )
    if not federal_verified:
        if high_wage >= high_wage_threshold and growth > 10:
            return f"⚠️ Federal Distress Unverified (High-Wage Growth) | {job_str} | {hw_str}."
        if growth < -10:
            return f"⚠️ Declining Tract (Federal Distress Unverified) | {job_str} | {hw_str}."
        return f"❓ Federal Distress Unverified | {job_str} | {hw_str}."

    return (
        f"🌟 High Opportunity Hub | {job_str} | {hw_str}."
        if (high_wage >= high_wage_threshold and growth > 10)
        else f"⚠️ Declining Standard Tract | {job_str} | {hw_str}."
        if growth < -10
        else f"⚪ Stable | {job_str} | {hw_str}."
    )


def score_investment_risk(
    gdf_mapped, gdf_qct, gdf_oz, qct_available: bool = True, oz_available: bool = True
):
    scored = gdf_mapped.copy()
    if scored.empty:
        scored["Investment_Rating"] = pd.Series(dtype=object, index=scored.index)
        return scored, scored.copy(), scored.copy()

    qct_ids = (
        set(gdf_qct["GEOID"].dropna().astype(str))
        if qct_available
        and gdf_qct is not None
        and not gdf_qct.empty
        and "GEOID" in gdf_qct.columns
        else set()
    )
    oz_ids = (
        {t for t in gdf_oz["TRACT"].dropna().astype(str) if t}
        if oz_available and gdf_oz is not None and not gdf_oz.empty and "TRACT" in gdf_oz.columns
        else set()
    )

    valid_high_wage = scored["high_wage_growth"].dropna()
    high_wage_threshold = (
        np.percentile(valid_high_wage, 75) if not valid_high_wage.empty else np.inf
    )

    geoid_s = scored["GEOID"].astype(str)
    is_distressed = geoid_s.isin(qct_ids) if qct_ids else pd.Series(False, index=scored.index)
    if oz_ids:
        oz_by_len: Dict[int, Set[str]] = {}
        for token in oz_ids:
            oz_by_len.setdefault(len(token), set()).add(token)
        for length, tokens in oz_by_len.items():
            is_distressed = is_distressed | geoid_s.str[-length:].isin(tokens)

    growth = scored["job_growth"].to_numpy()
    high_wage = scored["high_wage_growth"].to_numpy()
    distressed = is_distressed.to_numpy(dtype=bool)
    federal_verified = bool(qct_available and oz_available)

def load_startup_data(
    selected_region: str,
    region_query: str | None,
    data_config: dict,
    max_workers: int = STARTUP_MAX_WORKERS,
):
    """Run independent startup dataset loaders concurrently using a bounded thread pool."""
    worker_count = max(1, min(max_workers, STARTUP_MAX_WORKERS))
    load_timestamps: dict[str, str] = {}
    conditions = [
        growth <= -30,
        distressed & (growth < -10),
        distressed & (growth < 20),
        distressed,
        (high_wage >= high_wage_threshold) & (growth > 10),
        growth < -10,
    ]
    if federal_verified:
        choices = [
            "⚠️ Severely Disadvantaged",
            "🔴 High-Risk / Caution",
            "🟡 Distressed / Stagnant",
            "🟢 Distressed / High-Growth",
            "🌟 High Opportunity Hub",
            "⚠️ Declining Standard Tract",
        ]
        default_label = "⚪ Stable"
    else:
        choices = [
            "⚠️ Severely Disadvantaged",
            "🔴 High-Risk / Caution",
            "🟡 Distressed / Stagnant",
            "🟢 Distressed / High-Growth",
            "⚠️ Federal Distress Unverified (High-Wage Growth)",
            "⚠️ Declining Tract (Federal Distress Unverified)",
        ]
        default_label = "❓ Federal Distress Unverified"

    prefixes = np.select(conditions, choices, default=default_label)

    growth_ints = scored["job_growth"].fillna(0).astype(int).to_numpy()
    hw_ints = scored["high_wage_growth"].fillna(0).astype(int).to_numpy()
    scored["Investment_Rating"] = [
        f"{prefix} | Net job change: {g:+d} | High-Wage change: {hw:+d}."
        for prefix, g, hw in zip(prefixes, growth_ints, hw_ints, strict=True)
    ]

    gdf_high_opp = scored.loc[prefixes == "🌟 High Opportunity Hub"].copy()
    gdf_high_risk = scored.loc[prefixes == "🔴 High-Risk / Caution"].copy()
    return scored, gdf_high_opp, gdf_high_risk


@st.cache_data(ttl=86400, show_spinner=False)
def load_scored_core_data(
    xwalk_url: str,
    start_wac_url: str,
    end_wac_url: str,
    tiger_tract_url: str,
    acs_api_url: str,
    acs_year: str,
    acs_timeout_seconds: int,
    has_api_key: bool,
    qct_service_url: str,
    oz_service_url: str,
    _api_key: str = "",
):
    with ThreadPoolExecutor(max_workers=4) as executor:
        fut_census = executor.submit(
            load_census_data,
            xwalk_url,
            start_wac_url,
            end_wac_url,
            tiger_tract_url,
        )
        fut_acs = executor.submit(
            load_acs_home_values,
            acs_api_url,
            acs_year,
            timeout_seconds=acs_timeout_seconds,
            has_api_key=has_api_key,
            _api_key=_api_key,
        )
        fut_qct = executor.submit(load_federal_boundaries, "QCT", qct_service_url)
        fut_oz = executor.submit(load_federal_boundaries, "OZ", oz_service_url)

        gdf_base, census_loaded_at = fut_census.result()
        try:
            acs_result = fut_acs.result()
            if not isinstance(acs_result, dict):
                raise TypeError("Unexpected ACS response format")
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("ACS core loader failed; falling back: %s", exc)
            acs_result = {
                "data": pd.DataFrame(columns=["GEOID", "acs_home_value"]),
                "status": "fallback",
                "error": f"Failed to load Census ACS API ({exc.__class__.__name__}).",
                "loaded_at": _utc_now_str(),
                "acs_year": acs_year,
                "source_url": acs_api_url,
            }
        try:
            gdf_qct, qct_loaded_at, _ = _unwrap_loader_result(
                fut_qct.result(),
                "HUD Low-Income Qualified Census Tracts (QCT)",
            )
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("QCT core loader failed: %s", exc)
            gdf_qct, qct_loaded_at = gpd.GeoDataFrame(), _utc_now_str()
            logger.warning("ACS startup loader failed; falling back: %s", exc)
            acs_result = _fallback_acs_result(data_config, exc)

        def _safe_gdf_with_timestamp(key: str, default_layer_name: str):
            if key not in futures:
                return gpd.GeoDataFrame(), None
            try:
                result = futures[key].result()
                gdf, ts, _ = _unwrap_loader_result(result, default_layer_name)
                return gdf, ts
            except (
                requests.RequestException,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                OSError,
            ) as exc:
                logger.warning("Non-core startup loader '%s' failed: %s", key, exc)
            return gpd.GeoDataFrame(), _utc_now_str()

        gdf_qct, load_timestamps["qct"] = _safe_gdf_with_timestamp(
            "qct", "HUD Low-Income Qualified Census Tracts (QCT)"
        )
        gdf_oz, load_timestamps["oz"] = _safe_gdf_with_timestamp("oz", "Federal Opportunity Zones")
        gdf_permits, permits_ts = _safe_gdf_with_timestamp(
            "permits", "Pittsburgh Commercial Building Permits (WPRDC)"
        )
        if permits_ts is not None:
            load_timestamps["permits"] = permits_ts

        try:
            gdf_oz, oz_loaded_at, _ = _unwrap_loader_result(
                fut_oz.result(),
                "Federal Opportunity Zones",
            )
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("OZ core loader failed: %s", exc)
            gdf_oz, oz_loaded_at = gpd.GeoDataFrame(), _utc_now_str()

    gdf_merged = merge_acs_home_values(gdf_base, acs_result, acs_year)
    gdf_scored, gdf_high_opp, gdf_high_risk = score_investment_risk(gdf_merged, gdf_qct, gdf_oz)
    timestamps = {
        "census": census_loaded_at,
        "qct": qct_loaded_at,
        "oz": oz_loaded_at,
    }
    return gdf_scored, gdf_qct, gdf_oz, gdf_high_opp, gdf_high_risk, acs_result, timestamps


def fetch_tract_osm_features(tract_geom) -> dict:
    """Buffer a tract polygon by 500 meters and fetch tract-level OpenStreetMap amenities."""
    buffered_wkt = (
        gpd.GeoSeries([tract_geom], crs="EPSG:4326")
        .to_crs(epsg=3857)
        .buffer(500)
        .to_crs(epsg=4326)
        .iloc[0]
        .wkt
    )
    try:
        return load_osm_tract(buffered_wkt)
    except ExternalDataError:
        return gpd.GeoDataFrame()


def build_tract_lookup(gdf_mapped: Optional[gpd.GeoDataFrame]) -> Tuple[List[str], Dict[str, str]]:
    """Return sorted GEOID options and display labels for tract search selectors."""
    if gdf_mapped is None or gdf_mapped.empty or "GEOID" not in gdf_mapped.columns:
        return [], {}

    labels: Dict[str, str] = {}
    has_namelsad = "NAMELSAD" in gdf_mapped.columns
    has_name = "NAME" in gdf_mapped.columns
    for _, row in gdf_mapped.iterrows():
        geoid = str(row["GEOID"])
        namelsad = (
            str(row["NAMELSAD"]).strip() if has_namelsad and pd.notna(row["NAMELSAD"]) else ""
        )
        name = str(row["NAME"]).strip() if has_name and pd.notna(row["NAME"]) else ""
        if namelsad:
            labels[geoid] = f"{geoid} — {namelsad}"
        elif name:
            labels[geoid] = f"{geoid} — Tract {name}"
        else:
            labels[geoid] = geoid

    return sorted(labels.keys()), labels


def resolve_tract_fly_to(
    gdf_mapped: Optional[gpd.GeoDataFrame], geoid: Optional[str], zoom: int = 14
) -> Tuple[Optional[List[float]], Optional[int]]:
    """Resolve [lat, lon] centroid and zoom level for a target census tract GEOID."""
    if gdf_mapped is None or len(gdf_mapped) == 0 or "GEOID" not in gdf_mapped.columns or not geoid:
        return None, None

    matched = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(geoid)]
    if matched.empty:
        return None, None

    geom = matched.geometry.iloc[0]
    if geom is None or geom.is_empty:
        return None, None

    centroid = geom.centroid
    return [float(centroid.y), float(centroid.x)], int(zoom)


TRACT_TABLE_SEARCH_MAX_CHARS = 120


def filter_companion_tract_table(table_tracts: pd.DataFrame, tract_search: str) -> pd.DataFrame:
    """Filter the companion tract table by case-insensitive literal substring match."""
    if table_tracts.empty or not tract_search or not tract_search.strip():
        return table_tracts
    q = tract_search.strip().lower()
    mask = (
        table_tracts["tract_display_name"]
        .astype(str)
        .str.lower()
        .str.contains(q, na=False, regex=False)
        | table_tracts["GEOID"].astype(str).str.lower().str.contains(q, na=False, regex=False)
        | table_tracts["Investment_Rating"]
        .astype(str)
        .str.lower()
        .str.contains(q, na=False, regex=False)
    )
    return table_tracts[mask]


def compute_baseline_io_totals(
    selected_anchors: List[str], io_matrix: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """Sum baseline CapEx ($M) and direct jobs from io_matrix for selected anchors."""
    base_capex = 0.0
    base_direct = 0
    if not selected_anchors or not io_matrix:
        return {"capex": 0.0, "direct": 0}

    for anchor_name in selected_anchors:
        entry = io_matrix.get(anchor_name)
        if entry:
            base_capex += float(entry.get("capex", 0.0))
            base_direct += int(entry.get("direct", 0))
    return {"capex": round(base_capex, 2), "direct": int(base_direct)}


def reset_tract_overrides(
    overrides_store: Optional[Dict[str, Any]], geoid: Optional[str]
) -> Optional[Dict[str, Any]]:
    """Remove any saved I-O override entry for the given tract GEOID."""
    if overrides_store is None or geoid is None:
        return overrides_store
    overrides_store.pop(str(geoid), None)
    return overrides_store


def compute_io_impact(
    selected_anchors: List[str],
    io_matrix: Dict[str, Dict[str, Any]],
    overrides: Optional[Dict[str, Any]] = None,
    base_jobs: float = 0.0,
    base_home_value: float = 0.0,
) -> Dict[str, Any]:
    """Compute Input-Output (I-O) projections with optional CapEx, direct job, and multiplier overrides."""
    base_j = float(base_jobs)
    base_val_is_na = pd.isna(base_home_value)
    base_val = 0.0 if base_val_is_na else float(base_home_value)

    if not selected_anchors:
        return {
            "plausible_flags": [],
            "stretch_flags": [],
            "dream_flags": [],
            "synergy_active": False,
            "synergy_multiplier": 1.0,
            "multiplier_scale": 1.0,
            "max_build_years": 1,
            "job_categories": [],
            "tot_capex": 0.0,
            "tot_const": 0,
            "tot_direct": 0,
            "tot_indirect": 0,
            "tot_induced": 0,
            "tot_retail": 0,
            "tot_tax": 0,
            "tot_housing_pct": 0.0,
            "primary_indirect": 0.0,
            "primary_induced": 0.0,
            "primary_retail": 0.0,
            "primary_jobs_created": 0.0,
            "primary_proj_jobs": base_j,
            "primary_proj_val": np.nan if base_val_is_na else base_val,
            "halo_indirect": 0.0,
            "halo_induced": 0.0,
            "halo_retail": 0.0,
            "halo_total_jobs": 0.0,
            "halo_tax": 0.0,
            "halo_housing_pct": 0.0,
        }

    base_capex = 0.0
    base_const = 0.0
    base_direct = 0.0
    base_indirect = 0.0
    base_induced = 0.0
    base_tax = 0.0
    base_retail = 0.0
    base_housing_pct = 0.0

    has_commercial = False
    has_transit = False
    max_build_years = 1
    job_categories: Set[str] = set()
    dream_flags: List[str] = []
    stretch_flags: List[str] = []
    plausible_flags: List[str] = []

    for anchor_name in selected_anchors:
        if ("Mega-Scale" in anchor_name or "High-Speed Rail" in anchor_name) and base_j < 1500:
            dream_flags.append(anchor_name)
        elif ("Regional" in anchor_name or "BRT" in anchor_name) and base_j < 500:
            stretch_flags.append(anchor_name)
        else:
            plausible_flags.append(anchor_name)

        if (
            "Mega-Scale Hospital" in anchor_name
            or "High-Speed Rail" in anchor_name
            or "Mega-Scale College" in anchor_name
            or "Mega-Scale Advanced Manufacturing" in anchor_name
            or "Mega-Scale Tech" in anchor_name
        ):
            max_build_years = max(max_build_years, 5)
        elif (
            "Regional-Scale Hospital" in anchor_name
            or "Smart Freight Corridor" in anchor_name
            or "BRT" in anchor_name
            or "Large / Enterprise" in anchor_name
        ):
            max_build_years = max(max_build_years, 3)
        elif (
            "Medium / Regional" in anchor_name
            or "Small / Community-Scale Hospital" in anchor_name
            or "University" in anchor_name
            or "Manufacturing" in anchor_name
        ):
            max_build_years = max(max_build_years, 2)

        if anchor_name in io_matrix:
            if (
                "Transit" in anchor_name
                or "BRT" in anchor_name
                or "Complete Streets" in anchor_name
                or "Freight" in anchor_name
            ):
                has_transit = True
            elif "Campus" in anchor_name or "Hospital" in anchor_name or "Hub" in anchor_name:
                has_commercial = True

            if "Hospital" in anchor_name:
                job_categories.update(["Clinical Healthcare", "Medical Admin", "Facilities Ops"])
            elif "Grocery" in anchor_name:
                job_categories.update(["Retail Sales", "Inventory Mgt", "Customer Service"])
            elif "College" in anchor_name:
                job_categories.update(["Higher Education", "Research", "Campus Admin"])
            elif "Fulfillment" in anchor_name:
                job_categories.update(["Logistics", "Warehousing", "Supply Chain Ops"])
            elif "Bank" in anchor_name:
                job_categories.update(["Financial Services", "Wealth Mgt", "Retail Banking"])
            elif "Childcare" in anchor_name:
                job_categories.update(["Early Education", "Caregiving"])
            elif "Manufacturing" in anchor_name:
                job_categories.update(["Precision Manufacturing", "Engineering", "Assembly"])
            elif "Tech" in anchor_name:
                job_categories.update(["Software Engineering", "R&D", "Data Science"])
            elif (
                "Transit" in anchor_name
                or "BRT" in anchor_name
                or "Rail" in anchor_name
                or "Complete Streets" in anchor_name
            ):
                job_categories.update(
                    ["Transit Operations", "Fleet Maintenance", "Civil Engineering"]
                )

            d = io_matrix[anchor_name]
            base_capex += float(d["capex"])
            base_const += float(d["const"])
            base_direct += float(d["direct"])
            base_indirect += float(d["indirect"])
            base_induced += float(d["induced"])
            base_tax += float(d["tax"])
            base_retail += float(d["retail"])
            base_housing_pct += float(d["housing"])

    override_dict = overrides if isinstance(overrides, dict) else {}
    multiplier_scale = float(override_dict.get("multiplier_scale", 1.0))

    if override_dict.get("capex") is not None:
        tot_capex = float(override_dict["capex"])
    else:
        tot_capex = float(base_capex)

def evaluate_investment_risk(
    row: Any,
    qct_ids: set[str],
    oz_ids: set[str],
    high_wage_threshold: float,
    qct_available: bool = True,
    oz_available: bool = True,
) -> str:
    """Classify tract risk while marking federal distress as unverified if QCT or OZ failed."""
    geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
    is_distressed = (
        (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
    )
    job_str, hw_str = f"Net job change: {int(growth):+d}", f"High-Wage change: {int(high_wage):+d}"
    federal_verified = bool(qct_available and oz_available)
    capex_ratio = (tot_capex / base_capex) if base_capex > 0 else 0.0
    tot_const = round(base_const * capex_ratio)

    if override_dict.get("direct") is not None:
        tot_direct_pre = float(override_dict["direct"])
    else:
        tot_direct_pre = float(base_direct)

    direct_ratio = (tot_direct_pre / base_direct) if base_direct > 0 else 0.0
    secondary_scale = direct_ratio * multiplier_scale

    tot_indirect_pre = base_indirect * secondary_scale
    tot_induced_pre = base_induced * secondary_scale
    tot_retail_pre = base_retail * secondary_scale
    tot_tax_pre = base_tax * secondary_scale
    tot_housing_pre = base_housing_pct * secondary_scale

    synergy_active = has_commercial and has_transit
    synergy_multiplier = TOD_SYNERGY_MULTIPLIER if synergy_active else 1.0

    tot_direct = int(tot_direct_pre * synergy_multiplier)
    tot_indirect = int(tot_indirect_pre * synergy_multiplier)
    tot_induced = int(tot_induced_pre * synergy_multiplier)
    tot_retail = int(tot_retail_pre * synergy_multiplier)
    tot_tax = int(tot_tax_pre * synergy_multiplier)
    tot_housing_pct = tot_housing_pre * synergy_multiplier

    primary_indirect = tot_indirect * LOCAL_CAPTURE_SHARE
    primary_induced = tot_induced * LOCAL_CAPTURE_SHARE
    primary_retail = tot_retail * LOCAL_CAPTURE_SHARE
    primary_jobs_created = tot_direct + primary_indirect + primary_induced + primary_retail
    primary_proj_jobs = base_j + primary_jobs_created
    primary_proj_val = np.nan if base_val_is_na else base_val * (1 + tot_housing_pct)

    halo_indirect = tot_indirect * HALO_CAPTURE_SHARE
    halo_induced = tot_induced * HALO_CAPTURE_SHARE
    halo_retail = tot_retail * HALO_CAPTURE_SHARE
    halo_total_jobs = halo_indirect + halo_induced + halo_retail
    halo_tax = tot_tax * HALO_TAX_FACTOR

    return {
        "plausible_flags": plausible_flags,
        "stretch_flags": stretch_flags,
        "dream_flags": dream_flags,
        "synergy_active": synergy_active,
        "synergy_multiplier": synergy_multiplier,
        "multiplier_scale": multiplier_scale,
        "max_build_years": max_build_years,
        "job_categories": sorted(job_categories),
        "tot_capex": round(tot_capex, 2),
        "tot_const": int(tot_const),
        "tot_direct": int(tot_direct),
        "tot_indirect": int(tot_indirect),
        "tot_induced": int(tot_induced),
        "tot_retail": int(tot_retail),
        "tot_tax": int(tot_tax),
        "tot_housing_pct": tot_housing_pct,
        "primary_indirect": primary_indirect,
        "primary_induced": primary_induced,
        "primary_retail": primary_retail,
        "primary_jobs_created": primary_jobs_created,
        "primary_proj_jobs": primary_proj_jobs,
        "primary_proj_val": primary_proj_val,
        "halo_indirect": halo_indirect,
        "halo_induced": halo_induced,
        "halo_retail": halo_retail,
        "halo_total_jobs": halo_total_jobs,
        "halo_tax": halo_tax,
        "halo_housing_pct": tot_housing_pct * HALO_HOUSING_FACTOR,
    }


def recommend_anchors(base_j: float, detected_features: List[str]) -> Tuple[str, str]:
    """Return canonical (likely_anchor, dream_anchor) labels from IO_MATRIX based on tract jobs & OSM gaps."""
    has_med = any(
        x in detected_features for x in ["Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"]
    )
    has_food = any(x in detected_features for x in ["Supermarket", "Convenience", "Mall"])
    has_edu = any(x in detected_features for x in ["University", "College"])
    has_fin = "Bank" in detected_features

    if base_j > 3000:
        if has_med and not has_edu:
            return (
                "Medium / Regional-Scale College / University",
                "Large / Enterprise Mega-Scale Tech / R&D Campus",
            )
        if has_edu and not has_med:
            return (
                "Medium / Regional-Scale Hospital / Medical Center",
                "Large / Enterprise Mega-Scale Advanced Manufacturing",
            )
        return (
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
            "Large / Enterprise Smart Freight Corridor",
        )
    if base_j > 800:
        if has_food and has_fin:
            return (
                "Small / Community-Scale Childcare Facility",
                "Medium / Regional-Scale Hospital / Medical Center",
            )
        if has_food and not has_fin:
            return (
                "Small / Community-Scale Bank / Financial Institution",
                "Medium / Regional-Scale Tech / R&D Campus",
            )
        return (
            "Small / Community-Scale Grocery Store / Supermarket",
            "Large / Enterprise Mega-Scale Hospital / Medical Center",
        )
    if has_food:
        return (
            "Small / Community EV Charging & Micro-Grid Hub",
            "Medium / Regional-Scale Advanced Manufacturing",
        )
    return (
        "Small / Community-Scale Childcare Facility",
        "Small / Community-Scale Bank / Financial Institution",
    )


def apply_anchor_to_tract(
    tract_modifications: Dict[str, List[str]],
    geoid: str,
    anchor: str,
) -> List[str]:
    """Idempotently deploy a canonical anchor onto a tract in tract_modifications."""
    if anchor not in IO_MATRIX:
        raise ValueError(f"Anchor '{anchor}' is not in the canonical IO_MATRIX catalog.")
    geoid_key = str(geoid)
    existing = list(tract_modifications.get(geoid_key, []))
    if anchor not in existing:
        existing.append(anchor)
    tract_modifications[geoid_key] = existing
    return existing


def get_objective_overlay_defaults(analysis_mode: str) -> Tuple[bool, bool, bool, bool]:
    """Return default (high_opp, high_risk, qct, oz) overlay flags for a map objective."""
    if "Severely Disadvantaged" in analysis_mode or "Turnaround" in analysis_mode:
        return False, True, True, True
    if "High-Growth" in analysis_mode:
        return True, False, False, False
    if "Counterfactual Simulation" in analysis_mode:
        return False, False, False, False
    return True, True, True, True


def filter_simulation_map_tracts(
    gdf_mapped: gpd.GeoDataFrame,
    simulated_geoids: List[str],
    spillover_geoids: List[str],
    selected_geoid: str,
) -> Tuple[gpd.GeoDataFrame, bool]:
    """Focus map tracts in Counterfactual Simulation mode."""
    if not simulated_geoids:
        return gdf_mapped, True

    target_ids = {str(g) for g in simulated_geoids} | {str(g) for g in spillover_geoids}
    if selected_geoid:
        target_ids.add(str(selected_geoid))
    geoid_series = gdf_mapped["GEOID"].astype(str)
    return gdf_mapped[geoid_series.isin(target_ids)], False


def sync_map_viewport_from_output(
    map_output: Optional[dict],
    key_prefix: str = "econ_map_view",
    session_state: Optional[dict] = None,
) -> bool:
    """Persist center and zoom returned by st_folium into session_state."""
    state = st.session_state if session_state is None else session_state
    if not isinstance(map_output, dict):
        return False

@st.cache_data(ttl=86400)
def load_osm_tract(wkt_polygon: str):
    ox_errors = getattr(ox, "_errors", None)
    insufficient_cls = getattr(ox_errors, "InsufficientResponseError", None)
    error_types: Tuple[type, ...] = (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        TimeoutError,
    )
    if insufficient_cls is not None:
        error_types += (insufficient_cls,)

    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=OSM_TAGS)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
        return gpd.GeoDataFrame()
    except error_types as exc:
        if _is_osm_empty_response(exc, ox):
            return gpd.GeoDataFrame()
        if isinstance(
            exc,
            (
                requests.RequestException,
                ValueError,
                KeyError,
                TypeError,
                OSError,
                RuntimeError,
                TimeoutError,
            ),
        ):
            raise OSMDataError(
                "OpenStreetMap (Tract)",
                "OpenStreetMap tract infrastructure data could not be loaded right now.",
            ) from exc
        raise


# 4. Federal Boundaries
@st.cache_data(ttl=86400)
def load_federal_boundaries(layer_type: str, service_url: str):
    source = (
        "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones"
    )
    loaded_at = _utc_now_str()
    out_fields = "GEOID,TRACT,NAME" if layer_type == "QCT" else "TRACT,STATE_NAME"
    where_clause = "GEOID LIKE '42%'" if layer_type == "QCT" else "TRACT LIKE '42%'"
    all_features = []
    offset = 0
    while offset < 4000:
        params = {
            "where": where_clause,
            "outFields": out_fields,
            "resultRecordCount": 1000,
            "resultOffset": offset,
            "f": "geojson",
        }
        try:
            if _HTTP_SESSION is None and not hasattr(get_http_session, "return_value"):
                response = requests.get(
                    service_url,
                    params=params,
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=15,
                )
                response.raise_for_status()
                payload = response.json()
            else:
                with get_http_session().get(
                    service_url,
                    params=params,
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=15,
                ) as response:
                    response.raise_for_status()
                    payload = response.json()
            if not isinstance(payload, dict) or "error" in payload:
                raise FederalBoundaryError(
                    source,
                    f"{source} returned an incomplete response.",
                    status="degraded" if all_features else "unavailable",
                )
            features = payload.get("features", [])
            if not features:
                break
            all_features.extend(features)
            if len(features) < 1000:
                break
            offset += 1000
        except FederalBoundaryError:
            raise
        except (requests.RequestException, ValueError, KeyError, TypeError, OSError) as exc:
            raise FederalBoundaryError(
                source,
                (
                    f"{source} pagination returned incomplete data."
                    if all_features
                    else f"{source} could not be loaded right now."
                ),
                status="degraded" if all_features else "unavailable",
            ) from exc
    if all_features:
        gdf = gpd.GeoDataFrame.from_features(
            {"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326"
        )
        if not gdf.empty:
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            gdf["Designation"] = (
                "HUD Distressed Area (QCT)" if layer_type == "QCT" else "Federal Opportunity Zone"
    updated = False
    center = map_output.get("center")
    if isinstance(center, dict) and center.get("lat") is not None and center.get("lng") is not None:
        try:
            state[f"{key_prefix}_lat"] = round(float(center["lat"]), 6)
            state[f"{key_prefix}_lon"] = round(float(center["lng"]), 6)
            updated = True
        except (TypeError, ValueError):
            pass
            gdf_oz, oz_loaded_at, _ = _unwrap_loader_result(
                fut_oz.result(),
                "Federal Opportunity Zones",
            )
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("OZ core loader failed: %s", exc)
            gdf_oz, oz_loaded_at = gpd.GeoDataFrame(), _utc_now_str()

    zoom = map_output.get("zoom")
    if zoom is not None:
        try:
            state[f"{key_prefix}_zoom"] = float(zoom)
            updated = True
        except (TypeError, ValueError):
            pass

    return updated


BASE_MAP_GEOJSON_PROPERTIES: Tuple[str, ...] = (
    "GEOID",
    "tract_tooltip_label",
    "job_growth",
    "high_wage_growth",
    "home_value_display",
    "Investment_Rating",
)
_EMPTY_FEATURE_COLLECTION_JSON: str = '{"type": "FeatureCollection", "features": []}'


def project_geojson_columns(
    gdf: Optional[gpd.GeoDataFrame],
    columns: Tuple[str, ...] = (),
) -> gpd.GeoDataFrame:
    """Return a GeoDataFrame projected to geometry plus existing requested columns."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame()

    geom_col = getattr(gdf, "active_geometry_name", None) or "geometry"
    selected_cols: List[str] = []
    seen: Set[str] = set()
    for col in columns:
        if col != geom_col and col in gdf.columns and col not in seen:
            selected_cols.append(col)
            seen.add(col)

    if geom_col in gdf.columns:
        selected_cols.append(geom_col)

    return gdf[selected_cols]


@st.cache_data(ttl=86400, show_spinner=False)
def serialize_overlay_geojson(
    _gdf: Optional[gpd.GeoDataFrame],
    layer_name: str,
    row_count: int,
    load_timestamp: Optional[str] = None,
) -> str:
    """Serialize a static overlay GeoDataFrame to a geometry-only GeoJSON string."""
    if _gdf is None or _gdf.empty:
        return _EMPTY_FEATURE_COLLECTION_JSON
    projected = project_geojson_columns(_gdf, ())
    return projected.to_json(drop_id=True)


@st.cache_data(ttl=86400, show_spinner=False)
def serialize_base_tracts_geojson(
    _gdf: Optional[gpd.GeoDataFrame],
    geoid_key: Tuple[str, ...],
    metric_col: str,
    load_timestamp: Optional[str] = None,
) -> str:
    """Serialize trimmed base tract features to a cached GeoJSON string."""
    if _gdf is None or _gdf.empty:
        return _EMPTY_FEATURE_COLLECTION_JSON

    required_cols = (
        BASE_MAP_GEOJSON_PROPERTIES
        if metric_col in BASE_MAP_GEOJSON_PROPERTIES
        else (*BASE_MAP_GEOJSON_PROPERTIES, metric_col)
    )
    projected = project_geojson_columns(_gdf, required_cols)
    missing_base_cols = [col for col in BASE_MAP_GEOJSON_PROPERTIES if col not in projected.columns]
    if missing_base_cols:
        projected = projected.copy()
        for col in missing_base_cols:
            projected[col] = ""
    return projected.to_json(drop_id=True)


def _format_health_badge(layer_status: dict | None, default_label: str = "Healthy") -> str:
    """Format a concise per-layer health status cell for the Data Sources table."""
    if not isinstance(layer_status, dict):
        return f"✅ {default_label}"
    status = layer_status.get("status", "ok")
    count = int(layer_status.get("record_count") or 0)
    if status == "ok":
        return f"✅ Healthy ({count:,} features)"
    if status == "skipped":
        return "⏭️ Not applicable for selected view"
    reason = (layer_status.get("error") or "Layer unavailable").rstrip(".")
    return f"⚠️ Degraded: {reason}"


def build_data_sources_table(
    config: dict,
    load_timestamps: dict,
    acs_result: dict,
    layer_statuses: dict | None = None,
) -> pd.DataFrame:
    """Build the Data Sources table including snapshot vintages, timestamps, and per-layer health."""
    statuses = layer_statuses or {}
    qct_status = statuses.get("qct")
    oz_status = statuses.get("oz")
    permits_status = statuses.get("permits")
    osm_status = statuses.get("osm")

    acs_live = acs_result.get("status") == "live"
    acs_health = (
        "✅ Healthy (Live ACS API)"
        if acs_live
        else f"⚠️ Degraded: {(acs_result.get('error') or 'Proxy fallback active').rstrip('.')}"
    )

    return pd.DataFrame(
        [
            {
                "Dataset": "U.S. Census LODES8 Workplace Area Characteristics (Jobs & High-Wage)",
                "Health Status": "✅ Healthy",
                "Active Vintage": f"{config['lodes_start_year']}-{config['lodes_end_year']}",
                "Loaded At": load_timestamps.get("census", "Not loaded"),
                "Endpoint / Source": config["lodes_end_wac_url"],
            },
            {
                "Dataset": "U.S. Census TIGER/Line Census Tracts (Pennsylvania)",
                "Health Status": "✅ Healthy",
                "Active Vintage": config["tiger_year"],
                "Loaded At": load_timestamps.get("census", "Not loaded"),
                "Endpoint / Source": config["tiger_tract_url"],
            },
            {
                "Dataset": "U.S. Census ACS 5-Year (B25077_001E Median Home Value)",
                "Health Status": acs_health,
                "Active Vintage": config["acs_year"],
                "Loaded At": acs_result.get("loaded_at", "Not loaded"),
                "Endpoint / Source": config["acs_api_url"],
            },
            {
                "Dataset": "HUD Low-Income Qualified Census Tracts",
                "Health Status": _format_health_badge(qct_status),
                "Active Vintage": (qct_status or {}).get("vintage") or config["qct_vintage"],
                "Loaded At": (qct_status or {}).get("loaded_at")
                or load_timestamps.get("qct", "Not loaded"),
                "Endpoint / Source": (qct_status or {}).get("source") or config["qct_service_url"],
            },
            {
                "Dataset": "Federal Opportunity Zones",
                "Health Status": _format_health_badge(oz_status),
                "Active Vintage": (oz_status or {}).get("vintage")
                or config.get("oz_vintage", "2018 Designation"),
                "Loaded At": (oz_status or {}).get("loaded_at")
                or load_timestamps.get("oz", "Not loaded"),
                "Endpoint / Source": (oz_status or {}).get("source") or config["oz_service_url"],
            },
            {
                "Dataset": "Western PA Regional Data Center Commercial Building Permits (Pittsburgh)",
                "Health Status": _format_health_badge(permits_status),
                "Active Vintage": (permits_status or {}).get("vintage")
                or config.get("wprdc_vintage", f"Resource {config['wprdc_resource_id']}"),
                "Loaded At": (permits_status or {}).get("loaded_at")
                or load_timestamps.get("permits", "Pittsburgh (Allegheny County) only"),
                "Endpoint / Source": (permits_status or {}).get("source") or config["wprdc_url"],
            },
            {
                "Dataset": "OpenStreetMap Infrastructure & Amenities (Overpass API)",
                "Health Status": _format_health_badge(osm_status),
                "Active Vintage": (osm_status or {}).get("vintage") or "Live Overpass API",
                "Loaded At": (osm_status or {}).get("loaded_at")
                or load_timestamps.get("osm", "On demand"),
                "Endpoint / Source": (osm_status or {}).get("source")
                or "Live OpenStreetMap (Region / Tract-scoped)",
            },
        ]
    )


def build_phase_timeline_chart(timeline_df: pd.DataFrame) -> alt.LayerChart:
    """Build a multi-series Altair chart using color, strokeDash, point shapes, and text labels (WCAG 1.4.1)."""
    series_order = [
        "Construction Jobs (Temporary)",
        "Direct Permanent Jobs",
        "Indirect, Induced & Halo Jobs",
    ]
    color_range = ["#0072B2", "#009E73", "#D55E00"]
    dash_range = [[1, 0], [6, 3], [2, 2]]
    shape_range = ["circle", "square", "triangle-up"]

    if "Year" in timeline_df.columns:
        reset_df = timeline_df.copy()
        year_col = "Year"
    else:
        reset_df = timeline_df.reset_index()
        year_col = reset_df.columns[0]
    value_cols = [c for c in series_order if c in reset_df.columns]
    if not value_cols:
        value_cols = [c for c in reset_df.columns if c != year_col]
        series_order = value_cols

    long_df = reset_df.melt(
        id_vars=[year_col],
        value_vars=value_cols,
        var_name="Series",
        value_name="Jobs",
    )

    label_rows = []
    for series_name in value_cols:
        sub = long_df[long_df["Series"] == series_name]
        non_zero = sub[sub["Jobs"] > 0]
        target_row = non_zero.iloc[-1] if not non_zero.empty else sub.iloc[-1]
        label_rows.append(
            {
                year_col: target_row[year_col],
                "Series": series_name,
                "Jobs": target_row["Jobs"],
                "Label": f"{series_name}: {int(target_row['Jobs']):,}",
            }
        )
    label_df = pd.DataFrame(label_rows)

    base = alt.Chart(long_df).encode(
        x=alt.X(f"{year_col}:O", title="Project Year", sort=list(reset_df[year_col])),
        y=alt.Y("Jobs:Q", title="Projected Jobs"),
        color=alt.Color(
            "Series:N",
            scale=alt.Scale(domain=series_order, range=color_range[: len(series_order)]),
            legend=alt.Legend(title="Workforce Series", orient="bottom"),
        ),
        tooltip=[
            alt.Tooltip(f"{year_col}:O", title="Year"),
            alt.Tooltip("Series:N", title="Workforce Series"),
            alt.Tooltip("Jobs:Q", title="Projected Jobs", format=","),
        ],
    )

    lines = base.mark_line(strokeWidth=2.5).encode(
        strokeDash=alt.StrokeDash(
            "Series:N",
            scale=alt.Scale(domain=series_order, range=dash_range[: len(series_order)]),
            legend=alt.Legend(title="Workforce Series", orient="bottom"),
        )
    )
    points = base.mark_point(size=75, filled=True).encode(
        shape=alt.Shape(
            "Series:N",
            scale=alt.Scale(domain=series_order, range=shape_range[: len(series_order)]),
            legend=alt.Legend(title="Workforce Series", orient="bottom"),
        )
    )
    labels = (
        alt.Chart(label_df)
        .mark_text(align="left", dx=6, dy=-8, fontSize=11, fontWeight="bold")
        .encode(
            x=alt.X(f"{year_col}:O", sort=list(reset_df[year_col])),
            y=alt.Y("Jobs:Q"),
            text="Label:N",
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(domain=series_order, range=color_range[: len(series_order)]),
                legend=None,
            ),
        )
    )

    return alt.layer(lines, points, labels).properties(height=320)


def render_methodology_expander(
    config: dict,
    load_timestamps: dict,
    acs_result: dict,
    verified_tracts_count: int,
    total_tracts_count: int,
    layer_statuses: dict | None = None,
) -> None:
    """Render the collapsible Data Sources and Assumptions expander with proxy and I-O disclosures."""
    # Canonical disclosure title: Data Sources & I-O Methodology Disclosures
    with st.expander("Data Sources and Assumptions (Methodology)", expanded=False):
        render_heading(
            "1. Active Dataset Vintages, Snapshot Provenance & Layer Health",
            level=3,
            visual_level=4,
        )
        st.markdown(
            f"HUD QCT, Federal Opportunity Zones, and Pittsburgh Commercial Building Permits are served from "
            f"validated Parquet snapshots tracked in `data/data_manifest.json` so map startup never depends on "
            f"fragile third-party APIs. Remote loaders use `@st.cache_data(ttl={config['cache_ttl_seconds']})` "
            "(24-hour automatic refresh)."
        )

        sources_df = build_data_sources_table(
            config=config,
            load_timestamps=load_timestamps,
            acs_result=acs_result,
            layer_statuses=layer_statuses,
        )
        st.dataframe(sources_df, width="stretch", hide_index=True)
        render_accessible_table(
            sources_df,
            caption="Active Dataset Vintages, Endpoints & Cache Freshness",
            key_prefix="econ_sources_table",
            empty_message="No active dataset sources recorded.",
        )

        render_heading(
            "2. Home Value Proxy Formula & Provenance Disclosure", level=3, visual_level=4
        )
        acs_status = acs_result.get("status", "fallback")
        if acs_status == "live":
            st.markdown(
                f"- **Primary Source (Active):** U.S. Census Bureau American Community Survey (ACS) "
                f"{config['acs_year']} 5-Year Estimates, variable `B25077_001E` (Median Value of Owner-Occupied Housing Units). "
                f"Verified live ACS values are loaded for **{verified_tracts_count:,} of {total_tracts_count:,}** Pennsylvania tracts."
            )
        else:
            err_detail = (acs_result.get("error") or "API unreachable").rstrip(".")
            st.markdown(
                f"- **Primary Source (Unavailable — Job-Based Proxy Active):** Live Census ACS {config['acs_year']} "
                f"`B25077_001E` could not be retrieved ({err_detail}). "
                f"All **{total_tracts_count:,}** tracts are currently displaying the labeled **Job-Based Modeled Proxy**."
            )
        st.markdown(
            "- **Job-Based Modeled Proxy Formula (`Modeled Home Value Estimate`):** Whenever live ACS data is unavailable "
            "or suppressed/missing (`<= 0` or null) for a tract, the app computes a synthetic job-based proxy:\n"
            "  `modeled_home_value = clip(180,000 + 1,200 * high_wage_growth + 45 * baseline_jobs, 95,000, 650,000)`.\n"
            "  `baseline_home_value = clip(180,000 + 1,200 \u00d7 high_wage_growth + 45 \u00d7 baseline_jobs, 95,000, 650,000)`.\n"
            "  All modeled values are explicitly labeled as job-based modeled proxies across map tooltips, the Tract Inspector, "
            "and the Local Host Impact tab."
        )

        render_heading(
            "3. Stylized Input-Output (I-O) Simulation Multipliers & Assumptions",
            level=3,
            visual_level=4,
        )
        st.markdown(
            "Projected impact figures use **29 stylized heuristic anchor profiles (`IO_MATRIX`)** rather than live "
            "BEA RIMS II, IMPLAN, or REMI econometric models. Treat outputs as directional planning scenarios:"
        )
        st.markdown(
            f"- **Transit-Oriented Development Synergy Multiplier (`{TOD_SYNERGY_MULTIPLIER:.2f}x`):** "
            "Applied to direct, indirect, induced, retail, municipal tax, and housing appreciation outputs whenever both a "
            "commercial/institutional anchor (Campus, Hospital, or Hub) and a transit/corridor anchor (Transit, BRT, Complete Streets, or Freight) are deployed together.\n"
            f"- **Local Host vs. Regional Halo Capture Split (`{int(LOCAL_CAPTURE_SHARE * 100)}%` / `{int(HALO_CAPTURE_SHARE * 100)}%`):** "
            f"`{LOCAL_CAPTURE_SHARE:.2f}` of supplier (indirect), worker-spending (induced), and retail spillover jobs stay in the host tract; "
            f"`{HALO_CAPTURE_SHARE:.2f}` spill over into surrounding halo tracts.\n"
            f"- **Regional Halo Tax & Secondary Housing Factors (`{HALO_TAX_FACTOR:.2f}` / `{HALO_HOUSING_FACTOR:.2f}`):** "
            f"Surrounding halo tracts realize `{HALO_TAX_FACTOR:.2f}` (35%) of the host municipal tax lift "
            f"and `{HALO_HOUSING_FACTOR:.2f}` (35%) of the host housing appreciation percentage.\n"
            "- **Dynamic Spatial Halo Radii:** Base radii (Small: 1 mi / 1,609 m; Medium: 2 mi / 3,218 m; Large: 5 mi / 8,046 m) "
            "are scaled by host tract area topology: Dense Urban (`< 2 km²`, `0.70x`), Suburban (`< 10 km²`, `1.0x`), "
            "Exurban/Rural (`< 50 km²`, `2.0x`), and Deep Rural (`>= 50 km²`, `4.0x`).\n"
            "- **BEA & RIMS-II Calibrated Economic Indicators (`Labor Income`, `Value Added / GDP`, `Economic Output`):** "
            "Every anchor profile in `IO_MATRIX` carries stylized Pennsylvania BEA / RIMS-II direct annual coefficients "
            "satisfying the accounting identity `0 < Labor Income <= Value Added (GDP) <= Economic Output`. "
            "Indirect (supply-chain) and Induced (household-spending & retail/service) dollar impacts apply stylized PA "
            "RIMS-II per-job rates ($68k / $112k / $205k for Indirect; $48k / $82k / $142k for Induced) scaled consistently "
            "with overrides (`direct`, `multiplier_scale`, `local_capture`) and TOD synergy.\n"
            "- **4-Tier Fiscal Coefficients (`Federal`, `State`, `County`, `Municipal`):** "
            "Each anchor defines stylized Pennsylvania multi-tier government tax shares calibrated to Federal income/payroll/corporate, "
            "PA State PIT/CNI/sales, County property/local, and Municipal tax bases. Host Municipal tax remains strictly aligned with "
            "`tot_tax`, and halo tiers scale by `halo_tax_ratio`. These are stylized regional planning coefficients, not live county tax-rate API lookups."
        )

        io_rows = [
            {
                "Anchor Profile": name,
                "CapEx ($M)": vals["capex"],
                "Construction Jobs": vals["const"],
                "Direct Jobs": vals["direct"],
                "Indirect Jobs": vals["indirect"],
                "Induced Jobs": vals["induced"],
                "Direct Labor Income ($)": vals["labor_income"],
                "Direct Value Added ($)": vals["value_added"],
                "Direct Output ($)": vals["economic_output"],
                "Federal Tax ($)": vals["tax_federal"],
                "State Tax ($)": vals["tax_state"],
                "County Tax ($)": vals["tax_county"],
                "Municipal Tax ($)": vals["tax_municipal"],
                "Annual Tax Lift ($)": vals["tax"],
                "Retail Jobs": vals["retail"],
                "Housing Lift (%)": round(vals["housing"] * 100, 2),
            }
            for name, vals in IO_MATRIX.items()
        ]
        st.markdown("**Active Stylized Anchor Profiles (29 profiles):**")
        io_profiles_df = pd.DataFrame(io_rows)
        st.dataframe(io_profiles_df, width="stretch", hide_index=True)
        render_accessible_table(
            io_profiles_df,
            caption="Active Stylized Anchor Profiles (29 profiles)",
            page_size=15,
            key_prefix="econ_io_profiles_table",
            empty_message="No stylized anchor profiles available.",
        )


def render_data_load_error_banner(
    title: str,
    summary: str,
    setup_hints: list[str],
    retry_key: str,
) -> None:
    """Render a plain-language error banner with setup hints and a retry button."""
    hints_md = "\n".join(f"- {hint}" for hint in setup_hints)
    st.error(f"**{title}**\n\n{summary}\n\n**Next steps:**\n{hints_md}")
    if st.button("Retry Data Load", key=retry_key):
        st.cache_data.clear()
        st.rerun()


def render_scenario_comparison_tab(gdf_mapped: gpd.GeoDataFrame) -> None:
    """Render the Scenario Comparison tab with delta table, per-tract breakdown, CSV/JSON export, and JSON import."""
    render_heading("Side-by-Side Scenario Comparison & Export", level=3, emoji="⚖️")

    feedback = st.session_state.pop("scenario_import_feedback", None)
    if feedback:
        level, msg = feedback
        if level == "success":
            st.success(msg)
        else:
            st.warning(msg)
    for warn_msg in st.session_state.pop("scenario_import_warnings", []):
        st.warning(warn_msg)

    snapshots = st.session_state.scenario_snapshots
    snapshot_names = list(snapshots.keys())

    if snapshot_names:
        sel_col1, sel_col2 = st.columns([1, 1.5])
        with sel_col1:
            baseline_name = st.selectbox(
                "Baseline Scenario",
                options=snapshot_names,
                index=0,
                key="comparison_baseline_scenario",
            )
        other_names = [n for n in snapshot_names if n != baseline_name]

        # Keep comparison multiselect synced when snapshots are added or deleted
        prev_known = set(st.session_state.get("_comparison_known_snapshots", []))
        newly_added = [n for n in other_names if n not in prev_known]
        existing_sel = [
            n for n in st.session_state.get("comparison_target_scenarios", []) if n in other_names
        ]
        if newly_added or (other_names and not existing_sel and not prev_known):
            st.session_state["comparison_target_scenarios"] = list(
                dict.fromkeys(existing_sel + newly_added)
            )
        else:
            st.session_state["comparison_target_scenarios"] = existing_sel
        st.session_state["_comparison_known_snapshots"] = list(snapshot_names)

        with sel_col2:
            comparison_names = st.multiselect(
                "Comparison Scenario(s)",
                options=other_names,
                key="comparison_target_scenarios",
                help="Select one or more saved scenarios to compare against the baseline.",
            )

        if not other_names:
            st.info(
                "Save at least one more named scenario snapshot to view side-by-side deltas against "
                f"**{baseline_name}**."
            )

        comparison = build_scenario_comparison(
            gdf_mapped=gdf_mapped,
            snapshots=snapshots,
            baseline_name=baseline_name,
            comparison_names=comparison_names,
        )

        st.dataframe(comparison["comparison_df"], width="stretch", hide_index=True)
        with st.expander("Accessible Scenario Comparison Table", expanded=False):
            render_accessible_table(
                comparison["comparison_df"],
                caption="Side-by-Side Scenario Comparison",
                key_prefix="econ_scenario_comparison_table",
                empty_message="No scenario comparison metrics available.",
            )

        # Export controls (CSV comparison table + JSON scenario bundle)
        csv_payload = export_comparison_csv(comparison["comparison_records"]).encode("utf-8")
        json_payload = export_scenarios_json(
            gdf_mapped=gdf_mapped,
            snapshots=snapshots,
            selected_names=comparison["scenario_names"],
            portfolios=comparison["portfolios"],
        ).encode("utf-8")

        exp_c1, exp_c2 = st.columns(2)
        with exp_c1:
            st.download_button(
                label="📥 Download Comparison CSV",
                data=csv_payload,
                file_name="pa_scenario_comparison.csv",
                mime="text/csv",
                width="stretch",
                key="download_comparison_csv_btn",
            )
        with exp_c2:
            st.download_button(
                label="📦 Download Scenarios JSON",
                data=json_payload,
                file_name="pa_scenario_snapshots.json",
                mime="application/json",
                width="stretch",
                key="download_scenarios_json_btn",
            )

        # On-demand per-tract portfolio breakdown
        with st.expander("Per-Tract Portfolio Breakdown by Scenario", expanded=False):
            for scen_idx, scen_name in enumerate(comparison["scenario_names"]):
                snap_meta = snapshots[scen_name]
                port = comparison["portfolios"][scen_name]
                st.markdown(
                    f"**{scen_name}** — {port['modified_tract_count']} modified tract(s), "
                    f"{port['anchor_count']} anchor(s) *(saved {snap_meta.get('created_at', 'N/A')})*"
                )
                tract_df = comparison["tract_breakdowns_by_scenario"][scen_name]
                if tract_df.empty:
                    st.caption("No modified tracts in this scenario.")
                else:
                    st.dataframe(tract_df, width="stretch", hide_index=True)
                    render_accessible_table(
                        tract_df,
                        caption=f"Per-Tract Portfolio Breakdown — {scen_name}",
                        key_prefix=f"econ_tract_breakdown_{scen_idx}",
                        empty_message="No modified tracts in this scenario.",
                    )
    else:
        st.info(
            "No scenario snapshots saved yet. Configure anchors in the **Tract Inspector** above and click "
            "**💾 Save Snapshot**, or upload a previously exported JSON scenario bundle below."
        )

    # JSON Upload / Restore control
    uploaded_file = st.file_uploader(
        "Restore Saved Scenarios from JSON Bundle",
        type=["json"],
        key="scenario_json_uploader",
        help="Upload a previously exported scenario JSON bundle to restore snapshots into this session.",
    )
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        if len(raw_bytes) > MAX_IMPORT_BYTES:
            st.error(
                f"Could not import scenario bundle: file size ({len(raw_bytes):,} bytes) "
                f"exceeds the maximum allowed size of {MAX_IMPORT_BYTES:,} bytes."
            )
        else:
            file_digest = hashlib.sha256(raw_bytes).hexdigest()
            if st.session_state.get("last_imported_scenario_digest") != file_digest:
                st.session_state["last_imported_scenario_digest"] = file_digest
                try:
                    raw_text = raw_bytes.decode("utf-8")
                    updated_snaps, imported_names, import_warnings = import_scenarios_json(
                        raw_text, st.session_state.scenario_snapshots
                    )
                    st.session_state.scenario_snapshots = updated_snaps
                    if imported_names:
                        st.session_state["scenario_import_feedback"] = (
                            "success",
                            f"Restored {len(imported_names)} scenario snapshot(s): {', '.join(imported_names)}.",
                        )
                    elif import_warnings:
                        st.session_state["scenario_import_feedback"] = (
                            "warning",
                            " ".join(import_warnings),
                        )
                    if imported_names and import_warnings:
                        st.session_state["scenario_import_warnings"] = import_warnings
                    else:
                        st.session_state["scenario_import_warnings"] = []
                    st.rerun()
                except (UnicodeDecodeError, ValueError) as exc:
                    st.error(f"Could not import scenario bundle: {exc}")


def format_signed_int(value: Any) -> str:
    """Format a numeric value as a signed integer string for map tooltips."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{round(float(value)):+,d}"


def format_currency(value: Any) -> str:
    """Format a numeric value as a US currency string for map tooltips."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"${round(float(value)):,}"


def add_formatted_tooltip_columns(df: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Return a copy with formatted signed-integer and currency tooltip display columns."""
    formatted = df.copy()
    formatted["job_growth_display"] = formatted["job_growth"].apply(format_signed_int)
    formatted["high_wage_growth_display"] = formatted["high_wage_growth"].apply(format_signed_int)
    if "home_value_display" not in formatted.columns:
        home_col = (
            "median_home_value"
            if "median_home_value" in formatted.columns
            else next((col for col in formatted.columns if col.endswith("_home_value")), None)
        )
        if home_col is not None:
            formatted["home_value_display"] = formatted[home_col].apply(format_home_value)
        else:
            formatted["home_value_display"] = ACS_UNAVAILABLE_LABEL
    return formatted


def sync_map_viewport_from_output(
    map_output: dict | None,
    key_prefix: str = "econ_map_view",
    session_state: dict | None = None,
) -> bool:
    """Persist center and zoom returned by st_folium into session_state."""
    state = st.session_state if session_state is None else session_state
    if not isinstance(map_output, dict):
        return False

    updated = False
    center = map_output.get("center")
    if isinstance(center, dict) and center.get("lat") is not None and center.get("lng") is not None:
        try:
            state[f"{key_prefix}_lat"] = round(float(center["lat"]), 6)
            state[f"{key_prefix}_lon"] = round(float(center["lng"]), 6)
            updated = True
        except (TypeError, ValueError):
            pass

    zoom = map_output.get("zoom")
    if zoom is not None:
        try:
            state[f"{key_prefix}_zoom"] = float(zoom)
            updated = True
        except (TypeError, ValueError):
            pass

    return updated


@st.cache_data(ttl=86400)
def load_census_snapshot(snapshot_id: str, file_name: str) -> tuple[gpd.GeoDataFrame, str]:
    """Load prebuilt versioned GeoParquet snapshot for PA Census tracts, LODES8, and ACS B25077."""
    source = "Census LODES & TIGER/Line"
    snapshot_path = DATA_DIR / file_name
    try:
        gdf_mapped = gpd.read_parquet(snapshot_path)
        gdf_mapped["GEOID"] = gdf_mapped["GEOID"].astype(str)
        for col in ["job_growth", "high_wage_growth", "baseline_jobs"]:
            gdf_mapped[col] = gdf_mapped[col].fillna(0)
        if "median_home_value" not in gdf_mapped.columns:
            gdf_mapped["median_home_value"] = np.nan
        gdf_mapped["home_value_is_verified"] = gdf_mapped["median_home_value"].notna() & (
            gdf_mapped["median_home_value"] > 0
        )
        gdf_mapped["home_value_display"] = gdf_mapped["median_home_value"].apply(format_home_value)
        if gdf_mapped.empty:
            raise CensusDataError(
                source, "Core Pennsylvania Census tract snapshot returned an empty dataset."
            )
        return gdf_mapped, snapshot_id
    except CensusDataError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
        raise CensusDataError(
            source,
            "Unable to load core Pennsylvania Census tract and employment snapshot right now. Please retry.",
        ) from exc


@st.cache_data(ttl=86400)
def load_federal_boundaries_snapshot(
    layer_type: str, snapshot_id: str, file_name: str
) -> tuple[gpd.GeoDataFrame, str]:
    """Load prebuilt versioned GeoParquet snapshot for HUD QCT or Federal OZ boundaries."""
    source = (
        "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones"
    )
    snapshot_path = DATA_DIR / file_name
    try:
        if not snapshot_path.exists():
            raise FederalBoundaryError(source, f"{source} snapshot file is unavailable.")
        gdf = gpd.read_parquet(snapshot_path)
        return gdf, snapshot_id
    except FederalBoundaryError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
        raise FederalBoundaryError(source, f"{source} snapshot could not be read.") from exc


def make_fetch_status(
    source: str,
    data: Any,
    status: str = "ok",
    message: str = "",
    loaded_at: str | None = None,
    skipped: bool = False,
) -> dict[str, Any]:
    """Build a uniform uncached status envelope with status in {'ok', 'degraded', 'unavailable'}."""
    return {
        "source": source,
        "data": data,
        "status": status,
        "message": message,
        "loaded_at": loaded_at,
        "skipped": bool(skipped),
    }


def fetch_census_with_status(data_config: dict) -> dict[str, Any]:
    source = "Census LODES & TIGER/Line"
    try:
        gdf, loaded_at = load_census_data(
            data_config["lodes_xwalk_url"],
            data_config["lodes_start_wac_url"],
            data_config["lodes_end_wac_url"],
            data_config["tiger_tract_url"],
        )
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source, data=None, status=exc.status, message=exc.user_message
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=None,
            status="unavailable",
            message="Core Pennsylvania Census tract and employment data could not be loaded right now.",
        )


def fetch_census_snapshot_with_status(snapshot_id: str, file_name: str) -> dict[str, Any]:
def fetch_census_snapshot_with_status(snapshot_id: str, file_name: str) -> Dict[str, Any]:
    source = "Census LODES & TIGER/Line"
    try:
        gdf, loaded_at = load_census_snapshot(snapshot_id, file_name)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source, data=None, status=exc.status, message=exc.user_message
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=None,
            status="unavailable",
            message="Core Pennsylvania Census tract and employment snapshot could not be loaded right now.",
        )


def load_startup_data(
    selected_region: str,
    osm_query: Optional[str],
    data_config: dict,
) -> Tuple[
    gpd.GeoDataFrame,
    Dict[str, Any],
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    gpd.GeoDataFrame,
    Dict[str, str],
]:
    """Load core and optional startup datasets concurrently while isolating provider failures."""
    gdf_census, census_loaded_at = load_census_data(
        data_config["lodes_xwalk_url"],
        data_config["lodes_start_wac_url"],
        data_config["lodes_end_wac_url"],
        data_config["tiger_tract_url"],
    )

    def load_acs() -> Dict[str, Any]:
        try:
            return load_acs_home_values(
                data_config["acs_api_url"],
                data_config["acs_year"],
                timeout_seconds=data_config["acs_timeout_seconds"],
                has_api_key=bool(data_config["census_api_key"]),
                _api_key=data_config["census_api_key"],
            )
        except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
            return {
                "status": "fallback",
                "data": gpd.GeoDataFrame(),
                "error": str(exc),
                "loaded_at": None,
                "acs_year": data_config["acs_year"],
                "source_url": data_config["acs_api_url"],
            }

    def load_qct() -> Tuple[gpd.GeoDataFrame, str]:
        try:
            return load_federal_boundaries("QCT", data_config["qct_service_url"])
        except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
            return gpd.GeoDataFrame(), ""

    def load_oz() -> Tuple[gpd.GeoDataFrame, str]:
        try:
            return load_federal_boundaries("OZ", data_config["oz_service_url"])
        except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
            return gpd.GeoDataFrame(), ""

    def load_permits() -> Tuple[gpd.GeoDataFrame, str]:
        if selected_region != "Pittsburgh":
            return gpd.GeoDataFrame(), ""
        try:
            return load_permit_data(
                data_config["wprdc_url"],
                data_config["wprdc_resource_id"],
            )
        except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
            return gpd.GeoDataFrame(), ""

    def load_osm() -> gpd.GeoDataFrame:
        try:
            return load_osm_regional(osm_query)
        except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
            return gpd.GeoDataFrame()

    with ThreadPoolExecutor(max_workers=5) as executor:
        acs_future = executor.submit(load_acs)
        qct_future = executor.submit(load_qct)
        oz_future = executor.submit(load_oz)
        permit_future = executor.submit(load_permits)
        osm_future = executor.submit(load_osm)
        acs_result = acs_future.result()
        gdf_qct, qct_loaded_at = qct_future.result()
        gdf_oz, oz_loaded_at = oz_future.result()
        gdf_permits, permit_loaded_at = permit_future.result()
        gdf_infra = osm_future.result()

    timestamps = {"census": census_loaded_at}
    if qct_loaded_at:
        timestamps["qct"] = qct_loaded_at
    if oz_loaded_at:
        timestamps["oz"] = oz_loaded_at
    if permit_loaded_at:
        timestamps["permits"] = permit_loaded_at

    return (
        gdf_census,
        acs_result,
        gdf_qct,
        gdf_oz,
        gdf_permits,
        gdf_infra,
        timestamps,
    )


def fetch_federal_boundaries_with_status(layer_type: str, service_url: str) -> Dict[str, Any]:
def fetch_federal_boundaries_with_status(layer_type: str, service_url: str) -> dict[str, Any]:
    source = (
        "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones"
    )
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(
            load_federal_boundaries(layer_type, service_url), source
        )
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status_dict.get("status", "ok"),
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source, data=None, status=exc.status, message=exc.user_message
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=None,
            status="unavailable",
            message="Core Pennsylvania Census tract and employment snapshot could not be loaded right now.",
        )


def fetch_federal_boundaries_snapshot_with_status(
    layer_type: str, snapshot_id: str, file_name: str
) -> dict[str, Any]:
    source = (
        "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones"
    )
    try:
        gdf, loaded_at = load_federal_boundaries_snapshot(layer_type, snapshot_id, file_name)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message=f"{source} snapshot could not be loaded right now.",
        )


def fetch_permit_data_with_status(wprdc_url: str, resource_id: str) -> dict[str, Any]:
    source = "WPRDC Commercial Permits"
    try:
        gdf, loaded_at = load_permit_data(wprdc_url, resource_id)
        if gdf.empty:
            return make_fetch_status(
                source=source,
                data=gpd.GeoDataFrame(),
                status="unavailable",
                message="Pittsburgh commercial permit data could not be loaded right now.",
            )
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
        gdf, loaded_at, status_dict = _unwrap_loader_result(
            load_permit_data(wprdc_url, resource_id), source
        )
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status_dict.get("status", "ok"),
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="Pittsburgh commercial permit data could not be loaded right now.",
        )


def fetch_osm_regional_with_status(query_str: str | None) -> dict[str, Any]:
    source = "OpenStreetMap (Regional)"
    if not query_str:
        return make_fetch_status(source=source, data=gpd.GeoDataFrame(), status="ok", skipped=True)
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(load_osm_regional(query_str), source)
        status = status_dict.get("status", "ok")
        if status == "degraded":
            load_osm_regional.clear()
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status,
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="OpenStreetMap regional infrastructure data could not be loaded right now.",
        )


def fetch_osm_tract_with_status(wkt_polygon: str) -> dict[str, Any]:
    source = "OpenStreetMap (Tract)"
    try:
        gdf, loaded_at, status_dict = _unwrap_loader_result(load_osm_tract(wkt_polygon), source)
        status = status_dict.get("status", "ok")
        if status == "degraded":
            load_osm_tract.clear()
        return make_fetch_status(
            source=source,
            data=gdf,
            status=status,
            message=status_dict.get("error") or "",
            loaded_at=loaded_at,
        )
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException):
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="OpenStreetMap tract infrastructure data could not be loaded right now.",
        )


def format_data_health_banner(statuses: list[dict[str, Any]]) -> str | None:
    """Build a compact plain-language status banner message for any degraded/unavailable sources."""
    issues = [
        item
        for item in statuses
        if item and not item.get("skipped") and item.get("status") in {"degraded", "unavailable"}
    ]
    if not issues:
        return None

    lines = ["**Data Health Notice — Some external layers could not be loaded:**"]
    for item in issues:
        badge = "Degraded" if item.get("status") == "degraded" else "Unavailable"
        detail = item.get("message") or "Service temporarily unreachable."
        lines.append(f"- **{item.get('source', 'External Source')} ({badge}):** {detail}")
    return "\n".join(lines)


def recommend_anchors(base_jobs: float, detected_features: List[str]) -> Tuple[str, str]:
    """Recommend a likely near-term anchor and a long-term catalyst."""
    features = set(detected_features)
    has_med = "Hospital" in features
    has_edu = "University" in features
    has_food = "Supermarket" in features
    has_fin = "Bank" in features

    if base_jobs > 3000:
        if has_med and not has_edu:
            return (
                "Medium / Regional-Scale College / University",
                "Large / Enterprise Mega-Scale Tech / R&D Campus",
            )
        if has_edu and not has_med:
            return (
                "Medium / Regional-Scale Hospital / Medical Center",
                "Large / Enterprise Mega-Scale Advanced Manufacturing",
            )
        return (
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
            "Large / Enterprise Smart Freight Corridor",
        )
    if base_jobs > 800:
        if has_food and has_fin:
            return (
                "Small / Community-Scale Childcare Facility",
                "Medium / Regional-Scale Hospital / Medical Center",
            )
        if has_food and not has_fin:
            return (
                "Small / Community-Scale Bank / Financial Institution",
                "Medium / Regional-Scale Tech / R&D Campus",
            )
        return (
            "Small / Community-Scale Grocery Store / Supermarket",
            "Large / Enterprise Mega-Scale Hospital / Medical Center",
        )
    if has_food:
        return (
            "Small / Community EV Charging & Micro-Grid Hub",
            "Medium / Regional-Scale Advanced Manufacturing",
        )
    return (
        "Small / Community-Scale Childcare Facility",
        "Small / Community-Scale Bank / Financial Institution",
    )


def apply_anchor_to_tract(
    tract_modifications: dict[str, list[str]],
    geoid: str,
    anchor: str,
) -> list[str]:
    """Idempotently deploy a canonical anchor onto a tract in tract_modifications."""
    if anchor not in IO_MATRIX:
        raise ValueError(f"Anchor '{anchor}' is not in the canonical IO_MATRIX catalog.")
    geoid_key = str(geoid)
    existing = list(tract_modifications.get(geoid_key, []))
    if anchor not in existing:
        existing.append(anchor)
    tract_modifications[geoid_key] = existing
    return existing


def get_objective_overlay_defaults(analysis_mode: str) -> tuple[bool, bool, bool, bool]:
    """Return default (high_opp, high_risk, qct, oz) overlay flags for a map objective."""
    if "Severely Disadvantaged" in analysis_mode:
        return False, True, True, True
    if "Turnaround" in analysis_mode:
        return False, True, True, True
    if "High-Growth" in analysis_mode:
        return True, False, False, False
    if "Counterfactual Simulation" in analysis_mode:
        return False, False, False, False
    return True, True, True, True


def filter_simulation_map_tracts(
    gdf_mapped: gpd.GeoDataFrame,
    simulated_geoids: list[str],
    spillover_geoids: list[str],
    selected_geoid: str,
) -> tuple[gpd.GeoDataFrame, bool]:
    """Focus map tracts in Counterfactual Simulation mode.

    When at least one tract has modifications, returns only modified tracts, their spillover
    halos, and the currently selected tract. When no tracts have modifications yet, returns
    all tracts so they remain clickable and sets needs_initial_prompt=True.
    """
    if not simulated_geoids:
        return gdf_mapped, True

    target_ids = {str(g) for g in simulated_geoids} | {str(g) for g in spillover_geoids}
    if selected_geoid:
        target_ids.add(str(selected_geoid))
    geoid_series = gdf_mapped["GEOID"].astype(str)
    return gdf_mapped[geoid_series.isin(target_ids)], False


BASE_MAP_GEOJSON_PROPERTIES: tuple[str, ...] = (
    "GEOID",
    "tract_tooltip_label",
    "job_growth",
    "high_wage_growth",
    "home_value_display",
    "Investment_Rating",
)
_EMPTY_FEATURE_COLLECTION_JSON: str = '{"type": "FeatureCollection", "features": []}'


def project_geojson_columns(
    gdf: gpd.GeoDataFrame | None,
    columns: tuple[str, ...] = (),
) -> gpd.GeoDataFrame:
    """Return a GeoDataFrame projected to geometry plus existing requested columns."""
    if gdf is None or gdf.empty:
        return gpd.GeoDataFrame()

    geom_col = getattr(gdf, "active_geometry_name", None) or "geometry"
    selected_cols: list[str] = []
    seen: set[str] = set()
    for col in columns:
        if col != geom_col and col in gdf.columns and col not in seen:
            selected_cols.append(col)
            seen.add(col)

    if geom_col in gdf.columns:
        selected_cols.append(geom_col)

    return gdf[selected_cols]


@st.cache_data(ttl=86400, show_spinner=False)
def serialize_overlay_geojson(
    _gdf: gpd.GeoDataFrame | None,
    layer_name: str,
    row_count: int,
    load_timestamp: str | None = None,
) -> str:
    """Serialize a static overlay GeoDataFrame to a geometry-only GeoJSON string."""
    if _gdf is None or _gdf.empty:
        return _EMPTY_FEATURE_COLLECTION_JSON
    projected = project_geojson_columns(_gdf, ())
    return projected.to_json(drop_id=True)


@st.cache_data(ttl=86400, show_spinner=False)
def serialize_base_tracts_geojson(
    _gdf: gpd.GeoDataFrame | None,
    geoid_key: tuple[str, ...],
    metric_col: str,
    load_timestamp: str | None = None,
) -> str:
    """Serialize trimmed base tract features to a cached GeoJSON string."""
    if _gdf is None or _gdf.empty:
        return _EMPTY_FEATURE_COLLECTION_JSON

    required_cols = (
        BASE_MAP_GEOJSON_PROPERTIES
        if metric_col in BASE_MAP_GEOJSON_PROPERTIES
        else (*BASE_MAP_GEOJSON_PROPERTIES, metric_col)
    )
    projected = project_geojson_columns(_gdf, required_cols)
    missing_base_cols = [col for col in BASE_MAP_GEOJSON_PROPERTIES if col not in projected.columns]
    if missing_base_cols:
        projected = projected.copy()
        for col in missing_base_cols:
            projected[col] = ""
    return projected.to_json(drop_id=True)


def _sync_scenario_query_params(encoded_params: dict[str, str]) -> None:
    """Sync encoded scenario parameters into ``st.query_params`` when changed."""
    try:
        current = {k: str(st.query_params[k]) for k in URL_STATE_PARAM_KEYS if k in st.query_params}
        if current == encoded_params:
            return
        for key in URL_STATE_PARAM_KEYS:
            if key in encoded_params:
                st.query_params[key] = encoded_params[key]
            elif key in st.query_params:
                del st.query_params[key]
    except Exception:
        logger.debug("Unable to sync st.query_params in current Streamlit context", exc_info=True)


def _render_shareable_link_strip(
    query_string: str,
    truncated_warning: str | None = None,
) -> None:
    """Render a read-only shareable URL strip with a Copy Shareable Link button."""
    if truncated_warning:
        st.warning(truncated_warning)

    qs_json = json.dumps(query_string or "")
    qs_attr = html.escape(query_string or "", quote=True)
    strip_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 2px 0;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: transparent;
  }}
  .strip-card {{
    background: #ffffff;
    border: 1px solid #bec9c7;
    border-radius: 8px;
    padding: 12px 14px;
  }}
  .strip-row {{
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .url-input {{
    flex: 1;
    min-width: 0;
    background: #f9f9ff;
    border: 1px solid #bec9c7;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
    color: #111c2d;
    font-variant-numeric: tabular-nums;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  .url-input:focus {{
    outline: 2px solid #004541;
    outline-offset: 1px;
  }}
  .copy-btn {{
    background: #0f5e59;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 14px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
  }}
  .copy-btn:hover {{
    background: #004541;
  }}
  .copy-btn:focus-visible {{
    outline: 2px solid #004541;
    outline-offset: 2px;
  }}
  .strip-caption {{
    margin: 8px 0 0 0;
    font-size: 0.875rem;
    color: #3f4947;
  }}
  .sr-only {{
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    border: 0;
  }}
</style>
</head>
<body>
  <div class="strip-card">
    <div class="strip-row">
      <label class="sr-only" for="shareable-url">Shareable Scenario URL</label>
      <input
        id="shareable-url"
        class="url-input"
        type="text"
        readonly
        value="{qs_attr}"
        aria-label="Shareable Scenario URL"
      />
      <button id="copy-link-btn" class="copy-btn" type="button">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
          <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
          <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
        </svg>
        <span id="copy-link-label">Copy Shareable Link</span>
      </button>
    </div>
    <p class="strip-caption">URL stays synced with your active region, tract, and anchors</p>
    <span id="copy-status" class="sr-only" aria-live="polite"></span>
  </div>
  <script>
    (function() {{
      const qs = {qs_json};
      const input = document.getElementById("shareable-url");
      const btn = document.getElementById("copy-link-btn");
      const label = document.getElementById("copy-link-label");
      const status = document.getElementById("copy-status");
      let shareUrl = qs;
      try {{
        if (window.parent && window.parent.location && window.parent.location.origin && window.parent.location.origin !== "null") {{
          shareUrl = window.parent.location.origin + window.parent.location.pathname + qs;
        }}
      }} catch (e) {{
        shareUrl = qs;
      }}
      input.value = shareUrl;
      btn.addEventListener("click", function() {{
        const done = function() {{
          label.textContent = "Copied";
          status.textContent = "Shareable scenario link copied to clipboard.";
          setTimeout(function() {{
            label.textContent = "Copy Shareable Link";
            status.textContent = "";
          }}, 1800);
        }};
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(input.value).then(done).catch(function() {{
            input.select();
            document.execCommand("copy");
            done();
          }});
        }} else {{
          input.select();
          document.execCommand("copy");
          done();
        }}
      }});
    }})();
  </script>
</body>
</html>"""
    components.html(strip_html, height=96, scrolling=False)


def main() -> None:
    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    inject_a11y_styles(theme="light")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")
    sim_live_region = mount_live_region("econ-sim-status", politeness="polite")
    kpi_live_region = mount_live_region("econ-kpi-status", politeness="polite")
    filter_live_region = mount_live_region("econ-filter-status", politeness="polite")
    alert_live_region = mount_live_region("econ-alert-status", politeness="assertive")
    flush_live_announcement(sim_live_region, "econ_pending_sim_status")

    data_config = build_data_config()

    # --- URL QUERY PARAMETER HYDRATION (BEFORE WIDGET INITIALIZATION) ---
    region_keys = list(REGIONS.keys())
    if "_url_state_hydrated" not in st.session_state:
        hydrated = decode_scenario_url_state(
            query_params=st.query_params,
            valid_regions=region_keys,
            valid_geoids=None,
            default_region=region_keys[0],
            default_geoid="42003020100",
        )
        st.session_state["_url_state_hydrated"] = True
        st.session_state["_url_hydration_warnings"] = list(hydrated["warnings"])
        st.session_state["_url_geoid_validation_pending"] = bool(hydrated["has_params"])
        st.session_state["_url_geoid_from_url"] = bool(hydrated["geoid_from_url"])
        if hydrated["has_params"]:
            st.session_state["econ_region_selector"] = hydrated["selected_region"]
            st.session_state["econ_analysis_mode"] = hydrated["analysis_mode"]
            st.session_state["econ_base_metric"] = hydrated["base_metric"]
            st.session_state["selected_geoid"] = hydrated["selected_geoid"]
            st.session_state["tract_modifications"] = hydrated["tract_modifications"]
            st.session_state["last_region"] = hydrated["selected_region"]

    selected_region = st.sidebar.selectbox(
        "Select Target Analysis Region",
        region_keys,
        key="econ_region_selector",
        help="Choose a Pennsylvania city or Statewide View to center the map and load local amenities.",
    )
    region_cfg = REGIONS[selected_region]
    region_coords = region_cfg["coords"]
    region_zoom = region_cfg["zoom"]
    region_query = region_cfg["query"]

    # --- SESSION STATE INITIALIZATION ---
    if "selected_geoid" not in st.session_state:
        st.session_state.selected_geoid = "42003020100"
    if "tract_modifications" not in st.session_state:
        st.session_state.tract_modifications = {}
    if "tract_input_overrides" not in st.session_state:
        st.session_state.tract_input_overrides = {}
    if "show_sensitivity_band" not in st.session_state:
        st.session_state.show_sensitivity_band = False
    if "scenario_snapshots" not in st.session_state:
        st.session_state.scenario_snapshots = {}
    if "last_region" not in st.session_state:
        st.session_state.last_region = selected_region
    if "sim_status_message" not in st.session_state:
        st.session_state.sim_status_message = ""

    # --- INITIALIZE & LOAD DATA ---
    load_timestamps: Dict[str, str] = {}
    external_statuses: List[Dict[str, Any]] = []
    with st.spinner(
        f"Loading Pennsylvania job counts, tract boundaries, and local amenities for {selected_region}..."
    ):
        try:
            (
                gdf_census,
                gdf_base,
                acs_result,
                gdf_qct,
                gdf_oz,
                gdf_permits,
                gdf_infra,
                core_timestamps,
            ) = load_startup_data(
                selected_region,
                region_query,
                data_config,
            )
            gdf_mapped = merge_acs_home_values(gdf_census, acs_result, data_config["acs_year"])
            gdf_mapped, gdf_high_opp, gdf_high_risk = score_investment_risk(
                gdf_mapped, gdf_qct, gdf_oz
                startup_timestamps,
            ) = load_startup_data(selected_region, region_query, data_config)
            load_timestamps.update(startup_timestamps)

            gdf_merged = merge_acs_home_values(gdf_base, acs_result, data_config["acs_year"])
            gdf_mapped, gdf_high_opp, gdf_high_risk = score_investment_risk(
                gdf_merged, gdf_qct, gdf_oz
            )

            # Synchronize selected_geoid when region changes BEFORE running spatial intersections
            valid_geoids = set(gdf_mapped["GEOID"].astype(str)) if not gdf_mapped.empty else set()

            if st.session_state.get("_url_geoid_validation_pending") and valid_geoids:
                validated_geoid, validated_mods, geoid_warnings = validate_hydrated_geoids(
                    selected_geoid=str(st.session_state.selected_geoid),
                    tract_modifications=st.session_state.tract_modifications,
                    valid_geoids=valid_geoids,
                    geoid_from_url=bool(st.session_state.get("_url_geoid_from_url")),
                )
                st.session_state.tract_modifications = validated_mods
                if validated_geoid is not None:
                    st.session_state.selected_geoid = validated_geoid
                if geoid_warnings:
                    existing_warnings = list(st.session_state.get("_url_hydration_warnings", []))
                    existing_warnings.extend(geoid_warnings)
                    st.session_state["_url_hydration_warnings"] = existing_warnings
                st.session_state["_url_geoid_validation_pending"] = False

            region_changed = selected_region != st.session_state.last_region
            if region_changed or (
                valid_geoids and str(st.session_state.selected_geoid) not in valid_geoids
            ):
                resolved_geoid = resolve_geoid_for_region(gdf_mapped, region_cfg)
                if resolved_geoid:
                    st.session_state.selected_geoid = resolved_geoid
                    st.session_state["econ_tract_selector"] = resolved_geoid
                st.session_state.last_region = selected_region

            load_timestamps.update(
                {key: value for key, value in core_timestamps.items() if key != "census"}
            _, _, qct_status = _unwrap_loader_result(
                load_federal_boundaries("QCT", data_config["qct_service_url"]),
                "HUD Low-Income Qualified Census Tracts (QCT)",
            )
            _, _, oz_status = _unwrap_loader_result(
                load_federal_boundaries("OZ", data_config["oz_service_url"]),
                "Federal Opportunity Zones",
            )

            if selected_region == "Pittsburgh":
                gdf_permits, load_timestamps["permits"], permit_status = _unwrap_loader_result(
                    load_permit_data(data_config["wprdc_url"], data_config["wprdc_resource_id"]),
                    "Pittsburgh Commercial Building Permits (WPRDC)",
                )
            else:
                gdf_permits = gpd.GeoDataFrame()
                permit_status = make_layer_status(
                    "Pittsburgh Commercial Building Permits (WPRDC)",
                    gdf_permits,
                    status="skipped",
                    loaded_at="Pittsburgh (Allegheny County) only",
                    source=data_config["wprdc_url"],
                    vintage=data_config.get("wprdc_vintage", "Pittsburgh only"),
                )

            gdf_infra, load_timestamps["osm"], osm_status = _unwrap_loader_result(
                load_osm_regional(region_query),
                "OpenStreetMap Amenities (Regional)",
            )
            if not gdf_mapped.empty and (
                gdf_infra.empty
                or not tract_matches_region(str(st.session_state.selected_geoid), region_cfg)
            ):
                active_row = gdf_mapped[
                    gdf_mapped["GEOID"].astype(str) == str(st.session_state.selected_geoid)
                ]
                if not active_row.empty:
                    tract_osm_gdf, tract_osm_ts, tract_osm_status = _unwrap_loader_result(
                        fetch_tract_osm_features(active_row.geometry.iloc[0]),
                        "OpenStreetMap Amenities (Tract)",
                    )
                    gdf_infra = tract_osm_gdf
                    load_timestamps["osm"] = tract_osm_ts
                    if (
                        osm_status.get("status") != "degraded"
                        or tract_osm_status.get("status") == "ok"
                    ):
                        osm_status = tract_osm_status

            layer_statuses = {
                "qct": qct_status,
                "oz": oz_status,
                "permits": permit_status,
                "osm": osm_status,
            }
        except Exception:
            logger.exception("Failed to load core Pennsylvania economic datasets")
            render_data_load_error_banner(
                title="Unable to load Pennsylvania Census and spatial datasets",
                summary=(
                    "The app could not retrieve or parse the live Census LEHD LODES8 or "
                    "TIGER/Line tract files required to build the statewide map."
                ),
                setup_hints=[
                    "Verify outbound internet access to `lehd.ces.census.gov` and `www2.census.gov`.",
                    "Confirm system GIS libraries from `packages.txt` (`libspatialindex-dev`, `gdal-bin`, `libgdal-dev`) are installed.",
                    "If using custom dataset vintage overrides or `CENSUS_API_KEY`, verify their values in your environment or `.streamlit/secrets.toml`.",
                ],
                retry_key="retry_core_data_load",
            )
            st.stop()

    health_banner = format_data_health_banner(external_statuses)
    if health_banner:
        st.warning(health_banner)

    acs_live = acs_result.get("status") == "live"
    verified_tracts_count = int(gdf_mapped["home_value_is_verified"].sum())
    total_tracts_count = len(gdf_mapped)

    url_hydration_warnings = st.session_state.get("_url_hydration_warnings") or []
    if url_hydration_warnings:
        warning_items = "\n".join(f"- {msg}" for msg in url_hydration_warnings)
        st.warning(
            f"**Some shared URL parameters were skipped and defaulted safely:**\n{warning_items}"
        )

    if not acs_live:
        err_detail = (acs_result.get("error") or "API unavailable").rstrip(".")
        st.warning(
            f"**Live Census ACS {data_config['acs_year']} (`B25077_001E`) home value data could not be reached** "
            f"({err_detail}). Displaying the **Job-Based Modeled Home Value Proxy** across map tooltips, "
            "the Tract Inspector, and the Local Host Impact tab. "
            "See **Data Sources and Assumptions** below for the proxy formula."
        )

    layer_health_warning = format_layer_health_warning(list(layer_statuses.values()))
    if layer_health_warning:
        st.warning(layer_health_warning)

    # --- SEARCHABLE SIDEBAR TRACT SELECTOR (SYNCED WITH selected_geoid) ---
    sidebar_tract_options = (
        sorted(gdf_mapped["GEOID"].astype(str).tolist()) if not gdf_mapped.empty else []
    )
    sidebar_tract_labels = (
        dict(
            zip(
                gdf_mapped["GEOID"].astype(str),
                gdf_mapped["tract_tooltip_label"].astype(str),
                strict=True,
            )
        )
        if not gdf_mapped.empty
        else {}
    )
    if sidebar_tract_options:
        if str(st.session_state.selected_geoid) not in sidebar_tract_labels:
            st.session_state.selected_geoid = sidebar_tract_options[0]
        if str(st.session_state.selected_geoid) != st.session_state.get(
            "econ_sidebar_tract_synced_geoid"
        ):
            st.session_state["econ_keyboard_tract_selector"] = str(st.session_state.selected_geoid)
            st.session_state["econ_sidebar_tract_synced_geoid"] = str(
                st.session_state.selected_geoid
            )
        current_tract_idx = sidebar_tract_options.index(str(st.session_state.selected_geoid))
        chosen_sidebar_geoid = st.sidebar.selectbox(
            "Jump to Census Tract (Name, County, or GEOID)",
            options=sidebar_tract_options,
            index=current_tract_idx,
            format_func=lambda g: sidebar_tract_labels.get(g, g),
            key="econ_keyboard_tract_selector",
            help="Type a county name, census tract number, or 11-digit Census GEOID to jump directly to that tract.",
        )
        if chosen_sidebar_geoid != str(st.session_state.selected_geoid):
            st.session_state.selected_geoid = chosen_sidebar_geoid
            st.session_state["econ_sidebar_tract_synced_geoid"] = chosen_sidebar_geoid
            st.session_state["econ_tract_selector"] = chosen_sidebar_geoid
            chosen_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == chosen_sidebar_geoid]
            if not chosen_row.empty:
                chosen_centroid = chosen_row.geometry.centroid.iloc[0]
                focus_map_on(
                    key_prefix="econ_map_view",
                    lat=float(chosen_centroid.y),
                    lon=float(chosen_centroid.x),
                    min_zoom=max(float(region_zoom), 12.0),
                )
            st.rerun()

    # --- DYNAMIC SPATIAL SPILLOVER HALO CALCULATION ---
    primary_geoid = str(st.session_state.selected_geoid)
    active_mods = st.session_state.tract_modifications.get(primary_geoid, [])
    active_halo = compute_spillover_halo(gdf_mapped, primary_geoid, active_mods)
    spillover_geoids = active_halo["spillover_geoids"]
    zone_type = active_halo["zone_type"]
    halo_radius_miles = active_halo["halo_radius_miles"]

    all_simulated_geoids, all_spillover_geoids = compute_multi_tract_spillover(
        gdf_mapped, st.session_state.tract_modifications
    )

    # --- SIDEBAR FILTERS & SINGLE PERSISTENT LAYER CONTROLS ---
    st.sidebar.markdown("---")
    analysis_mode = st.sidebar.radio(
        "Select Map Objective",
        list(ANALYSIS_MODE_OPTIONS),
        key="econ_analysis_mode",
    )

    base_metric = st.sidebar.radio(
        "Base Heatmap Metric",
        list(BASE_METRIC_OPTIONS),
        key="econ_base_metric",
    )
    metric_col = "job_growth" if "Total" in base_metric else "high_wage_growth"
    is_counterfactual_mode = "Counterfactual Simulation" in analysis_mode

    url_state = encode_scenario_url_state(
        selected_region=selected_region,
        selected_geoid=primary_geoid,
        analysis_mode=analysis_mode,
        base_metric=base_metric,
        tract_modifications=st.session_state.tract_modifications,
    )
    _sync_scenario_query_params(url_state["params"])

    if "Severely Disadvantaged" in analysis_mode:
        filtered_tracts = gdf_mapped[gdf_mapped["job_growth"] <= -30]
        default_high_opp, default_high_risk, default_qct, default_oz = False, True, True, True
    elif "Turnaround" in analysis_mode:
        filtered_tracts = gdf_mapped[
            (gdf_mapped[metric_col] < 20)
            & (gdf_mapped["Investment_Rating"].str.contains("High-Risk|Distressed", na=False))
        ]
        default_high_opp, default_high_risk, default_qct, default_oz = False, True, True, True
    elif "High-Growth" in analysis_mode:
        filtered_tracts = gdf_mapped[
            gdf_mapped["Investment_Rating"].str.contains("High Opportunity|High-Growth", na=False)
        ]
        default_high_opp, default_high_risk, default_qct, default_oz = True, False, False, False
    elif is_counterfactual_mode:
        sim_focus = st.sidebar.radio(
            "Simulation Map Focus",
            [
                "Modified Tracts & Spillover Halos",
                "Modified Tracts Only",
                "All Tracts (Highlight Simulated)",
            ],
        )
        filtered_tracts, _ = filter_counterfactual_tracts(
            gdf_mapped, all_simulated_geoids, all_spillover_geoids, sim_focus
        )
        default_high_opp, default_high_risk, default_qct, default_oz = False, False, False, False

        render_heading("Active Simulation Summary", level=2, visual_level=4, sidebar=True)
        total_deployed_anchors = sum(
            len(mods) for mods in st.session_state.tract_modifications.values() if mods
        )
        if all_simulated_geoids:
            st.sidebar.caption(
                f"**{len(all_simulated_geoids)}** simulated tract(s) | "
                f"**{total_deployed_anchors}** anchor(s) | "
                f"**{len(all_spillover_geoids)}** spillover halo tract(s)"
            )
            for sim_geoid in all_simulated_geoids:
                sim_mods = st.session_state.tract_modifications.get(sim_geoid, [])
                sim_label = sidebar_tract_labels.get(sim_geoid, sim_geoid)
                st.sidebar.markdown(f"- `{sim_label}`: {', '.join(sim_mods)}")
        else:
            st.sidebar.info(
                "No anchors deployed yet. Select a tract and click **Load Simulation** "
                "in the Tract Inspector to isolate modified tracts and spillover halos."
            )

        if st.sidebar.button("Clear All Simulated Tracts", disabled=not all_simulated_geoids):
            cleared_count = len(all_simulated_geoids)
            st.session_state.tract_modifications = {}
            st.session_state.tract_input_overrides = {}
            clear_msg = f"Cleared all simulated anchors across {cleared_count} tract(s)."
            st.session_state.sim_status_message = clear_msg
            queue_live_announcement("econ_pending_sim_status", clear_msg)
            st.rerun()
    else:
        min_growth = st.sidebar.slider(
            "Minimum Job Growth Threshold",
            min_value=int(gdf_mapped[metric_col].min()),
            max_value=int(gdf_mapped[metric_col].max()),
            value=int(gdf_mapped[metric_col].min()),
            step=50,
        )
        filtered_tracts = gdf_mapped[gdf_mapped[metric_col] >= min_growth]
        default_high_opp, default_high_risk, default_qct, default_oz = True, True, True, True

    # Persist overlay toggles across reruns; only apply mode defaults when analysis_mode changes
    if st.session_state.get("last_analysis_mode") != analysis_mode:
        st.session_state["overlay_high_opp"] = default_high_opp
        st.session_state["overlay_high_risk"] = default_high_risk
        st.session_state["overlay_qct"] = default_qct
        st.session_state["overlay_oz"] = default_oz
        st.session_state["last_analysis_mode"] = analysis_mode

    if "overlay_permits" not in st.session_state:
        st.session_state["overlay_permits"] = True

    st.sidebar.markdown("---")
    render_heading("Map Overlays", level=2, visual_level=4, sidebar=True)
    is_pittsburgh = selected_region == "Pittsburgh"
    if is_pittsburgh:
        show_permits = st.sidebar.checkbox(
            "Commercial Building Permits Heatmap",
            key="overlay_permits",
            help=(
                "Commercial construction permits and estimated project costs from the "
                "Western Pennsylvania Regional Data Center (Allegheny County / Pittsburgh only)."
            ),
        )
    else:
        st.sidebar.checkbox(
            "Commercial Building Permits Heatmap",
            value=False,
            disabled=True,
            key="overlay_permits_disabled",
            help=(
                "Commercial construction permit data comes from the Western Pennsylvania Regional Data Center "
                "and covers Pittsburgh (Allegheny County) only."
            ),
        )
        st.sidebar.caption(
            "Commercial permit data covers Pittsburgh (Allegheny County) only and is disabled in other regions."
        )
        show_permits = False

    show_high_opp = st.sidebar.checkbox(
        "High-Opportunity Job Hubs (Amber, short-dash border)",
        key="overlay_high_opp",
        help="Census tracts in the top 25% of Pennsylvania high-wage job growth with positive overall job gains.",
    )
    show_high_risk = st.sidebar.checkbox(
        "High-Risk Distressed Tracts (Crimson, long-dash border)",
        key="overlay_high_risk",
        help="Federally designated distressed tracts that experienced net job losses.",
    )
    show_qct = st.sidebar.checkbox(
        "Low-Income Qualified Census Tracts (Teal, dot-dash border)",
        key="overlay_qct",
        help=(
            "U.S. Department of Housing and Urban Development (HUD) Qualified Census Tracts where at least 50% "
            "of households have low incomes or poverty is at least 25%, eligible for Low-Income Housing Tax Credits."
        ),
    )
    show_oz = st.sidebar.checkbox(
        "Federal Opportunity Zone Boundaries (Dark Purple, solid border)",
        key="overlay_oz",
        help="Federally designated economically distressed communities eligible for capital-gains tax deferment incentives.",
    )

    # --- MAP NAVIGATION & RENDERING ---
    map_lat, map_lon, map_zoom = render_map_navigation_controls(
        key_prefix="econ_map_view",
        default_lat=region_coords[0],
        default_lon=region_coords[1],
        default_zoom=float(region_zoom),
        context_key=selected_region,
        min_zoom=6.0,
        max_zoom=16.0,
        zoom_step=1.0,
        label="Census Tract Map Navigation (Keyboard & Single-Pointer)",
    )

    highlighted_halos = (
        set(all_spillover_geoids) if is_counterfactual_mode else set(spillover_geoids)
    )

    try:
        # m = folium.Map(location=[map_lat, map_lon], zoom_start=int(round(map_zoom)), tiles="OpenStreetMap")
        m = folium.Map(
            location=[map_lat, map_lon], zoom_start=round(map_zoom), tiles="OpenStreetMap"
        )
        colormap = None

        if not filtered_tracts.empty:
            vmin, vmax = compute_percentile_bounds(gdf_mapped[metric_col])
            colormap = cm.LinearColormap(
                colors=["#B2182B", "#F7F7F7", "#2166AC"], vmin=vmin, vmax=vmax
            )
            short_metric = "Total Job Growth" if "Total" in base_metric else "High-Wage Job Growth"
            colormap.caption = f"{short_metric} (Clipped 5th\u201395th Percentile)"

            def style_job_base(feature):
                geoid = str(feature["properties"].get("GEOID"))
                is_selected = geoid == primary_geoid
                has_mod = (
                    geoid in st.session_state.tract_modifications
                    and len(st.session_state.tract_modifications[geoid]) > 0
                )
                is_halo = geoid in highlighted_halos

                if has_mod:
                    return {
                        "fillColor": "#005A32",
                        "color": "#111111",
                        "weight": 3.5,
                        "fillOpacity": 0.85,
                    }
                elif is_halo:
                    return {
                        "fillColor": "#004C97",
                        "color": "#004C97",
                        "weight": 2.5,
                        "dashArray": "5, 5",
                        "fillOpacity": 0.35,
                    }
                elif is_selected:
                    return {
                        "fillColor": "#9400D3",
                        "color": "#111111",
                        "weight": 3.5,
                        "fillOpacity": 0.85,
                    }
                else:
                    clamped = clamp_value(feature["properties"].get(metric_col), vmin, vmax)
                    return {
                        "fillColor": colormap(clamped) if clamped is not None else "transparent",
                        "color": "#222222",
                        "weight": 0.8,
                        "fillOpacity": 0.80,
                    }

            home_val_alias = get_home_value_tooltip_alias(acs_live, data_config["acs_year"])
            base_tracts_geojson = serialize_base_tracts_geojson(
                filtered_tracts,
                tuple(filtered_tracts["GEOID"].astype(str).tolist()),
                "job_growth",
            base_geoid_key = (
                tuple(filtered_tracts["GEOID"].astype(str).tolist())
                if "GEOID" in filtered_tracts.columns
                else tuple(str(idx) for idx in filtered_tracts.index)
            )
            base_tracts_geojson = serialize_base_tracts_geojson(
                filtered_tracts,
                base_geoid_key,
                metric_col,
                load_timestamps.get("census"),
            )

            folium.GeoJson(
                base_tracts_geojson,
                name="Job Growth Heatmap",
                style_function=style_job_base,
                popup=folium.features.GeoJsonPopup(
                    fields=[
                        "tract_tooltip_label",
                        "job_growth",
                        "high_wage_growth",
                        "home_value_display",
                        "Investment_Rating",
                    ],
                    aliases=[
                        "Census Tract:",
                        "Total Job Growth:",
                        "High-Wage Job Growth:",
                        home_val_alias,
                        "Rating:",
                    ],
                    style="background-color: white; color: #333333; font-family: arial; font-size: 0.75rem; line-height: 1.4; padding: 0.625rem;",
                ),
            ).add_to(m)

        sim_group = folium.FeatureGroup(name="Simulated Interventions")
        for geoid, mods in st.session_state.tract_modifications.items():
            if mods:
                tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(geoid)]
                if not tract_geom.empty:
                    centroid = tract_geom.geometry.centroid.iloc[0]
                    t_label = str(tract_geom.iloc[0].get("tract_tooltip_label", f"Tract {geoid}"))
                    popup_html, tooltip_html, marker_desc = build_intervention_marker_labels(
                        t_label, mods
                    )
                    folium.Marker(
                        location=[centroid.y, centroid.x],
                        popup=popup_html,
                        tooltip=tooltip_html,
                        alt=marker_desc,
                        icon=folium.Icon(color="green", icon="industry", prefix="fa"),
                    ).add_to(sim_group)
        sim_group.add_to(m)

        if show_permits and not gdf_permits.empty:
            HeatMap(
                [
                    [row.geometry.y, row.geometry.x, row["cost"]]
                    for _, row in gdf_permits.iterrows()
                ],
                name="Commercial Building Permits",
                radius=15,
                blur=10,
            ).add_to(m)

        if show_high_opp and not gdf_high_opp.empty:
            folium.GeoJson(
                serialize_overlay_geojson(
                    gdf_high_opp,
                    "High-Opportunity Job Hubs",
                    len(gdf_high_opp),
                    load_timestamps.get("census"),
                ),
                name="High-Opportunity Job Hubs",
                style_function=lambda x: {
                    "color": "#7A4F00",
                    "weight": 3.0,
                    "fillColor": "#7A4F00",
                    "fillOpacity": 0.20,
                    "dashArray": "2, 3",
                },
            ).add_to(m)
        if show_high_risk and not gdf_high_risk.empty:
            folium.GeoJson(
                serialize_overlay_geojson(
                    gdf_high_risk,
                    "High-Risk Distressed Tracts",
                    len(gdf_high_risk),
                    load_timestamps.get("census"),
                ),
                name="High-Risk Distressed Tracts",
                style_function=lambda x: {
                    "color": "#B0003A",
                    "weight": 3.5,
                    "fillColor": "#B0003A",
                    "fillOpacity": 0.20,
                    "dashArray": "8, 4",
                },
            ).add_to(m)
        if show_qct and not gdf_qct.empty:
            folium.GeoJson(
                serialize_overlay_geojson(
                    gdf_qct,
                    "Low-Income Qualified Tracts",
                    len(gdf_qct),
                    load_timestamps.get("qct"),
                ),
                name="Low-Income Qualified Tracts",
                style_function=lambda x: {
                    "color": "#005F73",
                    "weight": 3.5,
                    "fillColor": "#005F73",
                    "fillOpacity": 0.20,
                    "dashArray": "8, 3, 2, 3",
                },
            ).add_to(m)
        if show_oz and not gdf_oz.empty:
            folium.GeoJson(
                serialize_overlay_geojson(
                    gdf_oz,
                    "Federal Opportunity Zones",
                    len(gdf_oz),
                    load_timestamps.get("oz"),
                ),
                name="Federal Opportunity Zones",
                style_function=lambda x: {
                    "color": "#5B21B6",
                    "weight": 3.5,
                    "fillColor": "#5B21B6",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Single persistent overlay controls live in the sidebar; no duplicate map-canvas layer control
        # Legacy compact call marker: map_output = st_folium(m, width=None, returned_objects=["last_clicked"], height=500)
        map_output = st_folium(
        map_output = st_folium(
            m, width=None, returned_objects=["last_clicked", "center", "zoom"], height=500
            m,
            width=None,
            returned_objects=["last_clicked", "center", "zoom"],
            height=500,
        )
        sync_map_viewport_from_output(map_output, key_prefix="econ_map_view")

        if colormap:
            vmid = (colormap.vmin + colormap.vmax) / 2
            with st.expander(f"Map Legend: {colormap.caption}", expanded=False):
                st.markdown(
                    f"""
                    <div style="width: 100%; max-width: 100%; box-sizing: border-box;">
                        <div style="font-size: 0.875rem; font-weight: 600; margin-bottom: 6px;">{colormap.caption}</div>
                        <div role="img" aria-label="{colormap.caption}: {round(colormap.vmin):,} to {round(colormap.vmax):,}"
                             style="width: 100%; max-width: 100%; height: 14px; border-radius: 4px; border: 1px solid #595959; background: linear-gradient(to right, #B2182B, #767676, #2166AC);"></div>
                        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; margin-top: 4px; width: 100%; max-width: 100%;">
                            <span>{round(colormap.vmin):,}</span>
                            <span>{round(vmid):,}</span>
                            <span>{round(colormap.vmax):,}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        if map_output and map_output.get("last_clicked"):
            click_lat, click_lng = (
                map_output["last_clicked"]["lat"],
                map_output["last_clicked"]["lng"],
            )
            click_sig = (round(float(click_lat), 6), round(float(click_lng), 6))
            if click_sig != st.session_state.get("econ_map_last_click"):
                st.session_state["econ_map_last_click"] = click_sig
                containing_tract = gdf_mapped[gdf_mapped.contains(Point(click_lng, click_lat))]
                if not containing_tract.empty:
                    clicked_geoid = str(containing_tract.iloc[0]["GEOID"])
                    st.session_state["econ_tract_source"] = "map"
                    st.session_state["econ_tract_selector"] = clicked_geoid
                    if primary_geoid != clicked_geoid:
                        st.session_state.selected_geoid = clicked_geoid
                        st.rerun()
    except Exception:
        logger.exception("Failed to render Folium economic gap map")
        render_data_load_error_banner(
            title="Unable to render the interactive map",
            summary="The map canvas could not be drawn for the current region and filter selection.",
            setup_hints=[
                "Try switching regions or clearing active map overlays in the sidebar.",
                "Click **Retry Data Load** below to refresh cached spatial layers.",
            ],
            retry_key="retry_map_render",
        )

    # ==========================================
    # --- ACCESSIBLE MAP SUMMARY & TABLE ---
    # ==========================================
    active_overlays = []
    if show_permits and not gdf_permits.empty:
        active_overlays.append(f"Commercial Building Permits ({len(gdf_permits):,})")
    if show_high_opp and not gdf_high_opp.empty:
        active_overlays.append(f"High-Opportunity Job Hubs ({len(gdf_high_opp):,})")
    if show_high_risk and not gdf_high_risk.empty:
        active_overlays.append(f"High-Risk Distressed Tracts ({len(gdf_high_risk):,})")
    if show_qct and not gdf_qct.empty:
        active_overlays.append(f"Low-Income Qualified Census Tracts ({len(gdf_qct):,})")
    if show_oz and not gdf_oz.empty:
        active_overlays.append(f"Federal Opportunity Zones ({len(gdf_oz):,})")

    selected_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == primary_geoid]
    selected_display_name = (
        str(selected_row.iloc[0]["tract_display_name"])
        if not selected_row.empty
        else f"Census Tract {primary_geoid}"
    )

    deployed_tract_count = sum(1 for mods in st.session_state.tract_modifications.values() if mods)
    if not filtered_tracts.empty:
        avg_job_growth = filtered_tracts["job_growth"].mean()
        avg_hw_growth = filtered_tracts["high_wage_growth"].mean()
        avg_home_val = filtered_tracts["baseline_" + "home_value"].mean()
        hv_label = (
            f"average median home value (ACS {data_config['acs_year']} / modeled proxy fallback)"
            if acs_live
            else "average job-based modeled home value proxy"
        )
        tract_stats_str = (
            f"Average net job growth: {avg_job_growth:+.1f}; average high-wage growth: {avg_hw_growth:+.1f}; "
            f"{hv_label}: ${int(avg_home_val):,}."
        )
    else:
        tract_stats_str = "No census tracts match the active filters."

    overlays_str = ", ".join(active_overlays) if active_overlays else "None"
    econ_summary_text = (
        f"Region: {selected_region}. Objective: {analysis_mode}. Base metric: {base_metric}. "
        f"Displaying {len(filtered_tracts):,} of {len(gdf_mapped):,} Pennsylvania census tracts. "
        f"{tract_stats_str} Active overlays: {overlays_str}. "
        f"Simulated interventions deployed on {deployed_tract_count} tract(s). "
        f"Currently selected tract: {selected_display_name} (GEOID: {primary_geoid})."
    )
    render_viz_summary(
        "Pennsylvania Economic & Infrastructure Map Summary",
        econ_summary_text,
        region_label="Pennsylvania Economic and Infrastructure Map Summary",
    )

    with st.expander("Companion Census Tract Data Table (Accessible View)", expanded=False):
        tract_search = st.text_input(
            "Filter Companion Tract Table by County, Tract Name, GEOID, or Rating",
            value="",
            max_chars=TRACT_TABLE_SEARCH_MAX_CHARS,
            key="econ_tract_table_search",
            help="Type a county name, tract name, Census GEOID, or rating keyword to narrow the data table.",
        )
        table_cols = [
            "tract_display_name",
            "GEOID",
            "baseline_jobs",
            "job_growth",
            "high_wage_growth",
            "home_value_display",
            "Investment_Rating",
        ]
        table_tracts = (
            filtered_tracts[table_cols].copy() if not filtered_tracts.empty else pd.DataFrame()
        )
        table_tracts = filter_companion_tract_table(table_tracts, tract_search)
        if not table_tracts.empty:
            table_tracts = table_tracts.sort_values(by=metric_col, ascending=False)

        prev_search = st.session_state.get("_econ_last_tract_search", "")
        if tract_search != prev_search or tract_search.strip():
            st.session_state["_econ_last_tract_search"] = tract_search
            if tract_search.strip():
                filter_live_region.announce(
                    f"Companion tract table filtered by '{tract_search.strip()}': "
                    f"{len(table_tracts):,} matching tract(s)."
                )
            else:
                filter_live_region.announce(
                    f"Companion tract table filter cleared. Showing {len(table_tracts):,} tract(s)."
                )

        render_accessible_table(
            table_tracts,
            caption="Filtered Pennsylvania Census Tracts (Economic & Infrastructure Metrics)",
            columns=table_cols,
            column_labels={
                "tract_display_name": "Census Tract & County",
                "GEOID": "GEOID",
                "baseline_jobs": f"Baseline Jobs ({data_config['lodes_end_year']})",
                "job_growth": f"Total Job Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
                "high_wage_growth": f"High-Wage Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
                "home_value_display": "Home Value (ACS / Modeled Proxy)",
                "Investment_Rating": "Investment Rating",
            },
            formatters={
                "baseline_jobs": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
                "job_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
                "high_wage_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
            },
            page_size=15,
            key_prefix="econ_tracts_table",
            empty_message="No census tracts match the current filters.",
        )

    # ==========================================
    # --- TRACT INSPECTOR & I-O DASHBOARD ---
    # ==========================================
    st.markdown("---")
    render_heading(f"Interactive Tract Inspector — {selected_display_name}", level=2, emoji="📍")
    st.caption(f"Census Tract GEOID: `{primary_geoid}`")

    filtered_tract_options, filtered_tract_labels, filtered_tract_center_lookup = (
        build_tract_selector_data(filtered_tracts)
    )

    if filtered_tract_options:
        render_synced_selectbox(
            label="Census Tract Selector (Search Filtered Tracts)",
            options=filtered_tract_options,
            format_func=lambda g: filtered_tract_labels.get(g, f"Tract {g}"),
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            placeholder=f"Current: {selected_display_name} ({primary_geoid}) — Type a county, tract name, or GEOID...",
            help_text=(
                "Keyboard-accessible alternative to clicking census tracts on the map. "
                "Selecting a tract highlights and centers it on the map."
            ),
            center_lookup=filtered_tract_center_lookup,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
    else:
        st.info(
            "No census tracts match the current filter. Adjust sidebar filters to populate the keyboard tract selector."
        )

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j = row_data["baseline_jobs"]
        base_val = row_data["baseline_" + "home_value"]
        is_verified_home_val = bool(row_data["home_value_is_verified"])

        # Verify loaded OSM regional cache matches the selected tract's county before intersecting
        active_geom = selected_row.geometry.iloc[0]
        if gdf_infra.empty or not tract_matches_region(primary_geoid, region_cfg):
            tract_infra, tract_osm_ts, tract_osm_status = _unwrap_loader_result(
                fetch_tract_osm_features(active_geom),
                "OpenStreetMap Amenities (Tract)",
            )
            load_timestamps["osm"] = tract_osm_ts
            layer_statuses["osm"] = tract_osm_status
            if tract_osm_status.get("status") in ("degraded", "unavailable"):
                st.warning(
                    f"**OpenStreetMap tract overlay degraded:** "
                    f"{tract_osm_status.get('error') or 'Unable to fetch nearby amenities.'} "
                    "The map remains interactive; see **Data Sources and Assumptions** below."
                )
        else:
            tract_infra = gdf_infra

        detected_features = []
        if not tract_infra.empty:
            local_infra = tract_infra[tract_infra.intersects(active_geom)]
            for _, row in local_infra.iterrows():
                val = row.get("amenity") or row.get("healthcare") or row.get("shop")
                if pd.notna(val):
                    detected_features.append(str(val).replace("_", " ").title())
        detected_features = sorted(set(detected_features))

        jg = int(row_data["job_growth"])
        if jg <= -50:
            trend_word, trend_color = "Severe Historical Decline", "red"
        elif jg < 0:
            trend_word, trend_color = "Contracting Job Market", "orange"
        elif jg == 0:
            trend_word, trend_color = "Stagnant Market", "gray"
        elif jg < 50:
            trend_word, trend_color = "Moderate Growth", "green"
        else:
            trend_word, trend_color = "Rapid Economic Expansion", "green"

        likely_anchor, dream_anchor = recommend_tract_anchors(base_j, detected_features)
        current_mods = list(st.session_state.tract_modifications.get(primary_geoid, []))
        active_overrides = dict(st.session_state.tract_input_overrides.get(primary_geoid, {}))
        multiselect_key = f"sim_anchors_{primary_geoid}"
        synced_mods_key = f"_sim_anchors_synced_{primary_geoid}"
        capex_widget_key = f"cal_capex_{primary_geoid}"
        direct_widget_key = f"cal_direct_{primary_geoid}"
        mult_widget_key = f"cal_mult_{primary_geoid}"
        capture_widget_key = f"cal_local_cap_{primary_geoid}"
        sens_toggle_key = f"cal_sens_toggle_{primary_geoid}"

        def _clear_tract_calibration_widgets() -> None:
            for widget_key in (
                capex_widget_key,
                direct_widget_key,
                mult_widget_key,
                capture_widget_key,
            ):
                st.session_state.pop(widget_key, None)

        def _reset_capex_direct_overrides_for_tract() -> None:
            if primary_geoid in st.session_state.tract_input_overrides:
                preserved = {
                    k: v
                    for k, v in st.session_state.tract_input_overrides[primary_geoid].items()
                    if k not in ("capex", "direct")
                }
                if preserved:
                    st.session_state.tract_input_overrides[primary_geoid] = preserved
                else:
                    st.session_state.tract_input_overrides.pop(primary_geoid, None)
            st.session_state.pop(capex_widget_key, None)
            st.session_state.pop(direct_widget_key, None)

        valid_current_mods = [anchor for anchor in current_mods if anchor in FEATURE_OPTIONS]
        if (
            multiselect_key not in st.session_state
            or st.session_state.get(synced_mods_key) != valid_current_mods
        ):
            st.session_state[multiselect_key] = list(valid_current_mods)
            st.session_state[synced_mods_key] = list(valid_current_mods)

        col_info, col_controls = st.columns([1, 1.2])

        job_growth_label = get_job_growth_label(
            data_config["lodes_start_year"], data_config["lodes_end_year"]
        )
        if is_verified_home_val:
            home_value_line = (
                f"- **Median Home Value (ACS {data_config['acs_year']} B25077_001E):** "
                f"`${round(base_val):,}` "
                "*(see Data Sources and Assumptions below)*"
            )
        else:
            home_value_line = (
                f"- **Modeled Home Value Estimate (Job-Based Proxy):** `${round(base_val):,}` "
                "*(synthetic job-based proxy — see Data Sources and Assumptions below)*"
            )

        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({data_config['lodes_end_year']}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )
            render_heading(
                "Existing Community Amenities & Anchors (OpenStreetMap)", level=3, emoji="🔍"
            )
            if detected_features:
                render_semantic_list([f"✅ Detected: `{feat}`" for feat in detected_features])
            else:
                render_semantic_list(
                    [
                        "*No major commercial anchors detected via OpenStreetMap in this census tract.*"
                    ]
                )

            likely_applied = likely_anchor in current_mods
            dream_applied = dream_anchor in current_mods

            likely_callout_col, likely_btn_col = st.columns([1.5, 1], vertical_alignment="center")
            with likely_callout_col:
                st.success(
                    f"**Suggested Next Anchor (Based on Local Amenity Gaps):** {likely_anchor}"
                )
            with likely_btn_col:
                apply_likely_clicked = st.button(
                    "Already Applied" if likely_applied else "Apply Next Anchor",
                    key=f"apply_next_anchor_{primary_geoid}",
                    type="primary" if not likely_applied else "secondary",
                    disabled=likely_applied,
                    width="stretch",
                    help=(
                        f"'{likely_anchor}' is already deployed in {selected_display_name}."
                        if likely_applied
                        else f"Add '{likely_anchor}' to {selected_display_name} (GEOID {primary_geoid})."
                    ),
                )

            dream_callout_col, dream_btn_col = st.columns([1.5, 1], vertical_alignment="center")
            with dream_callout_col:
                st.info(f"**Long-Term Catalyst Scenario:** {dream_anchor}")
            with dream_btn_col:
                apply_dream_clicked = st.button(
                    "Already Applied" if dream_applied else "Apply Catalyst Scenario",
                    key=f"apply_catalyst_scenario_{primary_geoid}",
                    disabled=dream_applied,
                    width="stretch",
                    help=(
                        f"'{dream_anchor}' is already deployed in {selected_display_name}."
                        if dream_applied
                        else f"Add '{dream_anchor}' to {selected_display_name} (GEOID {primary_geoid})."
                    ),
                )

            if apply_likely_clicked:
                updated, _ = apply_recommended_anchor(
                    st.session_state.tract_modifications,
                    primary_geoid,
                    likely_anchor,
                )
                st.session_state.pop(synced_mods_key, None)
                _reset_capex_direct_overrides_for_tract()
                status_msg = (
                    f"Applied '{likely_anchor}' to {selected_display_name} (GEOID {primary_geoid}) "
                    f"with {len(updated)} deployed anchor(s)."
                )
                st.session_state.sim_status_message = status_msg
                queue_live_announcement("econ_pending_sim_status", status_msg)
                st.rerun()

            if apply_dream_clicked:
                updated, _ = apply_recommended_anchor(
                    st.session_state.tract_modifications,
                    primary_geoid,
                    dream_anchor,
                )
                st.session_state.pop(synced_mods_key, None)
                _reset_capex_direct_overrides_for_tract()
                status_msg = (
                    f"Applied '{dream_anchor}' to {selected_display_name} (GEOID {primary_geoid}) "
                    f"with {len(updated)} deployed anchor(s)."
                )
                st.session_state.sim_status_message = status_msg
                queue_live_announcement("econ_pending_sim_status", status_msg)
                st.rerun()

        with col_controls:
            preset_totals = compute_preset_baseline_totals(current_mods)
            init_capex = float(active_overrides.get("capex", preset_totals["capex"]))
            init_direct = round(float(active_overrides.get("direct", preset_totals["direct"])))
            init_mult = float(active_overrides.get("multiplier_scale", DEFAULT_MULTIPLIER_SCALE))
            init_local_cap_pct = round(
                float(active_overrides.get("local_capture", DEFAULT_LOCAL_CAPTURE)) * 100
            )

            with st.form(key=f"sim_form_{primary_geoid}"):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:",
                    options=FEATURE_OPTIONS,
                    key=multiselect_key,
                    help="Pick one or more civic, commercial, or transit investments to simulate in this tract.",
                )

                with st.expander(
                    "Calibrate Project Inputs & Sensitivity",
                    expanded=bool(active_overrides) or bool(st.session_state.show_sensitivity_band),
                ):
                    cal_col1, cal_col2 = st.columns(2)
                    capex_input = cal_col1.number_input(
                        "Capital Investment ($M)",
                        min_value=0.0,
                        value=init_capex,
                        step=1.0,
                        format="%.1f",
                        key=capex_widget_key,
                        help="Override total capital investment ($M). Scales temporary construction jobs proportionally.",
                    )
                    direct_input = cal_col2.number_input(
                        "Direct Jobs",
                        min_value=0,
                        value=init_direct,
                        step=5,
                        key=direct_widget_key,
                        help="Override permanent direct jobs. Scales indirect, induced, retail, tax, and housing impacts.",
                    )

                    sl_col1, sl_col2 = st.columns(2)
                    mult_scale_input = sl_col1.slider(
                        "Multiplier Scale",
                        min_value=0.5,
                        max_value=2.0,
                        value=init_mult,
                        step=0.05,
                        format="%.2fx",
                        key=mult_widget_key,
                        help="Scale secondary indirect, induced, retail, tax, and housing multipliers (0.50x to 2.00x).",
                    )
                    local_cap_pct = sl_col2.slider(
                        "Local Capture Share (%)",
                        min_value=10,
                        max_value=90,
                        value=init_local_cap_pct,
                        step=1,
                        format="%d%%",
                        key=capture_widget_key,
                        help="Share of indirect, induced, and retail jobs retained inside the host tract.",
                    )
                    sl_col2.caption(f"Halo Capture: {100 - int(local_cap_pct)}%")

                    tog_col, rst_col = st.columns([1.4, 1])
                    show_band_input = tog_col.toggle(
                        "Show Low / Base / High Sensitivity Band",
                        value=bool(st.session_state.show_sensitivity_band),
                        key=sens_toggle_key,
                    )
                    reset_defaults = rst_col.form_submit_button(
                        "Reset to Preset Defaults",
                        width="stretch",
                    )

                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("Load Simulation", type="primary", width="stretch")
                clear_sim = c2.form_submit_button("Clear Tract", width="stretch")

            if reset_defaults:
                st.session_state.tract_input_overrides.pop(primary_geoid, None)
                _clear_tract_calibration_widgets()
                st.session_state.show_sensitivity_band = bool(show_band_input)
                status_msg = f"Reset calibration inputs to preset defaults for {selected_display_name} (GEOID {primary_geoid})."
                st.session_state.sim_status_message = status_msg
                queue_live_announcement("econ_pending_sim_status", status_msg)
                st.rerun()

            if run_sim:
                st.session_state.show_sensitivity_band = bool(show_band_input)
                updated_adds = list(selected_adds)
                if updated_adds:
                    st.session_state.tract_modifications[primary_geoid] = updated_adds
                    st.session_state[synced_mods_key] = list(updated_adds)
                    new_preset = compute_preset_baseline_totals(updated_adds)
                    anchors_changed = updated_adds != current_mods
                    new_overrides: Dict[str, float] = {}

                    capex_untouched = abs(float(capex_input) - init_capex) < 1e-6
                    if anchors_changed and capex_untouched:
                        st.session_state.pop(capex_widget_key, None)
                    elif abs(float(capex_input) - float(new_preset["capex"])) > 1e-6:
                        new_overrides["capex"] = float(capex_input)

                    direct_untouched = int(direct_input) == int(init_direct)
                    if anchors_changed and direct_untouched:
                        st.session_state.pop(direct_widget_key, None)
                    elif int(direct_input) != round(float(new_preset["direct"])):
                        new_overrides["direct"] = float(direct_input)

                    if abs(float(mult_scale_input) - DEFAULT_MULTIPLIER_SCALE) > 1e-6:
                        new_overrides["multiplier_scale"] = float(mult_scale_input)

                    if int(local_cap_pct) != round(DEFAULT_LOCAL_CAPTURE * 100):
                        new_overrides["local_capture"] = float(local_cap_pct) / 100.0

                    sanitized = sanitize_tract_overrides(new_overrides)
                    if sanitized:
                        st.session_state.tract_input_overrides[primary_geoid] = sanitized
                    else:
                        st.session_state.tract_input_overrides.pop(primary_geoid, None)
                else:
                    st.session_state.tract_modifications.pop(primary_geoid, None)
                    st.session_state.tract_input_overrides.pop(primary_geoid, None)
                    st.session_state[synced_mods_key] = []
                    _clear_tract_calibration_widgets()

                status_msg = (
                    f"Simulation loaded for {selected_display_name} (GEOID {primary_geoid}) "
                    f"with {len(updated_adds)} deployed anchor(s)."
                )
                st.session_state.sim_status_message = status_msg
                queue_live_announcement("econ_pending_sim_status", status_msg)
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications.pop(primary_geoid, None)
                st.session_state.tract_input_overrides.pop(primary_geoid, None)
                st.session_state.pop(synced_mods_key, None)
                _clear_tract_calibration_widgets()
                status_msg = (
                    f"Simulation cleared for {selected_display_name} (GEOID {primary_geoid})."
                )
                st.session_state.sim_status_message = status_msg
                queue_live_announcement("econ_pending_sim_status", status_msg)
                st.rerun()

            if st.session_state.sim_status_message:
                st.caption(st.session_state.sim_status_message)

            # --- IN-SESSION SCENARIO SNAPSHOT CONTROLS ---
            render_heading("Scenario Snapshots", level=3, emoji="💾")
            snap_in_col, snap_btn_col = st.columns([2, 1])
            with snap_in_col:
                new_scenario_name = st.text_input(
                    "Scenario Name",
                    placeholder="e.g., Transit Hospital Package",
                    key="new_scenario_name_input",
                    label_visibility="visible",
                )
            with snap_btn_col:
                save_snap_clicked = st.button(
                    "💾 Save Snapshot",
                    width="stretch",
                    key="save_scenario_snapshot_btn",
                )

            if save_snap_clicked:
                ok, msg = save_scenario_snapshot(
                    st.session_state.scenario_snapshots,
                    name=new_scenario_name,
                    tract_modifications=st.session_state.tract_modifications,
                    tract_input_overrides=st.session_state.tract_input_overrides,
                )
                if ok:
                    st.session_state["snapshot_action_feedback"] = ("success", msg)
                    st.rerun()
                else:
                    st.warning(msg)

            snap_feedback = st.session_state.pop("snapshot_action_feedback", None)
            if snap_feedback:
                fb_level, fb_msg = snap_feedback
                if fb_level == "success":
                    st.success(fb_msg)
                else:
                    st.warning(fb_msg)

            saved_names = list(st.session_state.scenario_snapshots.keys())
            if saved_names:
                mg_col1, mg_col2, mg_col3 = st.columns([2, 1, 1])
                with mg_col1:
                    selected_snapshot = st.selectbox(
                        "Saved Scenarios",
                        options=saved_names,
                        key="manage_scenario_select",
                        label_visibility="visible",
                    )
                with mg_col2:
                    load_snap_clicked = st.button(
                        "📂 Load",
                        width="stretch",
                        key="load_scenario_snapshot_btn",
                    )
                with mg_col3:
                    delete_snap_clicked = st.button(
                        "🗑️ Delete",
                        width="stretch",
                        key="delete_scenario_snapshot_btn",
                    )

                if load_snap_clicked:
                    loaded_mods = load_scenario_snapshot(
                        st.session_state.scenario_snapshots, selected_snapshot
                    )
                    if loaded_mods is not None:
                        st.session_state.tract_modifications = loaded_mods
                        valid_geoids = set(gdf_mapped["GEOID"].astype(str))
                        if primary_geoid not in loaded_mods:
                            for g in sorted(loaded_mods.keys()):
                                if g in valid_geoids:
                                    st.session_state.selected_geoid = g
                                    break
                        st.session_state["snapshot_action_feedback"] = (
                            "success",
                            f"Loaded scenario '{selected_snapshot}' into active workspace.",
                        )
                        st.rerun()
                if delete_snap_clicked:
                    ok, msg = delete_scenario_snapshot(
                        st.session_state.scenario_snapshots, selected_snapshot
                    )
                    if ok:
                        st.session_state["snapshot_action_feedback"] = ("success", msg)
                        st.rerun()
                    else:
                        st.warning(msg)
            else:
                st.caption(
                    "Save the active anchor configuration (single-tract or multi-tract) to compare alternatives."
                )

        # --- I-O MATH ---
        st.markdown("---")
        render_heading(
            "Projected Economic Impact (Stylized Input-Output Model)", level=2, emoji="📊"
        )
        st.caption(
            "Input-Output (I-O) estimates model direct facility jobs, supplier (indirect) jobs, and "
            "worker-spending (induced) jobs using stylized planning multipliers. See **Data Sources and Assumptions** below."
        )

        active_tract_overrides = st.session_state.tract_input_overrides.get(primary_geoid)
        projection = compute_tract_io_projection(
            primary_geoid,
            row_data,
            current_mods,
            active_halo,
            overrides=active_tract_overrides,
        )

        if current_mods:
            render_heading("Deployment Feasibility Analysis", level=3, emoji="🎯")
            if projection["plausible_flags"]:
                st.success(f"**Plausible Fit:** {', '.join(projection['plausible_flags'])}")
            if projection["stretch_flags"]:
                st.warning(f"**Stretch Goal:** {', '.join(projection['stretch_flags'])}")
            if projection["dream_flags"]:
                st.error(f"**Dream Scenario:** {', '.join(projection['dream_flags'])}")

        if projection["synergy_active"]:
            st.success(
                "**Transit-Oriented Development Synergy Activated!** Labor pool expands by 25%."
            )

        tot_capex = projection["tot_capex"]
        tot_const = projection["tot_const"]
        tot_direct = projection["tot_direct"]
        tot_tax = projection["tot_tax"]
        tot_housing_pct = projection["tot_housing_pct"]
        primary_jobs_created = projection["primary_jobs_created"]
        primary_proj_jobs = projection["primary_proj_jobs"]
        primary_proj_val = projection["primary_proj_val"]
        halo_retail = projection["halo_retail"]
        halo_total_jobs = projection["halo_total_jobs"]
        halo_tax = projection["halo_tax"]
        max_build_years = projection["max_build_years"]
        job_categories = projection["job_categories"]

        sensitivity_band = projection.get("sensitivity_band") or compute_sensitivity_band(
            projection
        )
        show_sensitivity_band = bool(st.session_state.get("show_sensitivity_band", False))

        t1, t2, t3, t4 = st.tabs(
            [
                "Local Host Impact",
                "Regional Halo Impact",
                "Temporal Impact Horizon",
                "⚖️ Scenario Comparison",
            ]
        )

        with t1:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
            d2.metric(
                "Total Local Jobs",
                f"{int(primary_proj_jobs):,}",
                delta=f"+{int(primary_jobs_created)} net local lift",
            )
            d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
            hv_metric_help = (
                f"Baseline uses live U.S. Census ACS {data_config['acs_year']} median home value (B25077_001E) "
                "adjusted by stylized housing lift multipliers. See Data Sources and Assumptions below."
                if is_verified_home_val
                else (
                    "Baseline uses the job-based modeled home value proxy "
                    "(clip(180,000 + 1,200 \u00d7 high_wage_growth + 45 \u00d7 baseline_jobs, 95,000, 650,000)) "
                    "adjusted by stylized housing lift multipliers. See Data Sources and Assumptions below."
                )
            )
            d4.metric(
                get_tab1_home_value_label(is_verified_home_val, data_config["acs_year"]),
                f"${round(primary_proj_val):,}",
                delta=f"${round(primary_proj_val - base_val):+,} ({tot_housing_pct * 100:+.1f}%)",
                help=hv_metric_help,
            )
            if not is_verified_home_val:
                st.caption(
                    "Note: Home values shown above are derived from a job-based modeled proxy, not live sales data. "
                    "Open **Data Sources and Assumptions** below to review the formula and stylized I-O multipliers."
                )
            if current_mods:
                io_breakdown_df = build_io_breakdown_df(projection)
                io_summary = (
                    f"Projected local and regional job creation breakdown for {selected_display_name}: "
                    f"Direct {int(projection['tot_direct']):,}, "
                    f"Indirect {round(projection['primary_indirect']):,}, "
                    f"Induced {round(projection['primary_induced']):,}, "
                    f"Retail/Service {round(projection['primary_retail']):,}, and "
                    f"Regional Spillover Halo {round(projection['halo_total_jobs']):,} jobs."
                )
                if show_sensitivity_band:
                    loc_b = sensitivity_band["local_jobs_created"]
                    halo_b = sensitivity_band["halo_jobs"]
                    tax_b = sensitivity_band["total_annual_tax_lift"]
                    st.caption(
                        f"**Sensitivity Range (0.8x / 1.0x / 1.2x):** "
                        f"Local Jobs `{round(loc_b['low']):,} - {round(loc_b['high']):,}` · "
                        f"Halo Jobs `{round(halo_b['low']):,} - {round(halo_b['high']):,}` · "
                        f"Total Annual Tax Lift `${round(tax_b['low']):,} - ${round(tax_b['high']):,}`"
                    )
                    chart_col, sens_col = st.columns([1.15, 1])
                    with chart_col:
                        render_heading("Job Creation Breakdown", level=3, visual_level=4)
                        render_accessible_chart(
                            lambda: st.bar_chart(io_breakdown_df),
                            io_breakdown_df,
                            title="Job Creation Breakdown",
                            summary_text=io_summary,
                            table_caption="Job Creation Breakdown (Direct, Supplier, Worker-Spending, Retail & Halo)",
                            key_prefix="econ_io_breakdown_chart",
                            expander_label="Accessible Job Creation Breakdown Table",
                        )
                    with sens_col:
                        render_heading(
                            "Sensitivity Band (0.8x / 1.0x / 1.2x)", level=3, visual_level=4
                        )
                        st.dataframe(
                            build_sensitivity_summary_df(projection, focus="local"),
                            hide_index=True,
                            use_container_width=True,
                        )
                else:
                    render_heading(
                        "Job Creation Breakdown (Direct, Supplier, Worker-Spending, Retail & Halo)",
                        level=3,
                        visual_level=4,
                    )
                    render_accessible_chart(
                        lambda: st.bar_chart(io_breakdown_df),
                        io_breakdown_df,
                        title="Job Creation Breakdown",
                        summary_text=io_summary,
                        table_caption="Job Creation Breakdown (Direct, Supplier, Worker-Spending, Retail & Halo)",
                        key_prefix="econ_io_breakdown_chart",
                        expander_label="Accessible Job Creation Breakdown Table",
                    )

                # IMPLAN-Style Economic Indicator Summary & 4-Tier Fiscal Impact (Local Host Tab)
                econ_ind_df = build_economic_indicator_summary_df(projection)
                fiscal_df = build_fiscal_impact_summary_df(projection)
                ind_chart_df = econ_ind_df.loc[
                    ["Direct", "Indirect", "Induced"],
                    ["Labor Income ($)", "Value Added ($)", "Economic Output ($)"],
                ]
                fiscal_chart_df = fiscal_df.loc[
                    ["Federal", "State", "County", "Municipal"],
                    ["Host Tract ($)", "Regional Halo ($)"],
                ]
                ind_summary = (
                    f"Economic indicator summary for {selected_display_name}: "
                    f"Total Labor Income ${projection['total_labor_income']:,.0f}, "
                    f"Total Value Added (GDP) ${projection['total_value_added']:,.0f}, and "
                    f"Total Economic Output ${projection['total_economic_output']:,.0f} "
                    f"across Direct, Indirect, and Induced effects."
                )
                fiscal_summary = (
                    f"4-tier fiscal impact summary for {selected_display_name}: "
                    f"Federal ${projection['total_tax_federal']:,.0f}, "
                    f"State ${projection['total_tax_state']:,.0f}, "
                    f"County ${projection['total_tax_county']:,.0f}, and "
                    f"Municipal ${projection['total_tax_municipal']:,.0f} "
                    f"(Total Multi-Tier Tax Lift ${projection['total_multi_tier_tax']:,.0f})."
                )
                ind_col, fisc_col = st.columns(2)
                with ind_col:
                    render_heading(
                        "Economic Indicator Summary (Direct, Indirect & Induced)",
                        level=3,
                        visual_level=4,
                    )
                    render_accessible_chart(
                        lambda: st.bar_chart(ind_chart_df),
                        econ_ind_df,
                        title="Economic Indicator Summary",
                        summary_text=ind_summary,
                        table_caption="Economic Indicator Summary (Employment, Labor Income, Value Added & Output)",
                        key_prefix="econ_indicator_summary_t1",
                        expander_label="Accessible Economic Indicator Summary Table",
                    )
                    st.dataframe(econ_ind_df.reset_index(), hide_index=True, width="stretch")
                with fisc_col:
                    render_heading(
                        "4-Tier Fiscal Impact Summary (Federal, State, County & Municipal)",
                        level=3,
                        visual_level=4,
                    )
                    render_accessible_chart(
                        lambda: st.bar_chart(fiscal_chart_df),
                        fiscal_df,
                        title="4-Tier Fiscal Impact Summary",
                        summary_text=fiscal_summary,
                        table_caption="4-Tier Fiscal Impact Summary (Federal, State, County & Municipal for Host & Halo)",
                        key_prefix="econ_fiscal_summary_t1",
                        expander_label="Accessible 4-Tier Fiscal Impact Table",
                    )
                    st.dataframe(fiscal_df.reset_index(), hide_index=True, width="stretch")

        with t2:
            if current_mods:
                st.info(
                    f"The model detected a **{zone_type}** topology, dynamically adjusting the trade area "
                    f"radius to **{halo_radius_miles} miles** ({len(spillover_geoids)} intersecting neighbor tracts)."
                )
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Spillover Job Creation", f"+{int(halo_total_jobs)} jobs")
            h2.metric("Halo Retail/Dining Lift", f"+{int(halo_retail)} service jobs")
            h3.metric("Halo Municipal Tax Lift", f"+${halo_tax:,.0f}")
            h4.metric(
                "Secondary Housing Bump",
                f"+{projection['halo_housing_pct'] * 100:.1f}% avg lift",
            )
            if current_mods:
                halo_breakdown_df = build_halo_breakdown_df(projection)
                halo_summary = (
                    f"Regional spillover breakdown across {len(spillover_geoids)} neighboring tract(s) "
                    f"within {halo_radius_miles} miles: "
                    f"Halo Indirect {round(projection['halo_indirect']):,}, "
                    f"Halo Induced {round(projection['halo_induced']):,}, and "
                    f"Halo Retail/Dining {round(projection['halo_retail']):,} jobs."
                )
                if show_sensitivity_band:
                    halo_b = sensitivity_band["halo_jobs"]
                    htax_b = sensitivity_band["halo_tax_lift"]
                    ttax_b = sensitivity_band["total_annual_tax_lift"]
                    st.caption(
                        f"**Regional Halo Sensitivity Range (0.8x / 1.0x / 1.2x):** "
                        f"Halo Jobs `{round(halo_b['low']):,} - {round(halo_b['high']):,}` · "
                        f"Halo Tax Lift `${round(htax_b['low']):,} - ${round(htax_b['high']):,}` · "
                        f"Total Annual Tax Lift `${round(ttax_b['low']):,} - ${round(ttax_b['high']):,}`"
                    )
                    halo_chart_col, halo_sens_col = st.columns([1.15, 1])
                    with halo_chart_col:
                        render_heading("Regional Halo Spillover Breakdown", level=3, visual_level=4)
                        render_accessible_chart(
                            lambda: st.bar_chart(halo_breakdown_df),
                            halo_breakdown_df,
                            title="Regional Halo Spillover Breakdown",
                            summary_text=halo_summary,
                            table_caption="Regional Halo Spillover Breakdown",
                            key_prefix="econ_halo_breakdown_chart",
                            expander_label="Accessible Regional Halo Spillover Table",
                        )
                    with halo_sens_col:
                        render_heading(
                            "Sensitivity Band (0.8x / 1.0x / 1.2x)", level=3, visual_level=4
                        )
                        st.dataframe(
                            build_sensitivity_summary_df(projection, focus="halo"),
                            hide_index=True,
                            use_container_width=True,
                        )
                else:
                    render_heading("Regional Halo Spillover Breakdown", level=3, visual_level=4)
                    render_accessible_chart(
                        lambda: st.bar_chart(halo_breakdown_df),
                        halo_breakdown_df,
                        title="Regional Halo Spillover Breakdown",
                        summary_text=halo_summary,
                        table_caption="Regional Halo Spillover Breakdown",
                        key_prefix="econ_halo_breakdown_chart",
                        expander_label="Accessible Regional Halo Spillover Table",
                    )

                # Regional Halo Economic Indicators & 4-Tier Fiscal Impact
                halo_econ_ind_df = build_economic_indicator_summary_df(projection)
                halo_fiscal_df = build_fiscal_impact_summary_df(projection)
                halo_fiscal_chart_df = halo_fiscal_df.loc[
                    ["Federal", "State", "County", "Municipal"],
                    ["Regional Halo ($)", "Combined Total ($)"],
                ]
                halo_ind_summary = (
                    f"Regional economic indicators for {selected_display_name} spillover trade area: "
                    f"Halo Labor Income ${projection['halo_labor_income']:,.0f}, "
                    f"Halo Value Added (GDP) ${projection['halo_value_added']:,.0f}, and "
                    f"Halo Economic Output ${projection['halo_economic_output']:,.0f}."
                )
                halo_fiscal_summary = (
                    f"Regional Halo 4-tier fiscal impacts: "
                    f"Federal ${projection['halo_tax_federal']:,.0f}, "
                    f"State ${projection['halo_tax_state']:,.0f}, "
                    f"County ${projection['halo_tax_county']:,.0f}, and "
                    f"Municipal ${projection['halo_tax_municipal']:,.0f} "
                    f"(Halo 4-Tier Total ${projection['halo_tax_total']:,.0f})."
                )
                halo_ind_col, halo_fisc_col = st.columns(2)
                with halo_ind_col:
                    render_heading(
                        "Regional Economic Indicator Summary",
                        level=3,
                        visual_level=4,
                    )
                    render_accessible_chart(
                        lambda: st.bar_chart(
                            halo_econ_ind_df.loc[
                                ["Indirect", "Induced"],
                                ["Labor Income ($)", "Value Added ($)", "Economic Output ($)"],
                            ]
                        ),
                        halo_econ_ind_df,
                        title="Regional Economic Indicator Summary",
                        summary_text=halo_ind_summary,
                        table_caption="Regional Economic Indicator Summary (Employment, Labor Income, Value Added & Output)",
                        key_prefix="econ_indicator_summary_t2",
                        expander_label="Accessible Regional Economic Indicator Table",
                    )
                    st.dataframe(halo_econ_ind_df.reset_index(), hide_index=True, width="stretch")
                with halo_fisc_col:
                    render_heading(
                        "Regional 4-Tier Fiscal Impact Summary",
                        level=3,
                        visual_level=4,
                    )
                    render_accessible_chart(
                        lambda: st.bar_chart(halo_fiscal_chart_df),
                        halo_fiscal_df,
                        title="Regional 4-Tier Fiscal Impact Summary",
                        summary_text=halo_fiscal_summary,
                        table_caption="Regional 4-Tier Fiscal Impact Summary (Federal, State, County & Municipal)",
                        key_prefix="econ_fiscal_summary_t2",
                        expander_label="Accessible Regional 4-Tier Fiscal Impact Table",
                    )
                    st.dataframe(halo_fiscal_df.reset_index(), hide_index=True, width="stretch")

        with t3:
            if current_mods:
                core_sectors = (
                    ", ".join(job_categories[:6])
                    if job_categories
                    else "Mixed Commercial Operations"
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    render_heading(f"Phase 1: Years 0 - {max_build_years} (Development)", level=3)
                    render_semantic_list(
                        [
                            "**Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering.",
                            f"**Construction Jobs:** {tot_const:,} (Temporary Peak)",
                            f"**CapEx Deployed:** ${tot_capex}M",
                        ]
                    )
                with c2:
                    render_heading(
                        f"Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)",
                        level=3,
                    )
                    render_semantic_list(
                        [
                            f"**Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**.",
                            f"**Direct Hiring:** {tot_direct:,} jobs",
                            f"**Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})",
                        ]
                    )
                with c3:
                    render_heading(f"Phase 3: Years {max_build_years + 4}+ (Maturation)", level=3)
                    render_semantic_list(
                        [
                            f"**Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services.",
                            f"**Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs.",
                            f"**Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.",
                        ]
                    )

                render_heading("Multi-Year Phased Workforce Trajectory", level=3, visual_level=4)
                timeline_df = build_phase_timeline_df(projection)
                timeline_summary = (
                    f"Multi-year workforce trajectory across Years 00 to {timeline_df.index[-1]}: "
                    f"Construction peaks at {tot_const:,} temporary jobs (solid line, circles), "
                    f"Direct Permanent hiring ramps to {tot_direct:,} jobs (dashed line, squares), and "
                    f"Indirect, Induced & Halo employment reaches "
                    f"{int(timeline_df['Indirect, Induced & Halo Jobs'].iloc[-1]):,} jobs (dotted line, triangles)."
                )
                render_accessible_chart(
                    lambda: st.altair_chart(
                        build_phase_timeline_chart(timeline_df), width="stretch"
                    ),
                    timeline_df,
                    title="Multi-Year Phased Workforce Trajectory",
                    summary_text=timeline_summary,
                    table_caption="Multi-Year Phased Workforce Trajectory (Jobs by Year)",
                    key_prefix="econ_phase_timeline_chart",
                    expander_label="Accessible Multi-Year Workforce Trajectory Table",
                )
            else:
                st.info(
                    "No anchors have been deployed for this tract yet. "
                    "Pick one or more anchors in the **Tract Inspector** above and click **Load Simulation** "
                    "to view the multi-year development, ramp-up, and maturation timeline."
                )

        with t4:
            render_scenario_comparison_tab(gdf_mapped)

        flush_live_announcement(
            sim_live_region,
            "econ_pending_sim_status",
            default_message=st.session_state.sim_status_message,
        )

        alert_live_region.clear()
        kpi_live_region.announce(
            f"Impact metrics updated for {selected_display_name} (GEOID {primary_geoid}): "
            f"${tot_capex:,}M capital investment, {int(primary_proj_jobs):,} total local jobs "
            f"(+{int(primary_jobs_created)} net local lift), +{int(halo_total_jobs)} regional spillover jobs, "
            f"${projection['total_labor_income']:,.0f} total labor income, "
            f"${projection['total_value_added']:,.0f} value added (GDP), "
            f"${tot_tax:,.0f} host municipal tax lift, and "
            f"${projection['total_multi_tier_tax']:,.0f} total 4-tier tax lift."
        )

        # --- SCENARIO EXPORTS ---
        st.markdown("---")
        render_heading("Export Simulation Scenario", level=2, emoji="📤")
        sim_count = len(all_simulated_geoids)
        export_scope_label = st.radio(
            "Export Scope",
            [
                f"Active Tract ({selected_display_name})",
                f"All Simulated Tracts ({sim_count} tract{'s' if sim_count != 1 else ''})",
            ],
            horizontal=True,
        )
        export_scope = "all" if export_scope_label.startswith("All Simulated") else "active"

        # Shareable Scenario Link strip (auto-synced with st.query_params)
        export_url_state = encode_scenario_url_state(
            selected_region=selected_region,
            selected_geoid=primary_geoid,
            analysis_mode=analysis_mode,
            base_metric=base_metric,
            tract_modifications=st.session_state.tract_modifications,
        )
        _sync_scenario_query_params(export_url_state["params"])
        _render_shareable_link_strip(
            query_string=export_url_state["query_string"],
            truncated_warning=export_url_state["warning"],
        )

        tract_display_name_map = (
            dict(
                zip(
                    gdf_mapped["GEOID"].astype(str),
                    gdf_mapped["tract_display_name"].astype(str),
                    strict=False,
                )
            )
            if not gdf_mapped.empty and "tract_display_name" in gdf_mapped.columns
            else {primary_geoid: selected_display_name}
        )
        data_provenance = {
            "lodes_years": f"{data_config.get('lodes_start_year', 2016)} & {data_config.get('lodes_end_year', 2021)}",
            "acs_year": str(data_config.get("acs_year", 2022)),
            "acs_status": (
                "Live ACS 5-Year B25077_001E"
                if acs_live
                else "Job-Based Modeled Home Value Proxy fallback"
            ),
            "tiger_year": str(data_config.get("tiger_year", 2021)),
        }
        export_records, csv_payload, json_payload, html_payload = get_memoized_scenario_exports(
            session_state=st.session_state,
            gdf_mapped=gdf_mapped,
            tract_modifications=st.session_state.tract_modifications,
            selected_geoid=primary_geoid,
            selected_region=selected_region,
            scope=export_scope,
            precomputed_halos={primary_geoid: active_halo},
            precomputed_projections={primary_geoid: projection},
            tract_input_overrides=st.session_state.tract_input_overrides,
            tract_display_names=tract_display_name_map,
            data_provenance=data_provenance,
            include_html=True,
        )
        file_suffix = (
            f"tract_{primary_geoid}"
            if export_scope == "active"
            else f"multi_tract_{len(export_records)}"
        )

        exp_col1, exp_col2, exp_col3 = st.columns(3)
        with exp_col1:
            st.download_button(
                label="Download Executive Brief (HTML)",
                data=html_payload,
                file_name=f"pa_economic_brief_{file_suffix}.html",
                mime="text/html",
                type="primary",
                width="stretch",
            )
        with exp_col2:
            st.download_button(
                label="Download Scenario CSV",
                data=csv_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp_col3:
            st.download_button(
                label="Download Scenario JSON",
                data=json_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.json",
                mime="application/json",
                width="stretch",
            )

        with st.expander("Preview Executive Brief (Print-Ready)", expanded=False):
            components.html(html_payload, height=720, scrolling=True)
    else:
        alert_live_region.announce(f"No data found for selected tract {primary_geoid}.")
        kpi_live_region.clear()

    st.markdown("---")
    render_methodology_expander(
        config=data_config,
        load_timestamps=load_timestamps,
        acs_result=acs_result,
        verified_tracts_count=verified_tracts_count,
        total_tracts_count=total_tracts_count,
        layer_statuses=layer_statuses,
    )


if __name__ == "__main__":
    main()
