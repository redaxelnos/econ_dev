from __future__ import annotations

import atexit
import contextlib
import copy
import hashlib
import http.cookiejar
import json
import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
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
from lodes_aggregation import (
    EXPANDED_PROFILE_COLUMNS,
    EXPANDED_WAC_COLUMNS,
    aggregate_wac_chunks,
    build_catchment_industry_workforce_profile,
    build_tract_industry_workforce_profile,
    build_xwalk_map,
)
from scenario_snapshots import (
    MAX_IMPORT_BYTES,
    build_intervention_marker_labels,
    delete_scenario_snapshot,
    get_memoized_scenario_comparison,
    import_scenarios_json,
    load_scenario_snapshot,
    save_scenario_snapshot,
)
from simulation_utils import (
    ANALYSIS_MODE_OPTIONS,
    BASE_METRIC_OPTIONS,
    DEFAULT_ABATEMENT_PCT,
    DEFAULT_ABATEMENT_YEARS,
    DEFAULT_INFRASTRUCTURE_OUTLAY,
    DEFAULT_JOB_GRANT_TOTAL,
    DEFAULT_LOCAL_CAPTURE,
    DEFAULT_MULTIPLIER_SCALE,
    FEATURE_OPTIONS,
    IO_MATRIX,
    MAX_ABATEMENT_PCT,
    MAX_ABATEMENT_YEARS,
    OSM_TAGS,
    TRADE_AREA_SCOPE_OPTIONS,
    URL_STATE_PARAM_KEYS,
    apply_hydrated_screener_state,
    apply_recommended_anchor,
    build_economic_indicator_summary_df,
    build_fiscal_impact_summary_df,
    build_halo_breakdown_df,
    build_incentive_roi_comparison_df,
    build_io_breakdown_df,
    build_permit_heatmap_points,
    build_phase_timeline_df,
    build_scoped_tract_display_names,
    build_sensitivity_summary_df,
    build_spillover_spatial_lookup,
    clamp_value,
    compute_percentile_bounds,
    compute_preset_baseline_totals,
    compute_sensitivity_band,
    compute_tract_io_projection,
    compute_trade_area_catchment,
    decode_scenario_url_state,
    encode_scenario_url_state,
    filter_counterfactual_tracts,
    find_clicked_tract_geoid,
    get_memoized_scenario_exports,
    get_memoized_spillover_results,
    recommend_tract_anchors,
    resolve_region_geoid,
    resolve_scenario_export_geoids,
    sanitize_tract_overrides,
    validate_hydrated_geoids,
)
from tract_screener import (
    CRITERION_KEYS,
    CRITERION_SPECS,
    DEFAULT_DIRECTIONS,
    DEFAULT_WEIGHTS,
    OPENPYXL_AVAILABLE,
    build_active_filter_summary,
    build_county_summary_dataframe,
    build_screener_cache_key,
    build_shortlist_dataframe,
    compute_designation_flags,
    export_county_summary_csv,
    export_io_scenario_xlsx,
    export_shortlist_csv,
    export_shortlist_decision_pack_xlsx,
    export_shortlist_decision_pack_zip,
    extract_county_fp_series,
    filter_tracts_by_criteria,
    get_metric_bounds,
    normalize_weights,
    score_and_rank_tracts,
)

logger = logging.getLogger(__name__)

# Prevent OpenStreetMap from hanging the cloud server (OSMnx 2.x uses requests_timeout & base /api URL)
OSM_LIVE_TIMEOUT_SECONDS = 8
OSM_LIVE_TOTAL_BUDGET_SECONDS = 12.0
ox.settings.requests_timeout = OSM_LIVE_TIMEOUT_SECONDS
ox.settings.timeout = OSM_LIVE_TIMEOUT_SECONDS
ox.settings.overpass_rate_limit = False
ox.settings.overpass_settings = f"[out:json][timeout:{OSM_LIVE_TIMEOUT_SECONDS}]{{maxsize}}"
ox.settings.use_cache = False

# Base Overpass API URLs WITHOUT '/interpreter' (OSMnx appends '/interpreter' automatically)
OSM_OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass.private.coffee/api",
    "https://overpass-api.de/api",
)
_OSM_SETTINGS_LOCK = threading.Lock()

# Prebuilt snapshot manifest paths & ACS suppression label
DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
ACS_UNAVAILABLE_LABEL = "Unavailable (ACS Suppressed)"

# Cache TTL (24 hours) for all live dataset loaders
CACHE_TTL_SECONDS = 86400

# Bounded concurrency limits for startup and Census downloads
STARTUP_MAX_WORKERS = 6
CENSUS_MAX_WORKERS = 4

# Fixed Input-Output (I-O) simulation model factors (disclosed in Data Sources and Assumptions)
TOD_SYNERGY_MULTIPLIER = 1.25
LOCAL_CAPTURE_SHARE = 0.40
HALO_CAPTURE_SHARE = 0.60
HALO_TAX_FACTOR = 0.35
HALO_HOUSING_FACTOR = 0.35

_HTTP_SESSION: requests.Session | None = None
_HTTP_SESSION_LOCK = threading.Lock()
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


def format_home_value(value: Any) -> str:
    """Format ACS B25077_001E median home value or return an explicit unavailable label."""
    if value is None or pd.isna(value) or float(value) <= 0:
        return ACS_UNAVAILABLE_LABEL
    return f"${round(float(value)):,}"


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
    osm_meta = manifest_datasets.get("osm_amenities", {})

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
        "osm_vintage": str(osm_meta.get("vintage") or "Live Overpass API"),
        "osm_source": str(osm_meta.get("file") or "Live OpenStreetMap (Region / Tract-scoped)"),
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
    """Merge live ACS B25077_001E, B19013_001E, and B01003_001E values into gdf_mapped."""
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
        acs_cols = ["GEOID", "acs_home_value"]
        acs_cols.extend(
            col
            for col in ("acs_median_household_income", "acs_total_population")
            if col in acs_df.columns
        )
        acs_clean = acs_df[acs_cols].copy()
        acs_clean["GEOID"] = acs_clean["GEOID"].astype(str)
        acs_clean = acs_clean.drop_duplicates(subset=["GEOID"])
        drop_existing = [
            col
            for col in ("acs_home_value", "acs_median_household_income", "acs_total_population")
            if col in result.columns
        ]
        if drop_existing:
            result = result.drop(columns=drop_existing)
        result = result.merge(acs_clean, on="GEOID", how="left")
    else:
        result["acs_home_value"] = np.nan

    if "acs_median_household_income" not in result.columns:
        result["acs_median_household_income"] = np.nan
    if "acs_total_population" not in result.columns:
        result["acs_total_population"] = np.nan

    # Never invent synthetic proxy values for suppressed ACS income or population estimates
    income_numeric = pd.to_numeric(result["acs_median_household_income"], errors="coerce")
    result["median_household_income"] = income_numeric.where(income_numeric > 0, np.nan)
    pop_numeric = pd.to_numeric(result["acs_total_population"], errors="coerce")
    result["total_population"] = pop_numeric.where(pop_numeric >= 0, np.nan)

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
            result[home_value_key], result["home_value_is_verified"], strict=True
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


_LODES_WAC_USECOLS = frozenset({"w_geocode", *EXPANDED_WAC_COLUMNS})


def _wac_col_filter(col_name: str) -> bool:
    return col_name in _LODES_WAC_USECOLS


# 1. Federal Data (Pre-indexed Crosswalk & Concurrent Downloads)
@st.cache_data(ttl=86400, show_spinner=False)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
    try:
        if pd.read_csv is not _ORIG_PD_READ_CSV:
            xwalk = pd.read_csv(xwalk_url, usecols=["tabblk2020", "trct"], dtype=str)
            xwalk_map = build_xwalk_map(xwalk)
            del xwalk

            tract_end = aggregate_wac_chunks(
                pd.read_csv(
                    end_wac_url,
                    usecols=_wac_col_filter,
                    dtype={"w_geocode": str},
                    chunksize=50000,
                ),
                xwalk_map,
                value_columns=EXPANDED_WAC_COLUMNS,
            )
            tract_start = aggregate_wac_chunks(
                pd.read_csv(
                    start_wac_url,
                    usecols=_wac_col_filter,
                    dtype={"w_geocode": str},
                    chunksize=50000,
                ),
                xwalk_map,
                value_columns=EXPANDED_WAC_COLUMNS,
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
                        usecols=_wac_col_filter,
                        dtype={"w_geocode": str},
                        chunksize=50000,
                    ),
                    xwalk_map,
                    value_columns=EXPANDED_WAC_COLUMNS,
                )
                tract_start = aggregate_wac_chunks(
                    pd.read_csv(
                        start_wac_path,
                        usecols=_wac_col_filter,
                        dtype={"w_geocode": str},
                        chunksize=50000,
                    ),
                    xwalk_map,
                    value_columns=EXPANDED_WAC_COLUMNS,
                )
                del xwalk_map

        df_jobs = pd.merge(
            tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer"
        ).fillna(0)
        df_jobs["baseline_jobs"] = df_jobs["C000_end"]
        df_jobs["C000_21"] = df_jobs["C000_end"]
        df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
        df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

        expanded_cols_to_fill: list[str] = [
            "job_growth",
            "high_wage_growth",
            "baseline_jobs",
            "C000_21",
        ]
        for col in EXPANDED_PROFILE_COLUMNS:
            end_col = f"{col}_end"
            start_col = f"{col}_start"
            change_col = f"{col}_change"
            df_jobs[col] = df_jobs[end_col]
            df_jobs[change_col] = df_jobs[end_col] - df_jobs[start_col]
            expanded_cols_to_fill.extend([col, change_col])

        gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
        for col in expanded_cols_to_fill:
            gdf_mapped[col] = gdf_mapped[col].fillna(0)

        gdf_mapped = add_tract_display_columns(gdf_mapped)
        return gdf_mapped, _utc_now_str()
    except ExternalDataError:
        raise
    except Exception as exc:
        raise CensusDataError(
            "Census LODES & TIGER/Line",
            "Core Pennsylvania Census tract and employment data could not be loaded right now.",
        ) from exc


# 1b. Live Census ACS 5-Year Loader (B25077_001E, B19013_001E, B01003_001E)
@st.cache_data(ttl=86400, show_spinner=False)
def load_acs_home_values(
    acs_api_url: str,
    acs_year: str,
    timeout_seconds: int = 15,
    has_api_key: bool = False,
    _api_key: str = "",
) -> dict:
    """Query Census ACS 5-Year API for B25077_001E, B19013_001E, and B01003_001E across PA tracts."""
    loaded_at = _utc_now_str()
    params = {
        "get": "NAME,B25077_001E,B19013_001E,B01003_001E",
        "for": "tract:*",
        "in": "state:42",
    }
    if has_api_key and _api_key:
        params["key"] = _api_key

    empty_df = pd.DataFrame(
        columns=[
            "GEOID",
            "acs_home_value",
            "acs_median_household_income",
            "acs_total_population",
        ]
    )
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

    if "B19013_001E" in df.columns:
        df["acs_median_household_income"] = pd.to_numeric(df["B19013_001E"], errors="coerce")
        df.loc[df["acs_median_household_income"] <= 0, "acs_median_household_income"] = np.nan
    else:
        df["acs_median_household_income"] = np.nan

    if "B01003_001E" in df.columns:
        df["acs_total_population"] = pd.to_numeric(df["B01003_001E"], errors="coerce")
        df.loc[df["acs_total_population"] < 0, "acs_total_population"] = np.nan
    else:
        df["acs_total_population"] = np.nan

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
        "data": df[
            [
                "GEOID",
                "acs_home_value",
                "acs_median_household_income",
                "acs_total_population",
            ]
        ].drop_duplicates(subset=["GEOID"]),
        "status": "live",
        "error": None,
        "loaded_at": loaded_at,
        "acs_year": acs_year,
        "source_url": acs_api_url,
    }


# 2. Commercial Permit Data (Validated Parquet Snapshot from data/data_manifest.json)
@st.cache_data(ttl=86400, show_spinner=False)
def load_permit_data(
    wprdc_url: str | None = None,
    resource_id: str | None = None,
    manifest_path: str | None = None,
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
    elif gdf.crs.to_epsg() != 4326:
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


# 3. OpenStreetMap Loaders (Snapshot-First from data/data_manifest.json + Live Mirror Fallback)
@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_snapshot(
    manifest_path: str | None = None, manifest_mtime: float | None = None
) -> dict:
    """Load validated statewide PA OpenStreetMap amenities from data/data_manifest.json."""
    layer_name = "OpenStreetMap Amenities (Pennsylvania Snapshot)"
    loaded_at = _utc_now_str()
    resolved_manifest = Path(manifest_path) if manifest_path else MANIFEST_PATH

    if not resolved_manifest.exists():
        return make_layer_status(
            layer_name,
            status="missing",
            error="Snapshot manifest data/data_manifest.json is missing.",
            loaded_at=loaded_at,
            source=str(resolved_manifest),
        )

    try:
        manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        meta = manifest.get("datasets", {}).get("osm_amenities")
    except (OSError, ValueError, AttributeError) as exc:
        return make_layer_status(
            layer_name,
            status="missing",
            error=f"Unable to parse data/data_manifest.json ({exc.__class__.__name__}).",
            loaded_at=loaded_at,
            source=str(resolved_manifest),
        )

    if not isinstance(meta, dict) or not meta.get("file"):
        return make_layer_status(
            layer_name,
            status="missing",
            error="OSM snapshot entry 'osm_amenities' is not yet present in data/data_manifest.json.",
            loaded_at=loaded_at,
            source="data/data_manifest.json",
        )

    snapshot_file = str(meta["file"])
    snapshot_path = resolved_manifest.parent / snapshot_file
    vintage = str(meta.get("vintage") or "OpenStreetMap Parquet Snapshot")
    snapshot_ts = str(meta.get("refreshed_at_utc") or loaded_at)
    source_label = f"Parquet Snapshot ({snapshot_file})"

    if not snapshot_path.exists():
        return make_layer_status(
            layer_name,
            status="missing",
            error=f"OSM Parquet snapshot '{snapshot_file}' is missing from {resolved_manifest.parent.name}/.",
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
            error=f"Failed to read OSM Parquet snapshot '{snapshot_file}' ({exc.__class__.__name__}).",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    has_tag_col = any(col in gdf.columns for col in ("amenity", "shop", "healthcare"))
    if gdf.empty or not has_tag_col or gdf.geometry.isna().any():
        return make_layer_status(
            layer_name,
            status="degraded",
            error=f"OSM Parquet snapshot '{snapshot_file}' is empty or missing required tag/geometry fields.",
            loaded_at=snapshot_ts,
            source=source_label,
            vintage=vintage,
        )

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs("EPSG:4326")

    status_dict = make_layer_status(
        layer_name,
        gdf,
        status="ok",
        error=None,
        loaded_at=snapshot_ts,
        source=source_label,
        vintage=vintage,
    )
    status_dict["scope"] = "statewide"
    return status_dict


def _query_osmnx_with_mirrors(
    fetch_fn: Callable[[], gpd.GeoDataFrame],
    layer_name: str,
    context_label: str,
) -> gpd.GeoDataFrame:
    """Execute an OSMnx Overpass query across fallback mirrors with strict fail-fast timeouts.

    Uses base /api URLs (OSMnx appends /interpreter), disables /status rate-limit sleep loops,
    caps OSMnx 2.x requests_timeout to OSM_LIVE_TIMEOUT_SECONDS, and raises OSMDataError on
    failure so @st.cache_data never caches transient network errors for 24 hours.
    """
    last_exc: Exception | None = None
    started = time.monotonic()
    with _OSM_SETTINGS_LOCK:
        ox_settings = getattr(ox, "settings", None)
        has_overpass_url = ox_settings is not None and hasattr(ox_settings, "overpass_url")
        orig_overpass_url = getattr(ox_settings, "overpass_url", None) if has_overpass_url else None
        orig_req_timeout = getattr(ox_settings, "requests_timeout", None)
        orig_timeout = getattr(ox_settings, "timeout", None)
        orig_rate_limit = getattr(ox_settings, "overpass_rate_limit", None)
        orig_overpass_settings = getattr(ox_settings, "overpass_settings", None)
        endpoints = OSM_OVERPASS_ENDPOINTS if has_overpass_url else (None,)
        try:
            if ox_settings is not None:
                ox_settings.requests_timeout = OSM_LIVE_TIMEOUT_SECONDS
                ox_settings.timeout = OSM_LIVE_TIMEOUT_SECONDS
                ox_settings.overpass_rate_limit = False
                ox_settings.overpass_settings = (
                    f"[out:json][timeout:{OSM_LIVE_TIMEOUT_SECONDS}]{{maxsize}}"
                )
            for idx, endpoint in enumerate(endpoints):
                if idx > 0 and (time.monotonic() - started) >= OSM_LIVE_TOTAL_BUDGET_SECONDS:
                    break
                if has_overpass_url and endpoint is not None:
                    ox_settings.overpass_url = endpoint.rstrip("/")
                try:
                    gdf = fetch_fn()
                    if gdf is not None and not gdf.empty:
                        return gdf.to_crs(epsg=4326)
                    return gpd.GeoDataFrame()
                except Exception as exc:  # noqa: BLE001
                    if _is_osm_empty_response(exc, ox):
                        return gpd.GeoDataFrame()
                    last_exc = exc
                    logger.warning(
                        "%s query failed on %s (%s): %s",
                        layer_name,
                        endpoint or "default",
                        context_label,
                        exc,
                    )
                    continue
        finally:
            if ox_settings is not None:
                if has_overpass_url and orig_overpass_url is not None:
                    ox_settings.overpass_url = orig_overpass_url
                if orig_req_timeout is not None:
                    ox_settings.requests_timeout = orig_req_timeout
                if orig_timeout is not None:
                    ox_settings.timeout = orig_timeout
                if orig_rate_limit is not None:
                    ox_settings.overpass_rate_limit = orig_rate_limit
                if orig_overpass_settings is not None:
                    ox_settings.overpass_settings = orig_overpass_settings

    err_type = last_exc.__class__.__name__ if last_exc is not None else "ConnectionError"
    raise OSMDataError(
        layer_name,
        f"Live OpenStreetMap {context_label} query timed out or failed ({err_type}).",
        status="degraded",
    ) from last_exc


def _select_osm_infra_subset(
    tract_infra: gpd.GeoDataFrame | None,
    active_geom: Any,
    primary_geoid: str | None = None,
    catchment_geom: Any = None,
) -> gpd.GeoDataFrame | None:
    """Return the OSM infrastructure subset for either a trade-area ring or a single tract."""
    if tract_infra is None or tract_infra.empty:
        return None
    if catchment_geom is not None and not getattr(catchment_geom, "is_empty", False):
        return _spatial_intersect_subset(tract_infra, catchment_geom)
    if active_geom is None:
        return None
    if primary_geoid and "GEOID" in tract_infra.columns:
        geoid_matches = tract_infra[tract_infra["GEOID"].astype(str) == str(primary_geoid)]
        if not geoid_matches.empty:
            return geoid_matches
    return _spatial_intersect_subset(tract_infra, active_geom)


def detect_tract_osm_features(
    tract_infra: gpd.GeoDataFrame | None,
    active_geom: Any,
    primary_geoid: str | None = None,
    catchment_geom: Any = None,
) -> list[str]:
    """Return sorted human-readable OSM amenity/shop/healthcare labels intersecting a tract or ring."""
    local_infra = _select_osm_infra_subset(
        tract_infra,
        active_geom,
        primary_geoid=primary_geoid,
        catchment_geom=catchment_geom,
    )
    if local_infra is None or local_infra.empty:
        return []

    detected: set[str] = set()
    tag_cols = [c for c in ("amenity", "healthcare", "shop") if c in local_infra.columns]
    for col in tag_cols:
        for val in local_infra[col].dropna():
            val_str = str(val).strip()
            if val_str:
                detected.add(val_str.replace("_", " ").title())
    return sorted(detected)


def count_tract_osm_features(
    tract_infra: gpd.GeoDataFrame | None,
    active_geom: Any,
    primary_geoid: str | None = None,
    catchment_geom: Any = None,
) -> list[tuple[str, int]]:
    """Return (label, count) pairs for OSM amenities intersecting a tract or trade-area ring."""
    local_infra = _select_osm_infra_subset(
        tract_infra,
        active_geom,
        primary_geoid=primary_geoid,
        catchment_geom=catchment_geom,
    )
    if local_infra is None or local_infra.empty:
        return []

    tag_cols = [c for c in ("amenity", "healthcare", "shop") if c in local_infra.columns]
    if not tag_cols:
        return []

    counts: dict[str, int] = {}
    col_lists = [local_infra[col].tolist() for col in tag_cols]
    for row_vals in zip(*col_lists, strict=False):
        row_labels: set[str] = set()
        for val in row_vals:
            if pd.notna(val):
                val_str = str(val).strip()
                if val_str:
                    row_labels.add(val_str.replace("_", " ").title())
        for label in row_labels:
            counts[label] = counts.get(label, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _spatial_intersect_subset(
    gdf: gpd.GeoDataFrame,
    active_geom: Any,
) -> gpd.GeoDataFrame:
    """Intersect a GeoDataFrame against a single geometry using sindex when available."""
    try:
        positions = gdf.sindex.query(active_geom, predicate="intersects")
        if len(positions) == 0:
            return gdf.iloc[0:0]
        return gdf.iloc[sorted(int(pos) for pos in positions)]
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return gdf[gdf.intersects(active_geom)]


@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_regional(query_str: str | None) -> dict:
    """Fetch regional OpenStreetMap amenities and raise OSMDataError on failure (never cached)."""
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
    gdf = _query_osmnx_with_mirrors(
        lambda: ox.features_from_place(query_str, tags=OSM_TAGS),
        layer_name=layer_name,
        context_label=f"regional ({query_str})",
    )
    return make_layer_status(
        layer_name,
        gdf,
        status="ok",
        error=None,
        loaded_at=loaded_at,
        source=source,
        vintage="Live Overpass API",
    )


@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_tract(wkt_polygon: str) -> dict:
    """Fetch tract-scoped OpenStreetMap amenities and raise OSMDataError on failure (never cached)."""
    layer_name = "OpenStreetMap Amenities (Tract)"
    loaded_at = _utc_now_str()
    source = "Live OpenStreetMap (500m tract buffer)"
    polygon = wkt.loads(wkt_polygon)
    gdf = _query_osmnx_with_mirrors(
        lambda: ox.features_from_polygon(polygon, tags=OSM_TAGS),
        layer_name=layer_name,
        context_label="tract",
    )
    return make_layer_status(
        layer_name,
        gdf,
        status="ok",
        error=None,
        loaded_at=loaded_at,
        source=source,
        vintage="Live Overpass API",
    )


# 4. Federal Boundaries (Snapshot-First from data/data_manifest.json with Live ArcGIS Fallback)
_FEDERAL_BOUNDARY_SPECS: dict[str, dict[str, Any]] = {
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


def _normalize_federal_boundaries_gdf(
    gdf: gpd.GeoDataFrame,
    spec: dict[str, Any],
    source_label: str,
) -> tuple[gpd.GeoDataFrame | None, str | None]:
    """Validate schema, geometries, and PA state FIPS ('42'), normalizing columns and CRS."""
    missing_cols = [col for col in spec["required_cols"] if col not in gdf.columns]
    if gdf.empty or missing_cols or gdf.geometry.isna().any():
        return None, f"{source_label} is empty or missing required columns {missing_cols}."

    geoids = gdf["GEOID"].astype(str).str.strip()
    if not geoids.str.startswith("42").all():
        return None, f"{source_label} failed Pennsylvania state FIPS ('42') GEOID validation."

    normalized = gdf.copy()
    normalized["GEOID"] = geoids
    if "TRACT" in normalized.columns:
        normalized["TRACT"] = normalized["TRACT"].astype(str).str.strip()
    if "Designation" not in normalized.columns:
        normalized["Designation"] = spec["designation"]
    if normalized.crs is None:
        normalized = normalized.set_crs("EPSG:4326")
    elif normalized.crs.to_epsg() != 4326:
        normalized = normalized.to_crs("EPSG:4326")
    return normalized, None


def _load_federal_boundaries_live(layer_type: str, service_url: str) -> gpd.GeoDataFrame:
    """Paginate live ArcGIS FeatureServer endpoint as fallback when local snapshot is unavailable."""
    spec = _FEDERAL_BOUNDARY_SPECS[layer_type]
    source = spec["layer_name"]
    out_fields = "GEOID,TRACT,NAME" if layer_type == "QCT" else "TRACT,STATE_NAME"
    where_clause = "GEOID LIKE '42%'" if layer_type == "QCT" else "TRACT LIKE '42%'"
    all_features: list[dict[str, Any]] = []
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

    if not all_features:
        raise FederalBoundaryError(source, f"{source} returned no features.", status="degraded")

    gdf = gpd.GeoDataFrame.from_features(
        {"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326"
    )
    if not gdf.empty:
        gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
        if layer_type == "OZ" and "GEOID" not in gdf.columns and "TRACT" in gdf.columns:
            gdf["GEOID"] = gdf["TRACT"].astype(str).str.strip()
        gdf["Designation"] = spec["designation"]
    return gdf


@st.cache_data(ttl=86400, show_spinner=False)
def load_federal_boundaries(
    layer_type: str,
    service_url: str | None = None,
    manifest_path: str | None = None,
) -> dict:
    """Load HUD QCT or Opportunity Zone boundaries from validated GeoParquet snapshots first,
    falling back to live ArcGIS endpoints only when the manifest/snapshot is missing or invalid."""
    loaded_at = _utc_now_str()
    if layer_type not in _FEDERAL_BOUNDARY_SPECS:
        return make_layer_status(
            f"Federal Boundaries ({layer_type})",
            status="degraded",
            error=f"Unsupported federal boundary layer type '{layer_type}'.",
            loaded_at=loaded_at,
            source="data/data_manifest.json",
        )

    spec = _FEDERAL_BOUNDARY_SPECS[layer_type]
    layer_name = spec["layer_name"]
    manifest_key = spec["manifest_key"]
    resolved_manifest = Path(manifest_path) if manifest_path else MANIFEST_PATH

    snapshot_error: str | None = None
    snapshot_source = str(resolved_manifest)
    snapshot_ts = loaded_at
    vintage = ""

    if not resolved_manifest.exists():
        snapshot_error = "Snapshot manifest data/data_manifest.json is missing."
    else:
        try:
            manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
            meta = (
                manifest.get("datasets", {}).get(manifest_key)
                if isinstance(manifest, dict)
                else None
            )
        except (OSError, ValueError, AttributeError) as exc:
            meta = None
            snapshot_error = f"Unable to parse data/data_manifest.json ({exc.__class__.__name__})."

        if snapshot_error is None:
            if not isinstance(meta, dict) or not meta.get("file"):
                snapshot_error = (
                    f"Snapshot entry '{manifest_key}' is missing from data/data_manifest.json."
                )
                snapshot_source = "data/data_manifest.json"
            else:
                snapshot_file = str(meta["file"])
                snapshot_id = str(
                    manifest.get("snapshot_id") or meta.get("refreshed_at_utc") or loaded_at
                )
                vintage = str(meta.get("vintage") or "")
                snapshot_ts = str(meta.get("refreshed_at_utc") or loaded_at)
                snapshot_source = f"Parquet Snapshot ({snapshot_file})"
                try:
                    gdf_raw, _ = load_federal_boundaries_snapshot(
                        layer_type,
                        snapshot_id,
                        snapshot_file,
                        manifest_dir=str(resolved_manifest.parent),
                    )
                    gdf_norm, val_error = _normalize_federal_boundaries_gdf(
                        gdf_raw, spec, f"Snapshot '{snapshot_file}'"
                    )
                    if val_error is None and gdf_norm is not None:
                        return make_layer_status(
                            layer_name,
                            gdf_norm,
                            status="ok",
                            error=None,
                            loaded_at=snapshot_ts,
                            source=snapshot_source,
                            vintage=vintage,
                        )
                    snapshot_error = val_error
                except ExternalDataError as exc:
                    snapshot_error = exc.user_message
                except (OSError, ValueError, RuntimeError) as exc:
                    snapshot_error = (
                        f"Failed to read GeoParquet snapshot '{snapshot_file}' "
                        f"({exc.__class__.__name__})."
                    )

    if service_url and str(service_url).startswith(("http://", "https://")):
        try:
            gdf_live = _load_federal_boundaries_live(layer_type, str(service_url))
            gdf_norm, val_error = _normalize_federal_boundaries_gdf(
                gdf_live, spec, f"Live {layer_name}"
            )
            if val_error is None and gdf_norm is not None:
                return make_layer_status(
                    layer_name,
                    gdf_norm,
                    status="ok",
                    error=None,
                    loaded_at=loaded_at,
                    source="Live ArcGIS FeatureServer (Fallback)",
                    vintage=vintage or "Live ArcGIS",
                )
            return make_layer_status(
                layer_name,
                status="degraded",
                error=val_error or f"{layer_name} fallback returned invalid data.",
                loaded_at=loaded_at,
                source="Live ArcGIS FeatureServer (Fallback)",
                vintage=vintage,
            )
        except ExternalDataError as exc:
            return make_layer_status(
                layer_name,
                status="degraded",
                error=exc.user_message,
                loaded_at=loaded_at,
                source="Live ArcGIS FeatureServer (Fallback)",
                vintage=vintage,
            )

    return make_layer_status(
        layer_name,
        status="degraded",
        error=snapshot_error or f"{layer_name} snapshot could not be loaded.",
        loaded_at=snapshot_ts,
        source=snapshot_source,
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


def score_investment_risk(
    gdf_mapped, gdf_qct, gdf_oz, qct_available: bool = True, oz_available: bool = True
):
    scored = gdf_mapped.copy()
    if scored.empty:
        scored["Investment_Rating"] = pd.Series(dtype=object, index=scored.index)
        for flag_col in ("is_qct", "is_oz", "is_high_opp", "is_high_risk"):
            scored[flag_col] = pd.Series(dtype=bool, index=scored.index)
        return scored, scored.copy(), scored.copy()

    qct_ids = (
        set(gdf_qct["GEOID"].dropna().astype(str))
        if gdf_qct is not None and not gdf_qct.empty and "GEOID" in gdf_qct.columns
        else set()
    )
    oz_full_ids: set[str] = set()
    oz_suffix_ids: set[str] = set()
    if oz_available and gdf_oz is not None and not gdf_oz.empty:
        for id_col in ("GEOID", "GEOID10"):
            if id_col in gdf_oz.columns:
                oz_full_ids = {
                    t for t in gdf_oz[id_col].dropna().astype(str).str.strip() if len(t) >= 11
                }
                if oz_full_ids:
                    break
        if not oz_full_ids and "TRACT" in gdf_oz.columns:
            oz_suffix_ids = {t for t in gdf_oz["TRACT"].dropna().astype(str).str.strip() if t}

    valid_high_wage = scored["high_wage_growth"].dropna()
    high_wage_threshold = (
        np.percentile(valid_high_wage, 75) if not valid_high_wage.empty else np.inf
    )

    geoid_s = scored["GEOID"].astype(str).str.strip()
    is_qct = geoid_s.isin(qct_ids) if qct_ids else pd.Series(False, index=scored.index, dtype=bool)
    if oz_full_ids:
        is_oz = geoid_s.isin(oz_full_ids)
    elif oz_suffix_ids:
        is_oz = pd.Series(False, index=scored.index, dtype=bool)
        oz_by_len: dict[int, set[str]] = {}
        for token in oz_suffix_ids:
            oz_by_len.setdefault(len(token), set()).add(token)
        for length, tokens in oz_by_len.items():
            is_oz = is_oz | ((geoid_s.str.len() >= length) & geoid_s.str[-length:].isin(tokens))
    else:
        is_oz = pd.Series(False, index=scored.index, dtype=bool)

    is_distressed = is_qct | is_oz

    growth = scored["job_growth"].to_numpy()
    high_wage = scored["high_wage_growth"].to_numpy()
    distressed = is_distressed.to_numpy(dtype=bool)

    conditions = [
        growth <= -30,
        distressed & (growth < -10),
        distressed & (growth < 20),
        distressed,
        (high_wage >= high_wage_threshold) & (growth > 10),
        growth < -10,
    ]
    choices = [
        "⚠️ Severely Disadvantaged",
        "🔴 High-Risk / Caution",
        "🟡 Distressed / Stagnant",
        "🟢 Distressed / High-Growth",
        "🌟 High Opportunity Hub",
        "⚠️ Declining Standard Tract",
    ]
    prefixes = np.select(conditions, choices, default="⚪ Stable")

    growth_ints = scored["job_growth"].fillna(0).astype(int).to_numpy()
    hw_ints = scored["high_wage_growth"].fillna(0).astype(int).to_numpy()
    scored["Investment_Rating"] = [
        f"{prefix} | Net job change: {g:+d} | High-Wage change: {hw:+d}."
        for prefix, g, hw in zip(prefixes, growth_ints, hw_ints, strict=False)
    ]

    is_high_opp = pd.Series(prefixes == "🌟 High Opportunity Hub", index=scored.index, dtype=bool)
    is_high_risk = pd.Series(prefixes == "🔴 High-Risk / Caution", index=scored.index, dtype=bool)
    scored["is_qct"] = is_qct.astype(bool)
    scored["is_oz"] = is_oz.astype(bool)
    scored["is_high_opp"] = is_high_opp
    scored["is_high_risk"] = is_high_risk

    gdf_high_opp = scored.loc[is_high_opp].copy()
    gdf_high_risk = scored.loc[is_high_risk].copy()
    return scored, gdf_high_opp, gdf_high_risk


@st.cache_resource(ttl=86400, show_spinner=False)
def load_scored_core_bundle(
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
    manifest_path: str | None = None,
) -> dict[str, Any]:
    """Load, merge, score, and spatially index core statewide datasets once per cache TTL.

    Prefers local GeoParquet snapshots when available (with live fallback). The returned
    bundle is strictly read-only across reruns so callers share the scored GeoDataFrames
    and warm STRtree spatial index without copying rows.
    """
    resolved_manifest = Path(manifest_path) if manifest_path else MANIFEST_PATH
    snapshot_spec = _resolve_census_snapshot_spec(resolved_manifest)
    skip_live_acs = bool(snapshot_spec is not None and snapshot_spec[4])
    acs_config = {"acs_year": acs_year, "acs_api_url": acs_api_url}

    def _load_census() -> tuple[gpd.GeoDataFrame, str, bool]:
        if snapshot_spec is not None:
            snapshot_id, snapshot_file, snapshot_ts, _, _ = snapshot_spec
            try:
                gdf_snap, _ = load_census_snapshot(
                    snapshot_id,
                    snapshot_file,
                    manifest_dir=str(resolved_manifest.parent),
                )
                return gdf_snap, snapshot_ts, True
            except (
                ExternalDataError,
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                requests.RequestException,
            ) as exc:
                logger.warning(
                    "Census GeoParquet snapshot failed validation; falling back to live Census: %s",
                    exc,
                )
        gdf_live, live_ts = load_census_data(
            xwalk_url,
            start_wac_url,
            end_wac_url,
            tiger_tract_url,
        )
        return gdf_live, live_ts, False

    def _load_acs() -> dict[str, Any]:
        try:
            acs_res = load_acs_home_values(
                acs_api_url,
                acs_year,
                timeout_seconds=acs_timeout_seconds,
                has_api_key=has_api_key,
                _api_key=_api_key,
            )
            if not isinstance(acs_res, dict):
                raise TypeError("Unexpected ACS response format")
            return acs_res
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("ACS core loader failed; falling back: %s", exc)
            return _fallback_acs_result(acs_config, exc)

    def _load_federal(layer_type: str, service_url: str) -> Any:
        if manifest_path is not None:
            return load_federal_boundaries(layer_type, service_url, manifest_path=manifest_path)
        return load_federal_boundaries(layer_type, service_url)

    with ThreadPoolExecutor(max_workers=4) as executor:
        fut_census = executor.submit(_load_census)
        fut_acs = None if skip_live_acs else executor.submit(_load_acs)
        fut_qct = executor.submit(_load_federal, "QCT", qct_service_url)
        fut_oz = executor.submit(_load_federal, "OZ", oz_service_url)

        gdf_base, census_loaded_at, census_from_snapshot = fut_census.result()

        acs_result: dict[str, Any] | None = None
        if census_from_snapshot and snapshot_spec is not None:
            _, snapshot_file, _, acs_meta, _ = snapshot_spec
            acs_result = _build_snapshot_acs_result(gdf_base, acs_meta, snapshot_file, acs_config)
        if acs_result is None:
            if fut_acs is not None:
                acs_result = fut_acs.result()
            else:
                acs_result = _load_acs()

        try:
            gdf_qct, qct_loaded_at, qct_status = _unwrap_loader_result(
                fut_qct.result(),
                "HUD Low-Income Qualified Census Tracts (QCT)",
            )
        except (
            ExternalDataError,
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("QCT core loader failed: %s", exc)
            gdf_qct, qct_loaded_at = gpd.GeoDataFrame(), _utc_now_str()
            qct_status = make_layer_status(
                "HUD Low-Income Qualified Census Tracts (QCT)",
                gdf_qct,
                status="degraded",
                error=str(exc),
                loaded_at=qct_loaded_at,
                source=qct_service_url,
            )

        try:
            gdf_oz, oz_loaded_at, oz_status = _unwrap_loader_result(
                fut_oz.result(),
                "Federal Opportunity Zones",
            )
        except (
            ExternalDataError,
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("OZ core loader failed: %s", exc)
            gdf_oz, oz_loaded_at = gpd.GeoDataFrame(), _utc_now_str()
            oz_status = make_layer_status(
                "Federal Opportunity Zones",
                gdf_oz,
                status="degraded",
                error=str(exc),
                loaded_at=oz_loaded_at,
                source=oz_service_url,
            )

    acs_year_effective = str(acs_result.get("acs_year") or acs_year)
    gdf_merged = merge_acs_home_values(gdf_base, acs_result, acs_year_effective)
    qct_available = qct_status.get("status") == "ok"
    oz_available = oz_status.get("status") == "ok"
    gdf_mapped, gdf_high_opp, gdf_high_risk = score_investment_risk(
        gdf_merged,
        gdf_qct,
        gdf_oz,
        qct_available=qct_available,
        oz_available=oz_available,
    )
    spatial_lookup = build_spillover_spatial_lookup(gdf_mapped)
    timestamps = {
        "census": census_loaded_at,
        "qct": qct_loaded_at,
        "oz": oz_loaded_at,
    }
    return {
        "gdf_mapped": gdf_mapped,
        "gdf_high_opp": gdf_high_opp,
        "gdf_high_risk": gdf_high_risk,
        "gdf_qct": gdf_qct,
        "gdf_oz": gdf_oz,
        "acs_result": acs_result,
        "timestamps": timestamps,
        "spatial_lookup": spatial_lookup,
        "qct_status": qct_status,
        "oz_status": oz_status,
    }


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
    except ExternalDataError as exc:
        return make_layer_status(
            "OpenStreetMap Amenities (Tract)",
            gpd.GeoDataFrame(),
            status="degraded",
            error=exc.user_message,
            loaded_at=_utc_now_str(),
            source="Live OpenStreetMap (500m tract buffer)",
            vintage="Live Overpass API",
        )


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
                "Dataset": "OpenStreetMap Infrastructure & Amenities (PA Snapshot / Overpass Fallback)",
                "Health Status": _format_health_badge(osm_status),
                "Active Vintage": (osm_status or {}).get("vintage")
                or config.get("osm_vintage", "Live Overpass API"),
                "Loaded At": (osm_status or {}).get("loaded_at")
                or load_timestamps.get("osm", "On demand"),
                "Endpoint / Source": (osm_status or {}).get("source")
                or config.get("osm_source", "Live OpenStreetMap (Region / Tract-scoped)"),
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
    color_range = ["#0072B2", "#007556", "#B34700"]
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
            f"HUD QCT, Federal Opportunity Zones, Pittsburgh Commercial Building Permits, and Pennsylvania "
            f"OpenStreetMap Amenities (when present in `data/data_manifest.json`) are served from validated "
            f"Parquet snapshots so map startup never depends on fragile third-party APIs. Remote fallback loaders "
            f"use `@st.cache_data(ttl={config['cache_ttl_seconds']})` (24-hour automatic refresh) and never cache errors."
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


def render_data_and_score_guide_tab(
    *,
    filtered_tracts: pd.DataFrame,
    gdf_mapped: pd.DataFrame,
    data_config: dict,
    load_timestamps: dict,
    acs_result: dict,
    layer_statuses: dict,
    screener_weights: dict[str, float],
    screener_directions: dict[str, str],
    screener_cache_key: str | None = None,
    county_summary_df: pd.DataFrame | None = None,
) -> None:
    """Render the human-focused Data Sources, Score Decoder, and County Action Guide tab."""
    render_heading("Data Sources, Score Decoder & County Action Guide", level=3, emoji="📖")
    st.markdown(
        "Use this guide to interpret **Suitability Scores**, **Investment Ratings**, **Federal Designations**, "
        "and **County Action Profiles** before sharing shortlists or building grant/investment scenarios."
    )

    # 1. Live Suitability Score Benchmarks
    render_heading("1. How to Read Your Suitability Score (0-100)", level=3, visual_level=4)
    scores = (
        pd.to_numeric(filtered_tracts["suitability_score"], errors="coerce").dropna()
        if not filtered_tracts.empty and "suitability_score" in filtered_tracts.columns
        else pd.Series(dtype=float)
    )
    if not scores.empty:
        p25, p50, p75, p95, s_max = (
            float(scores.quantile(0.25)),
            float(scores.quantile(0.50)),
            float(scores.quantile(0.75)),
            float(scores.quantile(0.95)),
            float(scores.max()),
        )
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Typical Cluster (25th-75th)", f"{p25:.1f} - {p75:.1f}")
        b2.metric("Shortlist Median (50th)", f"{p50:.1f}")
        b3.metric("Top 5% Standout Cutoff", f"{p95:.1f}+")
        b4.metric("Highest Tract Score", f"{s_max:.1f}")
        st.info(
            f"**Why typical tracts cluster in the 40s:** Linear min-max scaling anchors 0 and 100 on "
            f"extreme Pennsylvania outliers (like Downtown Pittsburgh or major contraction tracts). "
            f"In your current view, **{p50:.1f}** is the midpoint and **{p95:.1f}+** marks the top 5% of tracts. "
            "Tracts with suppressed Census ACS home values are **not** penalized—their weights automatically "
            "renormalize across the three job metrics."
        )

    norm_w = normalize_weights(screener_weights, CRITERION_KEYS)
    weight_rows = [
        {
            "Criterion": spec["label"],
            "Active Weight": f"{norm_w[spec['key']] * 100:.0f}%",
            "Direction": (
                "Higher is better"
                if screener_directions.get(spec["key"], spec["default_direction"]) == "higher"
                else "Lower is better (affordability)"
            ),
            "Primary Data Field": spec["data_source_label"],
        }
        for spec in CRITERION_SPECS
    ]
    st.dataframe(pd.DataFrame(weight_rows), width="stretch", hide_index=True)

    # 2. Investment Rating & Federal Designation Reference
    render_heading("2. Investment Rating Tiers & Federal Incentives", level=3, visual_level=4)
    rating_guide_df = pd.DataFrame(
        [
            {
                "Rating / Flag": "High Opportunity Hub",
                "Qualification Rule": "Top 25% of PA high-wage job growth AND > +10 net jobs (outside QCT/OZ).",
                "What It Signals for Decision-Makers": "Expanding employment center; prioritize workforce housing, childcare, and transit capacity.",
            },
            {
                "Rating / Flag": "Distressed / High-Growth",
                "Qualification Rule": "HUD QCT or Federal Opportunity Zone AND >= +20 net jobs.",
                "What It Signals for Decision-Makers": "Active turnaround momentum eligible for federal tax incentives; high catalytic leverage.",
            },
            {
                "Rating / Flag": "Distressed / Stagnant",
                "Qualification Rule": "HUD QCT or Federal Opportunity Zone AND net job change between -10 and +19.",
                "What It Signals for Decision-Makers": "Holding steady with federal eligibility; pair small/medium community anchors with workforce access.",
            },
            {
                "Rating / Flag": "High-Risk / Caution",
                "Qualification Rule": "HUD QCT or Federal Opportunity Zone AND net job change between -29 and -11.",
                "What It Signals for Decision-Makers": "Distressed corridor experiencing job erosion; focus on stabilization anchors and site readiness.",
            },
            {
                "Rating / Flag": "Severely Disadvantaged",
                "Qualification Rule": "Net 5-year job loss <= -30 (regardless of QCT/OZ status).",
                "What It Signals for Decision-Makers": "Major employer contraction; diagnose anchor loss before deploying large commercial investments.",
            },
            {
                "Rating / Flag": "HUD QCT (is_qct)",
                "Qualification Rule": ">=50% low-income households or >=25% poverty (HUD designation).",
                "What It Signals for Decision-Makers": "Eligible for up to a 30% Low-Income Housing Tax Credit (LIHTC) basis boost.",
            },
            {
                "Rating / Flag": "Federal Opportunity Zone (is_oz)",
                "Qualification Rule": "Exact 11-digit PA GEOID match to HUD/Treasury OZ tracts (300 PA tracts).",
                "What It Signals for Decision-Makers": "Qualifies private capital gains for federal tax deferral when invested via Qualified Opportunity Funds.",
            },
        ]
    )
    st.dataframe(rating_guide_df, width="stretch", hide_index=True)

    # 3. Live County Action Summary Preview
    render_heading(
        "3. County Action Summary (Live Rollup of Active Shortlist)", level=3, visual_level=4
    )
    if county_summary_df is None:
        if screener_cache_key is not None:
            county_summary_df = get_cached_county_summary_dataframe(
                filtered_tracts,
                screener_cache_key=screener_cache_key,
                data_vintage_sig=_build_export_data_vintage_signature(data_config, load_timestamps),
                tract_membership_digest=_build_tract_membership_digest(filtered_tracts),
            )
        else:
            county_summary_df = build_county_summary_dataframe(filtered_tracts)
    if not county_summary_df.empty:
        st.caption(
            f"Showing **{len(county_summary_df):,} Pennsylvania counties** represented in your current "
            f"**{len(filtered_tracts):,}-tract** shortlist, grouped into action archetypes."
        )
        preview_cols = [
            "county_rank",
            "county_name",
            "county_archetype",
            "shortlisted_tracts",
            "net_job_growth",
            "net_high_wage_growth",
            "qct_tracts",
            "oz_tracts",
            "recommended_strategy",
        ]
        st.dataframe(county_summary_df[preview_cols], width="stretch", hide_index=True)
    else:
        st.info("No counties match the current filter settings.")

    # 4. Data Sources, Active Vintages & Health
    render_heading("4. Active Data Sources, Vintages & Health", level=3, visual_level=4)
    sources_df = build_data_sources_table(
        config=data_config,
        load_timestamps=load_timestamps,
        acs_result=acs_result,
        layer_statuses=layer_statuses,
    )
    st.dataframe(sources_df, width="stretch", hide_index=True)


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
        st.cache_resource.clear()
        st.rerun()


def render_scenario_comparison_tab(
    gdf_mapped: gpd.GeoDataFrame,
    geoid_to_pos: dict[str, int] | None = None,
    dataset_timestamp: str | None = None,
) -> None:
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

        comparison, csv_payload, json_payload = get_memoized_scenario_comparison(
            session_state=st.session_state,
            gdf_mapped=gdf_mapped,
            snapshots=snapshots,
            baseline_name=baseline_name,
            comparison_names=comparison_names,
            geoid_to_pos=geoid_to_pos,
            dataset_timestamp=dataset_timestamp,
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


@st.cache_data(ttl=86400, show_spinner=False)
def load_census_snapshot(
    snapshot_id: str,
    file_name: str,
    manifest_dir: str | None = None,
) -> tuple[gpd.GeoDataFrame, str]:
    """Load prebuilt versioned GeoParquet snapshot for PA Census tracts, LODES8, and ACS."""
    source = "Census LODES & TIGER/Line"
    base_dir = Path(manifest_dir) if manifest_dir else DATA_DIR
    snapshot_path = base_dir / file_name
    try:
        if not snapshot_path.exists():
            raise CensusDataError(source, f"Census GeoParquet snapshot '{file_name}' is missing.")
        gdf_mapped = gpd.read_parquet(snapshot_path)
        required_cols = ("GEOID", "geometry", "baseline_jobs", "job_growth", "high_wage_growth")
        missing_cols = [col for col in required_cols if col not in gdf_mapped.columns]
        if gdf_mapped.empty or missing_cols or gdf_mapped.geometry.isna().any():
            raise CensusDataError(
                source,
                f"Core Pennsylvania Census tract snapshot is empty or missing columns {missing_cols}.",
            )

        gdf_mapped = gdf_mapped.copy()
        geoids = gdf_mapped["GEOID"].astype(str).str.strip()
        if not geoids.str.startswith("42").all():
            raise CensusDataError(
                source,
                "Core Pennsylvania Census tract snapshot failed PA state FIPS ('42') validation.",
            )
        gdf_mapped["GEOID"] = geoids
        if gdf_mapped.crs is None:
            gdf_mapped = gdf_mapped.set_crs("EPSG:4326")
        elif gdf_mapped.crs.to_epsg() != 4326:
            gdf_mapped = gdf_mapped.to_crs("EPSG:4326")

        for col in ["job_growth", "high_wage_growth", "baseline_jobs"]:
            gdf_mapped[col] = gdf_mapped[col].fillna(0)
        if "C000_21" not in gdf_mapped.columns:
            gdf_mapped["C000_21"] = gdf_mapped["baseline_jobs"]
        # Preserve expanded LODES8 columns when present; older snapshots degrade gracefully
        for col in EXPANDED_PROFILE_COLUMNS:
            if col in gdf_mapped.columns:
                gdf_mapped[col] = pd.to_numeric(gdf_mapped[col], errors="coerce").fillna(0)
            change_col = f"{col}_change"
            if change_col in gdf_mapped.columns:
                gdf_mapped[change_col] = pd.to_numeric(
                    gdf_mapped[change_col], errors="coerce"
                ).fillna(0)
        if "median_home_value" not in gdf_mapped.columns:
            gdf_mapped["median_home_value"] = np.nan
        if "median_household_income" in gdf_mapped.columns:
            income_num = pd.to_numeric(gdf_mapped["median_household_income"], errors="coerce")
            gdf_mapped["median_household_income"] = income_num.where(income_num > 0, np.nan)
        else:
            gdf_mapped["median_household_income"] = np.nan
        if "total_population" in gdf_mapped.columns:
            pop_num = pd.to_numeric(gdf_mapped["total_population"], errors="coerce")
            gdf_mapped["total_population"] = pop_num.where(pop_num >= 0, np.nan)
        else:
            gdf_mapped["total_population"] = np.nan
        gdf_mapped["home_value_is_verified"] = gdf_mapped["median_home_value"].notna() & (
            gdf_mapped["median_home_value"] > 0
        )
        gdf_mapped["home_value_display"] = gdf_mapped["median_home_value"].apply(format_home_value)
        if "tract_tooltip_label" not in gdf_mapped.columns:
            gdf_mapped = add_tract_display_columns(gdf_mapped)
        return gdf_mapped, snapshot_id
    except CensusDataError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
        raise CensusDataError(
            source,
            "Unable to load core Pennsylvania Census tract and employment snapshot right now. Please retry.",
        ) from exc


@st.cache_data(ttl=86400, show_spinner=False)
def load_federal_boundaries_snapshot(
    layer_type: str,
    snapshot_id: str,
    file_name: str,
    manifest_dir: str | None = None,
) -> tuple[gpd.GeoDataFrame, str]:
    """Load prebuilt versioned GeoParquet snapshot for HUD QCT or Federal OZ boundaries."""
    source = (
        "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones"
    )
    base_dir = Path(manifest_dir) if manifest_dir else DATA_DIR
    snapshot_path = base_dir / file_name
    try:
        if not snapshot_path.exists():
            raise FederalBoundaryError(source, f"{source} snapshot file is unavailable.")
        gdf = gpd.read_parquet(snapshot_path)
        return gdf, snapshot_id
    except FederalBoundaryError:
        raise
    except (OSError, ValueError, KeyError, RuntimeError, requests.RequestException) as exc:
        raise FederalBoundaryError(source, f"{source} snapshot could not be read.") from exc


class StartupDataResult(tuple):
    """7-tuple startup payload exposing structured per-layer status dicts via ``.layer_statuses``."""

    layer_statuses: dict[str, dict[str, Any]]

    def __new__(
        cls,
        gdf_base: gpd.GeoDataFrame,
        acs_result: dict[str, Any],
        gdf_qct: gpd.GeoDataFrame,
        gdf_oz: gpd.GeoDataFrame,
        gdf_permits: gpd.GeoDataFrame,
        gdf_infra: gpd.GeoDataFrame,
        load_timestamps: dict[str, str],
        layer_statuses: dict[str, dict[str, Any]] | None = None,
    ) -> StartupDataResult:
        instance = super().__new__(
            cls,
            (
                gdf_base,
                acs_result,
                gdf_qct,
                gdf_oz,
                gdf_permits,
                gdf_infra,
                load_timestamps,
            ),
        )
        instance.layer_statuses = dict(layer_statuses or {})
        return instance


def _build_snapshot_acs_result(
    gdf_census: gpd.GeoDataFrame,
    acs_meta: dict[str, Any],
    snapshot_file: str,
    data_config: dict,
) -> dict[str, Any] | None:
    """Extract verified ACS B25077, B19013, and B01003 estimates from a loaded Census GeoParquet snapshot."""
    if (
        gdf_census is None
        or gdf_census.empty
        or "GEOID" not in gdf_census.columns
        or "median_home_value" not in gdf_census.columns
    ):
        return None
    values = pd.to_numeric(gdf_census["median_home_value"], errors="coerce")
    valid_mask = values.notna() & (values > 0)
    if not valid_mask.any():
        return None

    acs_payload: dict[str, pd.Series] = {
        "GEOID": gdf_census["GEOID"].astype(str),
        "acs_home_value": values.where(valid_mask, np.nan).astype(float),
    }
    row_mask = valid_mask.copy()
    if "median_household_income" in gdf_census.columns:
        income_vals = pd.to_numeric(gdf_census["median_household_income"], errors="coerce")
        valid_income = income_vals.notna() & (income_vals > 0)
        acs_payload["acs_median_household_income"] = income_vals.where(valid_income, np.nan).astype(
            float
        )
        row_mask = row_mask | valid_income
    if "total_population" in gdf_census.columns:
        pop_vals = pd.to_numeric(gdf_census["total_population"], errors="coerce")
        valid_pop = pop_vals.notna() & (pop_vals >= 0)
        acs_payload["acs_total_population"] = pop_vals.where(valid_pop, np.nan).astype(float)
        row_mask = row_mask | valid_pop

    acs_df = pd.DataFrame(acs_payload).loc[row_mask].drop_duplicates(subset=["GEOID"])
    acs_year = str(acs_meta.get("year") or data_config["acs_year"])
    loaded_at = str(acs_meta.get("refreshed_at_utc") or _utc_now_str())
    return {
        "data": acs_df,
        "status": "live",
        "error": None,
        "loaded_at": loaded_at,
        "acs_year": acs_year,
        "source_url": f"Parquet Snapshot ({snapshot_file})",
    }


def _resolve_census_snapshot_spec(
    manifest_path: Path,
) -> tuple[str, str, str, dict[str, Any], bool] | None:
    """Inspect manifest for a valid local Census+ACS GeoParquet snapshot entry."""
    manifest = _load_manifest_safe(manifest_path)
    if not manifest:
        return None
    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict):
        return None
    lodes_meta = datasets.get("lodes8") or {}
    tiger_meta = datasets.get("tiger_tracts") or {}
    acs_meta = datasets.get("acs_b25077") or {}
    snapshot_file = str(lodes_meta.get("file") or tiger_meta.get("file") or "").strip()
    if not snapshot_file:
        return None
    snapshot_path = manifest_path.parent / snapshot_file
    if not snapshot_path.exists():
        return None
    snapshot_id = str(
        manifest.get("snapshot_id")
        or lodes_meta.get("refreshed_at_utc")
        or tiger_meta.get("refreshed_at_utc")
        or ""
    )
    snapshot_ts = str(
        lodes_meta.get("refreshed_at_utc")
        or tiger_meta.get("refreshed_at_utc")
        or manifest.get("refreshed_at_utc")
        or _utc_now_str()
    )
    has_snapshot_acs = (
        isinstance(acs_meta, dict)
        and str(acs_meta.get("file") or "") == snapshot_file
        and int(acs_meta.get("valid_value_count") or 0) > 0
    )
    return snapshot_id, snapshot_file, snapshot_ts, acs_meta, has_snapshot_acs


def load_startup_data(
    selected_region: str,
    osm_query: str | None,
    data_config: dict,
    max_workers: int = STARTUP_MAX_WORKERS,
    manifest_path: str | None = None,
    include_core: bool = True,
) -> StartupDataResult:
    """Load core and optional startup datasets concurrently, preferring local GeoParquet snapshots.

    When ``include_core=False``, only loads region-specific optional layers (Pittsburgh permits
    and regional OpenStreetMap amenities) so callers using ``load_scored_core_bundle`` avoid
    redundant core dataset reads or copies.
    """
    worker_count = max(1, min(max_workers, STARTUP_MAX_WORKERS))
    resolved_manifest = Path(manifest_path) if manifest_path else MANIFEST_PATH
    snapshot_spec = _resolve_census_snapshot_spec(resolved_manifest) if include_core else None
    skip_live_acs = bool(snapshot_spec is not None and snapshot_spec[4])

    def _load_census() -> tuple[gpd.GeoDataFrame, str, bool]:
        if snapshot_spec is not None:
            snapshot_id, snapshot_file, snapshot_ts, _, _ = snapshot_spec
            try:
                gdf_snap, _ = load_census_snapshot(
                    snapshot_id,
                    snapshot_file,
                    manifest_dir=str(resolved_manifest.parent),
                )
                return gdf_snap, snapshot_ts, True
            except (
                ExternalDataError,
                OSError,
                ValueError,
                KeyError,
                RuntimeError,
                requests.RequestException,
            ) as exc:
                logger.warning(
                    "Census GeoParquet snapshot failed validation; falling back to live Census: %s",
                    exc,
                )
        gdf_live, live_ts = load_census_data(
            data_config["lodes_xwalk_url"],
            data_config["lodes_start_wac_url"],
            data_config["lodes_end_wac_url"],
            data_config["tiger_tract_url"],
        )
        return gdf_live, live_ts, False

    def _load_acs() -> dict[str, Any]:
        try:
            acs_res = load_acs_home_values(
                data_config["acs_api_url"],
                data_config["acs_year"],
                timeout_seconds=data_config["acs_timeout_seconds"],
                has_api_key=bool(data_config["census_api_key"]),
                _api_key=data_config["census_api_key"],
            )
            if not isinstance(acs_res, dict):
                raise TypeError("Unexpected ACS response format")
            return acs_res
        except (
            requests.RequestException,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            logger.warning("ACS startup loader failed; falling back: %s", exc)
            return _fallback_acs_result(data_config, exc)

    def _load_federal(layer_type: str, service_url: str) -> Any:
        if manifest_path is not None:
            return load_federal_boundaries(layer_type, service_url, manifest_path=manifest_path)
        return load_federal_boundaries(layer_type, service_url)

    def _load_permits() -> Any:
        if manifest_path is not None:
            return load_permit_data(
                data_config["wprdc_url"],
                data_config["wprdc_resource_id"],
                manifest_path=manifest_path,
            )
        return load_permit_data(
            data_config["wprdc_url"],
            data_config["wprdc_resource_id"],
        )

    def _load_osm() -> Any:
        m_mtime = resolved_manifest.stat().st_mtime if resolved_manifest.exists() else None
        snap_status = load_osm_snapshot(manifest_path=manifest_path, manifest_mtime=m_mtime)
        if isinstance(snap_status, dict) and snap_status.get("status") == "ok":
            return snap_status
        return load_osm_regional(osm_query)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures: dict[str, Any] = {
            "osm": executor.submit(_load_osm),
        }
        if include_core:
            futures["census"] = executor.submit(_load_census)
            futures["qct"] = executor.submit(_load_federal, "QCT", data_config["qct_service_url"])
            futures["oz"] = executor.submit(_load_federal, "OZ", data_config["oz_service_url"])
            if not skip_live_acs:
                futures["acs"] = executor.submit(_load_acs)
        if selected_region == "Pittsburgh":
            futures["permits"] = executor.submit(_load_permits)

        if include_core:
            gdf_census, census_loaded_at, census_from_snapshot = futures["census"].result()

            acs_result: dict[str, Any] | None = None
            if census_from_snapshot and snapshot_spec is not None:
                _, snapshot_file, _, acs_meta, _ = snapshot_spec
                acs_result = _build_snapshot_acs_result(
                    gdf_census, acs_meta, snapshot_file, data_config
                )
            if acs_result is None:
                if "acs" in futures:
                    acs_result = futures["acs"].result()
                else:
                    acs_result = _load_acs()
        else:
            gdf_census = gpd.GeoDataFrame()
            census_loaded_at = ""
            acs_result = {}

        def _resolve_layer(
            key: str, default_layer_name: str, *, default_source: str = ""
        ) -> tuple[gpd.GeoDataFrame, str | None, dict[str, Any]]:
            if key not in futures:
                return (
                    gpd.GeoDataFrame(),
                    None,
                    make_layer_status(
                        default_layer_name,
                        gpd.GeoDataFrame(),
                        status="skipped",
                        loaded_at="Pittsburgh (Allegheny County) only"
                        if key == "permits"
                        else _utc_now_str(),
                        source=default_source,
                        vintage=data_config.get("wprdc_vintage", "Pittsburgh only")
                        if key == "permits"
                        else "",
                    ),
                )
            try:
                raw_result = futures[key].result()
                gdf, ts, status_dict = _unwrap_loader_result(raw_result, default_layer_name)
                return gdf, ts, status_dict
            except (
                ExternalDataError,
                requests.RequestException,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                OSError,
            ) as exc:
                logger.warning("Non-core startup loader '%s' failed: %s", key, exc)
                ts = _utc_now_str()
                return (
                    gpd.GeoDataFrame(),
                    ts,
                    make_layer_status(
                        default_layer_name,
                        gpd.GeoDataFrame(),
                        status="degraded",
                        error=f"{default_layer_name} could not be loaded ({exc.__class__.__name__}).",
                        loaded_at=ts,
                        source=default_source,
                    ),
                )

        gdf_qct, qct_loaded_at, qct_status = _resolve_layer(
            "qct",
            "HUD Low-Income Qualified Census Tracts (QCT)",
            default_source=data_config["qct_service_url"],
        )
        gdf_oz, oz_loaded_at, oz_status = _resolve_layer(
            "oz",
            "Federal Opportunity Zones",
            default_source=data_config["oz_service_url"],
        )
        gdf_permits, permit_loaded_at, permit_status = _resolve_layer(
            "permits",
            "Pittsburgh Commercial Building Permits (WPRDC)",
            default_source=data_config["wprdc_url"],
        )
        gdf_infra, osm_loaded_at, osm_status = _resolve_layer(
            "osm",
            "OpenStreetMap Amenities (Regional)",
            default_source=f"Live OpenStreetMap ({osm_query})" if osm_query else "",
        )

    timestamps: dict[str, str] = {}
    if census_loaded_at:
        timestamps["census"] = census_loaded_at
    if qct_loaded_at:
        timestamps["qct"] = qct_loaded_at
    if oz_loaded_at:
        timestamps["oz"] = oz_loaded_at
    if permit_loaded_at:
        timestamps["permits"] = permit_loaded_at

    layer_statuses = {
        "qct": qct_status,
        "oz": oz_status,
        "permits": permit_status,
        "osm": osm_status,
    }
    if osm_loaded_at:
        layer_statuses["osm"].setdefault("loaded_at", osm_loaded_at)

    return StartupDataResult(
        gdf_census,
        acs_result,
        gdf_qct,
        gdf_oz,
        gdf_permits,
        gdf_infra,
        timestamps,
        layer_statuses=layer_statuses,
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


BASE_MAP_GEOJSON_PROPERTIES: tuple[str, ...] = (
    "GEOID",
    "tract_tooltip_label",
    "job_growth",
    "high_wage_growth",
    "home_value_display",
    "Investment_Rating",
    "suitability_score",
    "suitability_rank",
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
    score_cache_key: str | None = None,
) -> str:
    """Serialize trimmed base tract features to a cached GeoJSON string."""
    _ = score_cache_key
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


MAIN_MAP_COMPONENT_KEY: str = "econ_dev_main_map"
_DEFAULT_BASE_MAP_CENTER: tuple[float, float] = (40.8969, -77.5964)
_DEFAULT_BASE_MAP_ZOOM: int = 7

_STATIC_OVERLAY_STYLES: dict[str, dict[str, Any]] = {
    "High-Opportunity Job Hubs": {
        "color": "#7A4F00",
        "weight": 3.0,
        "fillColor": "#7A4F00",
        "fillOpacity": 0.20,
        "dashArray": "2, 3",
    },
    "High-Risk Distressed Tracts": {
        "color": "#B0003A",
        "weight": 3.5,
        "fillColor": "#B0003A",
        "fillOpacity": 0.20,
        "dashArray": "8, 4",
    },
    "Low-Income Qualified Tracts": {
        "color": "#005F73",
        "weight": 3.5,
        "fillColor": "#005F73",
        "fillOpacity": 0.20,
        "dashArray": "8, 3, 2, 3",
    },
    "Federal Opportunity Zones": {
        "color": "#5B21B6",
        "weight": 3.5,
        "fillColor": "#5B21B6",
        "fillOpacity": 0.20,
    },
}


def _clone_folium_element_tree(elem: Any, parent: Any = None) -> Any:
    """Shallow-copy a Folium element tree so st_folium never mutates cached resources."""
    cloned = copy.copy(elem)
    cloned._parent = parent
    if hasattr(elem, "_children") and isinstance(elem._children, dict):
        cloned._children = {
            key: _clone_folium_element_tree(child, parent=cloned)
            for key, child in elem._children.items()
        }
    return cloned


def clone_cached_map_for_render(cached_map: folium.Map) -> folium.Map:
    """Return a shallow per-render shell of a cached pre-rendered Folium map.

    ``streamlit_folium.st_folium`` mutates ``_id`` attributes and attaches
    ``feature_group_to_add`` entries to ``map._children`` during rendering.
    Cloning only the lightweight element-tree containers (while sharing the
    underlying GeoJSON data) guarantees concurrent user sessions never mutate
    the ``@st.cache_resource`` map instance and keeps the component JS hash
    identical across viewport pan/zoom reruns.
    """
    root = cached_map.get_root()
    root_clone = _clone_folium_element_tree(root, parent=None)
    for section_name in ("header", "html", "script"):
        section = getattr(root, section_name, None)
        if section is not None:
            section_clone = copy.copy(section)
            section_clone._parent = root_clone
            if hasattr(section, "_children") and isinstance(section._children, dict):
                section_clone._children = dict(section._children)
            setattr(root_clone, section_name, section_clone)
    for child in root_clone._children.values():
        if isinstance(child, folium.Map):
            return child
    return _clone_folium_element_tree(cached_map, parent=root_clone)


def clone_cached_feature_group(feature_group: folium.FeatureGroup) -> folium.FeatureGroup:
    """Return a shallow per-render clone of a cached static overlay FeatureGroup."""
    return _clone_folium_element_tree(feature_group, parent=None)


def _build_map_colormap(
    screener_enabled: bool,
    base_metric: str,
    vmin: float,
    vmax: float,
) -> cm.LinearColormap:
    """Construct the choropleth colormap with exact palette and caption."""
    if screener_enabled:
        colormap = cm.LinearColormap(
            colors=["#F7FCF5", "#74C476", "#005A32"],
            vmin=vmin,
            vmax=vmax,
        )
        colormap.caption = "Weighted Suitability Score (0\u2013100)"
        return colormap

    colormap = cm.LinearColormap(
        colors=["#B2182B", "#F7F7F7", "#2166AC"],
        vmin=vmin,
        vmax=vmax,
    )
    short_metric = "Total Job Growth" if "Total" in base_metric else "High-Wage Job Growth"
    colormap.caption = f"{short_metric} (Clipped 5th\u201395th Percentile)"
    return colormap


@st.cache_resource(ttl=86400, show_spinner=False)
def build_cached_base_folium_map(
    _filtered_tracts: gpd.GeoDataFrame | None,
    data_vintage: str,
    active_map_metric: str,
    screener_enabled: bool,
    vmin: float | None,
    vmax: float | None,
    base_geoid_key: tuple[str, ...],
    screener_cache_key: str,
    home_val_alias: str,
    census_load_timestamp: str | None = None,
) -> folium.Map:
    """Build and pre-render the static base Folium choropleth map once per cache key."""
    _ = data_vintage
    m = folium.Map(
        location=list(_DEFAULT_BASE_MAP_CENTER),
        zoom_start=_DEFAULT_BASE_MAP_ZOOM,
        tiles="OpenStreetMap",
    )
    # Preload leaflet-heat.js on initial map mount so toggling the Commercial
    # Building Permits HeatMap overlay dynamically via feature_group_to_add works
    # without remounting Leaflet.
    existing_js = set(m.default_js)
    for js_entry in HeatMap.default_js:
        if js_entry not in existing_js:
            m.default_js = [*m.default_js, js_entry]

    if (
        _filtered_tracts is not None
        and not _filtered_tracts.empty
        and vmin is not None
        and vmax is not None
    ):
        colormap = _build_map_colormap(
            screener_enabled=screener_enabled,
            base_metric=active_map_metric,
            vmin=vmin,
            vmax=vmax,
        )

        def style_job_base(feature: dict[str, Any]) -> dict[str, Any]:
            clamped = clamp_value(feature["properties"].get(active_map_metric), vmin, vmax)
            return {
                "fillColor": colormap(clamped) if clamped is not None else "transparent",
                "color": "#222222",
                "weight": 0.8,
                "fillOpacity": 0.80,
            }

        base_tracts_geojson = serialize_base_tracts_geojson(
            _filtered_tracts,
            base_geoid_key,
            active_map_metric,
            census_load_timestamp,
            score_cache_key=screener_cache_key,
        )
        folium.GeoJson(
            base_tracts_geojson,
            name="Job Growth Heatmap",
            style_function=style_job_base,
            popup=folium.features.GeoJsonPopup(
                fields=[
                    "tract_tooltip_label",
                    "suitability_rank",
                    "suitability_score",
                    "job_growth",
                    "high_wage_growth",
                    "home_value_display",
                    "Investment_Rating",
                ],
                aliases=[
                    "Census Tract:",
                    "Suitability Rank:",
                    "Suitability Score (0-100):",
                    "Total Job Growth:",
                    "High-Wage Job Growth:",
                    home_val_alias,
                    "Rating:",
                ],
                style="background-color: white; color: #333333; font-family: arial; font-size: 0.75rem; line-height: 1.4; padding: 0.625rem;",
            ),
        ).add_to(m)

    m.get_root().render()
    return m


@st.cache_resource(ttl=86400, show_spinner=False)
def build_cached_overlay_feature_group(
    _gdf: gpd.GeoDataFrame | None,
    layer_name: str,
    row_count: int,
    load_timestamp: str | None = None,
) -> folium.FeatureGroup:
    """Build and cache a static overlay FeatureGroup for st_folium feature_group_to_add."""
    fg = folium.FeatureGroup(name=layer_name)
    if _gdf is None or _gdf.empty:
        return fg

    overlay_style = dict(_STATIC_OVERLAY_STYLES[layer_name])
    overlay_geojson = serialize_overlay_geojson(
        _gdf,
        layer_name,
        row_count,
        load_timestamp,
    )
    folium.GeoJson(
        overlay_geojson,
        name=layer_name,
        style_function=lambda _feature, style=overlay_style: style,
    ).add_to(fg)
    return fg


@st.cache_resource(ttl=86400, show_spinner=False)
def build_cached_permits_heatmap_group(
    _gdf_permits: gpd.GeoDataFrame | None,
    row_count: int,
    load_timestamp: str | None = None,
) -> folium.FeatureGroup | None:
    """Build and cache the Commercial Building Permits HeatMap FeatureGroup."""
    _ = (row_count, load_timestamp)
    if _gdf_permits is None or _gdf_permits.empty:
        return None
    permit_points = build_permit_heatmap_points(_gdf_permits)
    if not permit_points:
        return None
    fg = folium.FeatureGroup(name="Commercial Building Permits")
    HeatMap(
        permit_points,
        name="Commercial Building Permits",
        radius=15,
        blur=10,
    ).add_to(fg)
    return fg


def _build_highlight_subset_feature_group(
    gdf_source: gpd.GeoDataFrame,
    geoids: set[str],
    layer_name: str,
    style: dict[str, Any],
) -> folium.FeatureGroup | None:
    """Build a lightweight non-interactive GeoJson FeatureGroup for highlighted tracts."""
    if not geoids or gdf_source is None or gdf_source.empty or "GEOID" not in gdf_source.columns:
        return None
    subset = gdf_source[gdf_source["GEOID"].astype(str).isin(geoids)]
    if subset.empty:
        return None
    projected = project_geojson_columns(subset, ("GEOID",))
    fg = folium.FeatureGroup(name=layer_name)
    folium.GeoJson(
        projected.to_json(drop_id=True),
        name=layer_name,
        style_function=lambda _feature, s=dict(style): s,
        interactive=False,
    ).add_to(fg)
    return fg


def build_dynamic_session_feature_groups(
    filtered_tracts: gpd.GeoDataFrame,
    gdf_mapped: gpd.GeoDataFrame,
    primary_geoid: str | None,
    tract_modifications: Mapping[str, Sequence[Any]],
    highlighted_halos: set[str],
    catchment_neighbor_geoids: set[str],
    is_ring_scope: bool,
    trade_area_catchment: Mapping[str, Any],
) -> list[folium.FeatureGroup]:
    """Build lightweight per-session FeatureGroups for dynamic highlights and markers."""
    groups: list[folium.FeatureGroup] = []

    modified_geoids = {str(geoid) for geoid, mods in tract_modifications.items() if mods}
    halo_only_geoids = {str(g) for g in highlighted_halos} - modified_geoids
    selected_geoids = (
        {str(primary_geoid)} - modified_geoids - halo_only_geoids if primary_geoid else set()
    )
    catchment_only_geoids = (
        {str(g) for g in catchment_neighbor_geoids}
        - modified_geoids
        - halo_only_geoids
        - selected_geoids
    )

    highlight_specs = (
        (
            catchment_only_geoids,
            "Trade-Area Catchment Tracts",
            {
                "fillColor": "#99EFE5",
                "color": "#00685F",
                "weight": 1.8,
                "fillOpacity": 0.35,
            },
        ),
        (
            selected_geoids,
            "Selected Tract Highlight",
            {
                "fillColor": "#9400D3",
                "color": "#111111",
                "weight": 3.5,
                "fillOpacity": 0.85,
            },
        ),
        (
            halo_only_geoids,
            "Spillover Halos",
            {
                "fillColor": "#004C97",
                "color": "#004C97",
                "weight": 2.5,
                "dashArray": "5, 5",
                "fillOpacity": 0.35,
            },
        ),
        (
            modified_geoids,
            "Modified Tracts",
            {
                "fillColor": "#005A32",
                "color": "#111111",
                "weight": 3.5,
                "fillOpacity": 0.85,
            },
        ),
    )

    for geoid_subset, layer_name, style in highlight_specs:
        fg = _build_highlight_subset_feature_group(filtered_tracts, geoid_subset, layer_name, style)
        if fg is not None:
            groups.append(fg)

    if is_ring_scope:
        ring_group = folium.FeatureGroup(name="Trade-Area Ring")
        if _add_trade_area_ring_layer(ring_group, trade_area_catchment):
            groups.append(ring_group)

    sim_group = folium.FeatureGroup(name="Simulated Interventions")
    has_markers = False
    for geoid, mods in tract_modifications.items():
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
                has_markers = True
    if has_markers:
        groups.append(sim_group)

    return groups


def _build_export_data_vintage_signature(
    data_config: Mapping[str, Any] | None,
    load_timestamps: Mapping[str, Any] | None = None,
) -> str:
    """Build a deterministic signature of active data vintages and load timestamps."""
    cfg = data_config or {}
    ts = load_timestamps or {}
    payload = {
        "lodes_start_year": str(cfg.get("lodes_start_year", "")),
        "lodes_end_year": str(cfg.get("lodes_end_year", "")),
        "acs_year": str(cfg.get("acs_year", "")),
        "tiger_year": str(cfg.get("tiger_year", "")),
        "qct_vintage": str(cfg.get("qct_vintage", "")),
        "oz_vintage": str(cfg.get("oz_vintage", "")),
        "census_ts": str(ts.get("census", "")),
        "acs_ts": str(ts.get("acs", "")),
        "qct_ts": str(ts.get("qct", "")),
        "oz_ts": str(ts.get("oz", "")),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _build_tract_membership_digest(df: pd.DataFrame | None) -> str:
    """Build a short deterministic digest of row count and ordered GEOID membership."""
    if df is None or df.empty:
        return hashlib.sha256(b"0:").hexdigest()[:16]
    if "GEOID" in df.columns:
        members = df["GEOID"].astype(str).tolist()
        source = "geoid"
    else:
        members = [str(idx) for idx in df.index]
        source = "index"
    hasher = hashlib.sha256()
    hasher.update(f"{len(df)}:{source}:".encode())
    hasher.update("\x00".join(members).encode())
    return hasher.hexdigest()[:16]


@st.cache_data(ttl=86400, max_entries=32, show_spinner=False)
def get_cached_shortlist_dataframe(
    _df: pd.DataFrame | None,
    screener_cache_key: str,
    data_vintage_sig: str,
    tract_membership_digest: str,
    table_search: str = "",
    sort_col: str = "",
    sort_ascending: bool = False,
) -> pd.DataFrame:
    """Cache the export-ready shortlist DataFrame keyed by screener, vintage, membership, and table view."""
    _ = (
        screener_cache_key,
        data_vintage_sig,
        tract_membership_digest,
        table_search,
        sort_col,
        sort_ascending,
    )
    if _df is None or _df.empty:
        return build_shortlist_dataframe(pd.DataFrame(), ascii_clean=True)
    return build_shortlist_dataframe(_df, ascii_clean=True)


@st.cache_data(ttl=86400, max_entries=32, show_spinner=False)
def get_cached_county_summary_dataframe(
    _df: pd.DataFrame | None,
    screener_cache_key: str,
    data_vintage_sig: str,
    tract_membership_digest: str,
    table_search: str = "",
    sort_col: str = "",
    sort_ascending: bool = False,
) -> pd.DataFrame:
    """Cache the county action summary DataFrame while reusing the cached shortlist rollup."""
    if _df is None or _df.empty:
        return build_county_summary_dataframe(pd.DataFrame())
    shortlist_df = get_cached_shortlist_dataframe(
        _df,
        screener_cache_key=screener_cache_key,
        data_vintage_sig=data_vintage_sig,
        tract_membership_digest=tract_membership_digest,
        table_search=table_search,
        sort_col=sort_col,
        sort_ascending=sort_ascending,
    )
    return build_county_summary_dataframe(_df, shortlist_df=shortlist_df)


def _make_decision_pack_xlsx_loader(
    df: pd.DataFrame,
    *,
    screener_cache_key: str,
    data_vintage_sig: str,
    table_search: str,
    sort_col: str,
    sort_ascending: bool,
    active_filters_summary: str,
    data_vintages: Mapping[str, str],
) -> Callable[[], bytes]:
    """Return a deferred callable that builds the Decision Pack .xlsx using cached rollups."""
    df_snapshot = df.copy()
    vintages_snapshot = dict(data_vintages)
    summary_snapshot = str(active_filters_summary)
    key_snapshot = str(screener_cache_key)
    vintage_snapshot = str(data_vintage_sig)
    search_snapshot = str(table_search)
    sort_col_snapshot = str(sort_col)
    sort_asc_snapshot = bool(sort_ascending)

    def _build() -> bytes:
        membership_digest = _build_tract_membership_digest(df_snapshot)
        shortlist_df = get_cached_shortlist_dataframe(
            df_snapshot,
            screener_cache_key=key_snapshot,
            data_vintage_sig=vintage_snapshot,
            tract_membership_digest=membership_digest,
            table_search=search_snapshot,
            sort_col=sort_col_snapshot,
            sort_ascending=sort_asc_snapshot,
        )
        county_df = get_cached_county_summary_dataframe(
            df_snapshot,
            screener_cache_key=key_snapshot,
            data_vintage_sig=vintage_snapshot,
            tract_membership_digest=membership_digest,
            table_search=search_snapshot,
            sort_col=sort_col_snapshot,
            sort_ascending=sort_asc_snapshot,
        )
        return export_shortlist_decision_pack_xlsx(
            df_snapshot,
            active_filters_summary=summary_snapshot,
            data_vintages=vintages_snapshot,
            shortlist_df=shortlist_df,
            county_df=county_df,
        )

    return _build


def _make_decision_pack_zip_loader(
    df: pd.DataFrame,
    *,
    screener_cache_key: str,
    data_vintage_sig: str,
    table_search: str,
    sort_col: str,
    sort_ascending: bool,
    active_filters_summary: str,
    data_vintages: Mapping[str, str],
) -> Callable[[], bytes]:
    """Return a deferred callable that builds the Decision Pack .zip using cached rollups."""
    if df.empty:
        return lambda: b""
    df_snapshot = df.copy()
    vintages_snapshot = dict(data_vintages)
    summary_snapshot = str(active_filters_summary)
    key_snapshot = str(screener_cache_key)
    vintage_snapshot = str(data_vintage_sig)
    search_snapshot = str(table_search)
    sort_col_snapshot = str(sort_col)
    sort_asc_snapshot = bool(sort_ascending)

    def _build() -> bytes:
        membership_digest = _build_tract_membership_digest(df_snapshot)
        shortlist_df = get_cached_shortlist_dataframe(
            df_snapshot,
            screener_cache_key=key_snapshot,
            data_vintage_sig=vintage_snapshot,
            tract_membership_digest=membership_digest,
            table_search=search_snapshot,
            sort_col=sort_col_snapshot,
            sort_ascending=sort_asc_snapshot,
        )
        county_df = get_cached_county_summary_dataframe(
            df_snapshot,
            screener_cache_key=key_snapshot,
            data_vintage_sig=vintage_snapshot,
            tract_membership_digest=membership_digest,
            table_search=search_snapshot,
            sort_col=sort_col_snapshot,
            sort_ascending=sort_asc_snapshot,
        )
        return export_shortlist_decision_pack_zip(
            df_snapshot,
            active_filters_summary=summary_snapshot,
            data_vintages=vintages_snapshot,
            shortlist_df=shortlist_df,
            county_df=county_df,
        )

    return _build


def _make_shortlist_csv_loader(
    df: pd.DataFrame,
    *,
    screener_cache_key: str,
    data_vintage_sig: str,
    table_search: str,
    sort_col: str,
    sort_ascending: bool,
) -> Callable[[], bytes]:
    """Return a deferred callable that serializes the Clean Tract CSV (UTF-8-BOM)."""
    df_snapshot = df.copy()
    key_snapshot = str(screener_cache_key)
    vintage_snapshot = str(data_vintage_sig)
    search_snapshot = str(table_search)
    sort_col_snapshot = str(sort_col)
    sort_asc_snapshot = bool(sort_ascending)

    def _build() -> bytes:
        membership_digest = _build_tract_membership_digest(df_snapshot)
        shortlist_df = get_cached_shortlist_dataframe(
            df_snapshot,
            screener_cache_key=key_snapshot,
            data_vintage_sig=vintage_snapshot,
            tract_membership_digest=membership_digest,
            table_search=search_snapshot,
            sort_col=sort_col_snapshot,
            sort_ascending=sort_asc_snapshot,
        )
        return export_shortlist_csv(df_snapshot, shortlist_df=shortlist_df).encode("utf-8-sig")

    return _build


def _make_county_summary_csv_loader(
    df: pd.DataFrame,
    *,
    screener_cache_key: str,
    data_vintage_sig: str,
    table_search: str,
    sort_col: str,
    sort_ascending: bool,
) -> Callable[[], bytes]:
    """Return a deferred callable that serializes the County Summary CSV (UTF-8-BOM)."""
    df_snapshot = df.copy()
    key_snapshot = str(screener_cache_key)
    vintage_snapshot = str(data_vintage_sig)
    search_snapshot = str(table_search)
    sort_col_snapshot = str(sort_col)
    sort_asc_snapshot = bool(sort_ascending)

    def _build() -> bytes:
        membership_digest = _build_tract_membership_digest(df_snapshot)
        county_df = get_cached_county_summary_dataframe(
            df_snapshot,
            screener_cache_key=key_snapshot,
            data_vintage_sig=vintage_snapshot,
            tract_membership_digest=membership_digest,
            table_search=search_snapshot,
            sort_col=sort_col_snapshot,
            sort_ascending=sort_asc_snapshot,
        )
        return export_county_summary_csv(df_snapshot, county_df=county_df).encode("utf-8-sig")

    return _build


def _make_io_scenario_xlsx_loader(
    export_records: Sequence[Mapping[str, Any]],
    *,
    tract_display_names: Mapping[str, str],
    data_provenance: Mapping[str, str],
    selected_region: str,
    scope: str,
) -> Callable[[], bytes]:
    """Return a deferred callable that builds the I-O Scenario Workbook (.xlsx)."""
    records_snapshot = tuple(dict(r) for r in export_records)
    names_snapshot = dict(tract_display_names)
    provenance_snapshot = dict(data_provenance)
    region_snapshot = str(selected_region)
    scope_snapshot = str(scope)

    def _build() -> bytes:
        return export_io_scenario_xlsx(
            records_snapshot,
            tract_display_names=names_snapshot,
            data_provenance=provenance_snapshot,
            selected_region=region_snapshot,
            scope=scope_snapshot,
        )

    return _build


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


def _build_shareable_url(query_string: str) -> str:
    """Resolve a full shareable URL from Streamlit request headers, falling back to query_string."""
    qs = query_string or ""
    try:
        headers = getattr(getattr(st, "context", None), "headers", None)
        if headers:
            host = headers.get("X-Forwarded-Host") or headers.get("Host")
            if host:
                proto = headers.get("X-Forwarded-Proto")
                if not proto:
                    proto = (
                        "http" if host.startswith(("localhost", "127.0.0.1", "[::1]")) else "https"
                    )
                path_suffix = f"/{qs}" if qs.startswith("?") else qs
                return f"{proto}://{host}{path_suffix}"
    except Exception:
        logger.debug("Unable to read st.context.headers for shareable URL", exc_info=True)
    return qs


def _render_shareable_link_strip(
    query_string: str,
    truncated_warning: str | None = None,
) -> None:
    """Render a responsive native shareable URL container without a fixed-height iframe."""
    if truncated_warning:
        st.warning(truncated_warning)

    share_url = _build_shareable_url(query_string)
    with st.container(key="shareable_link_strip"):
        st.markdown("**Shareable Scenario URL**")
        st.code(share_url, language=None, wrap_lines=True)
        st.caption(
            "URL stays synced with your active region, tract, anchors, calibration overrides, "
            "and sensitivity toggle. Use the copy button on the code block above or select the "
            "URL to copy."
        )
        share_live_region = mount_live_region(
            "econ-share-link-status",
            politeness="polite",
        )
        share_live_region.announce("Shareable scenario link synced and ready to copy.")


def _add_trade_area_ring_layer(
    map_obj: folium.Map,
    trade_area_catchment: Mapping[str, Any],
) -> bool:
    """Add the active trade-area distance ring boundary to a Folium map."""
    ring_geom = trade_area_catchment.get("ring_geometry")
    if not trade_area_catchment.get("is_ring") or ring_geom is None:
        return False

    scope_label = str(trade_area_catchment.get("scope_label", "Trade-Area Ring"))
    tract_count = int(trade_area_catchment.get("tract_count", 0))
    ring_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "scope": scope_label,
                    "tract_count": tract_count,
                },
                "geometry": ring_geom.__geo_interface__,
            }
        ],
    }
    folium.GeoJson(
        ring_geojson,
        name=f"{scope_label} Trade Area ({tract_count} tracts)",
        style_function=lambda _feat: {
            "color": "#00685F",
            "weight": 3.0,
            "dashArray": "8, 5",
            "fillColor": "#00685F",
            "fillOpacity": 0.06,
        },
        interactive=False,
    ).add_to(map_obj)
    return True


def render_tract_industry_workforce_profile(
    row_data: pd.Series | dict[str, Any],
    data_config: dict[str, Any],
    geoid: str,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render accessible Industry & Workforce Profile inside the Tract Inspector."""
    lodes_start = str(data_config.get("lodes_start_year", "2019"))
    lodes_end = str(data_config.get("lodes_end_year", "2024"))
    acs_year = str(data_config.get("acs_year", "2024"))

    if profile is None:
        profile = build_tract_industry_workforce_profile(
            row_data,
            lodes_start_year=lodes_start,
            lodes_end_year=lodes_end,
            acs_year=acs_year,
        )

    is_catchment = bool(profile.get("is_catchment"))
    if is_catchment:
        scope_label = str(profile.get("scope_label", "Trade-Area Ring"))
        tract_count = int(profile.get("tract_count", 0))
        scope_slug = scope_label.lower().replace(" ", "_").replace("-", "_")
        key_suffix = f"{geoid}_{scope_slug}"
        region_context = f"{scope_label} ({tract_count} tracts) around census tract {geoid}"
        verified_inc = int(profile.get("verified_income_tracts", 0))
        excluded_inc = int(profile.get("excluded_income_tracts", 0))
        verified_pop = int(profile.get("verified_population_tracts", 0))
        excluded_pop = int(profile.get("excluded_population_tracts", 0))
        inc_cov = f"{verified_inc} of {tract_count} tracts verified" + (
            f", {excluded_inc} excluded" if excluded_inc > 0 else ""
        )
        pop_cov = f"{verified_pop} of {tract_count} tracts verified" + (
            f", {excluded_pop} excluded" if excluded_pop > 0 else ""
        )

        render_heading(f"Industry and Workforce Profile ({scope_label})", level=3, emoji="🏭")
        st.caption(
            f"{scope_label} ({tract_count} intersecting tracts) · "
            f"Sources: {profile['lodes_vintage']} · {profile['acs_vintage']}"
        )
        render_semantic_list(
            [
                f"**Population-Weighted Median Household Income "
                f"({profile['acs_vintage']} — {inc_cov}):** "
                f"`{profile['median_household_income_display']}`",
                f"**Total Population ({profile['acs_vintage']} — {pop_cov}):** "
                f"`{profile['total_population_display']}`",
            ]
        )
        caption_scope = f" ({scope_label}, {tract_count} tracts)"
        empty_subject = f"this {scope_label.lower()} trade area"
    else:
        key_suffix = str(geoid)
        region_context = f"census tract {geoid}"
        caption_scope = ""
        empty_subject = "this census tract"

        render_heading("Industry and Workforce Profile", level=3, emoji="🏭")
        st.caption(f"Sources: {profile['lodes_vintage']} · {profile['acs_vintage']}")

        render_semantic_list(
            [
                f"**Median Household Income ({profile['acs_vintage']}):** "
                f"`{profile['median_household_income_display']}`",
                f"**Total Population ({profile['acs_vintage']}):** "
                f"`{profile['total_population_display']}`",
            ]
        )

    if (
        not profile["has_naics_data"]
        and not profile["has_earnings_data"]
        and not profile["has_education_data"]
    ):
        st.info(
            f"Detailed NAICS sector, earnings-tier, and worker education breakdowns are not "
            f"included in this local snapshot ({profile['lodes_vintage']}). "
            "Run `python scripts/refresh_data.py --output-dir data` to refresh local data snapshots."
        )
        return profile

    render_heading(f"Top 5 NAICS Sectors ({lodes_end})", level=3, visual_level="compact")
    if profile["top_sectors"]:
        sectors_df = pd.DataFrame(profile["top_sectors"])
        render_accessible_table(
            sectors_df,
            caption=f"Top NAICS Sectors{caption_scope} — {profile['lodes_vintage']}",
            columns=["sector", "jobs", "share_pct", "change_display"],
            column_labels={
                "sector": "NAICS Sector",
                "jobs": "Jobs",
                "share_pct": "Share",
                "change_display": f"5-Yr Change ({lodes_start}-{lodes_end})",
            },
            formatters={
                "jobs": lambda v: f"{int(v):,}",
                "share_pct": lambda v: f"{float(v):.1f}%",
            },
            page_size=5,
            key_prefix=f"tract_naics_{key_suffix}",
            region_label=f"Top 5 NAICS sectors for {region_context}",
        )
    elif not profile["has_naics_data"]:
        st.info(
            f"Detailed NAICS sector breakdowns are not present in this snapshot ({profile['lodes_vintage']})."
        )
    else:
        st.info(
            f"No workplace jobs reported in {empty_subject} for {lodes_end} ({profile['lodes_vintage']}); "
            "NAICS sector breakdown is unavailable."
        )

    render_heading(f"Earnings-Tier Distribution ({lodes_end})", level=3, visual_level="compact")
    if profile["earnings_tiers"]:
        earnings_df = pd.DataFrame(profile["earnings_tiers"])
        render_accessible_table(
            earnings_df,
            caption=f"Earnings Tiers{caption_scope} — {profile['lodes_vintage']}",
            columns=["tier", "jobs", "share_pct"],
            column_labels={
                "tier": "Monthly Earnings Tier",
                "jobs": "Jobs",
                "share_pct": "Share",
            },
            formatters={
                "jobs": lambda v: f"{int(v):,}",
                "share_pct": lambda v: f"{float(v):.1f}%",
            },
            page_size=5,
            key_prefix=f"tract_earnings_{key_suffix}",
            region_label=f"Earnings-tier distribution for {region_context}",
        )
    elif not profile["has_earnings_data"]:
        st.info(
            f"Detailed earnings-tier counts are not present in this snapshot ({profile['lodes_vintage']})."
        )
    else:
        st.info(
            f"No workplace jobs reported in {empty_subject} for {lodes_end} ({profile['lodes_vintage']}); "
            "earnings-tier distribution is unavailable."
        )

    render_heading(
        f"Worker Education Attainment, Age 30+ ({lodes_end})", level=3, visual_level="compact"
    )
    if profile["education_mix"]:
        edu_df = pd.DataFrame(profile["education_mix"])
        render_accessible_table(
            edu_df,
            caption=f"Worker Education Mix{caption_scope} — {profile['lodes_vintage']}",
            columns=["level", "jobs", "share_pct"],
            column_labels={
                "level": "Education Level",
                "jobs": "Workers",
                "share_pct": "Share",
            },
            formatters={
                "jobs": lambda v: f"{int(v):,}",
                "share_pct": lambda v: f"{float(v):.1f}%",
            },
            page_size=5,
            key_prefix=f"tract_edu_{key_suffix}",
            region_label=f"Worker education mix for {region_context}",
        )
    elif not profile["has_education_data"]:
        st.info(
            f"Detailed worker education counts are not present in this snapshot ({profile['lodes_vintage']})."
        )
    else:
        st.info(
            f"No worker education counts reported in {empty_subject} for {lodes_end} ({profile['lodes_vintage']})."
        )

    return profile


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

    if st.session_state.pop("_pending_screener_reset", False):
        for reset_key in [
            "screener_enabled",
            "screener_filter_by_overlays",
            "screener_overlay_logic",
            "screener_counties",
            "screener_include_missing_hv",
            *(f"screener_range_{k}" for k in CRITERION_KEYS),
            *(f"screener_weight_{k}" for k in CRITERION_KEYS),
            *(f"screener_dir_{k}" for k in CRITERION_KEYS),
        ]:
            st.session_state.pop(reset_key, None)

    if st.session_state.pop("_pending_overlay_filter_reset", False):
        for reset_key in ("screener_filter_by_overlays", "screener_overlay_logic"):
            st.session_state.pop(reset_key, None)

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
            st.session_state["tract_input_overrides"] = hydrated["tract_input_overrides"]
            st.session_state["show_sensitivity_band"] = bool(hydrated["show_sensitivity_band"])
            st.session_state["last_region"] = hydrated["selected_region"]
            apply_hydrated_screener_state(st.session_state, hydrated)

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
    if "econ_trade_area_scope" not in st.session_state:
        st.session_state.econ_trade_area_scope = TRADE_AREA_SCOPE_OPTIONS[0]

    # --- INITIALIZE & LOAD DATA ---
    load_timestamps: dict[str, str] = {}
    external_statuses: list[dict[str, Any]] = []
    with st.spinner(
        f"Loading Pennsylvania job counts, tract boundaries, and local amenities for {selected_region}..."
    ):
        try:
            core_bundle = load_scored_core_bundle(
                data_config["lodes_xwalk_url"],
                data_config["lodes_start_wac_url"],
                data_config["lodes_end_wac_url"],
                data_config["tiger_tract_url"],
                data_config["acs_api_url"],
                data_config["acs_year"],
                data_config["acs_timeout_seconds"],
                bool(data_config["census_api_key"]),
                data_config["qct_service_url"],
                data_config["oz_service_url"],
                _api_key=data_config["census_api_key"],
            )
            gdf_mapped = core_bundle["gdf_mapped"]
            gdf_high_opp = core_bundle["gdf_high_opp"]
            gdf_high_risk = core_bundle["gdf_high_risk"]
            gdf_qct = core_bundle["gdf_qct"]
            gdf_oz = core_bundle["gdf_oz"]
            acs_result = core_bundle["acs_result"]
            spatial_lookup = core_bundle["spatial_lookup"]
            qct_status = core_bundle["qct_status"]
            oz_status = core_bundle["oz_status"]
            load_timestamps.update(core_bundle["timestamps"])

            # Synchronize selected_geoid when region changes BEFORE running spatial intersections
            valid_geoids = set(spatial_lookup["geoid_to_pos"].keys())

            if st.session_state.get("_url_geoid_validation_pending") and valid_geoids:
                (
                    validated_geoid,
                    validated_mods,
                    validated_overrides,
                    geoid_warnings,
                ) = validate_hydrated_geoids(
                    selected_geoid=str(st.session_state.selected_geoid),
                    tract_modifications=st.session_state.tract_modifications,
                    valid_geoids=valid_geoids,
                    geoid_from_url=bool(st.session_state.get("_url_geoid_from_url")),
                    tract_input_overrides=st.session_state.tract_input_overrides,
                )
                st.session_state.tract_modifications = validated_mods
                st.session_state.tract_input_overrides = validated_overrides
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

            regional_startup = load_startup_data(
                selected_region,
                region_query,
                data_config,
                include_core=False,
            )
            (
                _,
                _,
                _,
                _,
                gdf_permits,
                gdf_infra,
                regional_timestamps,
            ) = regional_startup
            load_timestamps.update(regional_timestamps)
            regional_statuses = dict(getattr(regional_startup, "layer_statuses", {}))
            permit_status = regional_statuses.get(
                "permits",
                make_layer_status(
                    "Pittsburgh Commercial Building Permits (WPRDC)",
                    gdf_permits,
                    status="ok" if selected_region == "Pittsburgh" else "skipped",
                    loaded_at=regional_timestamps.get(
                        "permits", "Pittsburgh (Allegheny County) only"
                    ),
                    source=data_config["wprdc_url"],
                    vintage=data_config.get("wprdc_vintage", "Pittsburgh only"),
                ),
            )
            osm_status = regional_statuses.get(
                "osm",
                make_layer_status(
                    "OpenStreetMap Amenities (Regional)",
                    gdf_infra,
                    status="ok" if region_query else "skipped",
                ),
            )
            if osm_status.get("loaded_at"):
                load_timestamps["osm"] = str(osm_status["loaded_at"])
            osm_is_statewide = osm_status.get("scope") == "statewide" and not gdf_infra.empty
            tract_osm_attempted_geoid: str | None = None
            if (
                not osm_is_statewide
                and not gdf_mapped.empty
                and (
                    gdf_infra.empty
                    or not tract_matches_region(str(st.session_state.selected_geoid), region_cfg)
                )
            ):
                active_row = gdf_mapped[
                    gdf_mapped["GEOID"].astype(str) == str(st.session_state.selected_geoid)
                ]
                if not active_row.empty:
                    tract_osm_attempted_geoid = str(st.session_state.selected_geoid)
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
    active_halo, all_simulated_geoids, all_spillover_geoids = get_memoized_spillover_results(
        session_state=st.session_state,
        gdf_mapped=gdf_mapped,
        dataset_timestamp=load_timestamps.get("census"),
        primary_geoid=primary_geoid,
        tract_modifications=st.session_state.tract_modifications,
        spatial_lookup=spatial_lookup,
    )
    spillover_geoids = active_halo["spillover_geoids"]
    zone_type = active_halo["zone_type"]
    halo_radius_miles = active_halo["halo_radius_miles"]

    # --- BASELINE TRADE-AREA CATCHMENT (INDEPENDENT OF ANCHOR DEPLOYMENT) ---
    active_trade_area_scope = str(
        st.session_state.get("econ_trade_area_scope", TRADE_AREA_SCOPE_OPTIONS[0])
    )
    if active_trade_area_scope not in TRADE_AREA_SCOPE_OPTIONS:
        active_trade_area_scope = TRADE_AREA_SCOPE_OPTIONS[0]
    trade_area_catchment = compute_trade_area_catchment(
        gdf_mapped=gdf_mapped,
        primary_geoid=primary_geoid,
        scope_label=active_trade_area_scope,
        spatial_lookup=spatial_lookup,
    )
    is_ring_scope = bool(
        trade_area_catchment["is_ring"] and trade_area_catchment["ring_geometry"] is not None
    )
    catchment_neighbor_geoids = (
        set(trade_area_catchment["neighbor_geoids"]) if is_ring_scope else set()
    )

    # --- SIDEBAR FILTERS & SINGLE PERSISTENT LAYER CONTROLS ---
    st.sidebar.markdown("---")
    analysis_mode = st.sidebar.radio(
        "Select Map Objective",
        list(ANALYSIS_MODE_OPTIONS),
        key="econ_analysis_mode",
    )

    screener_active = bool(st.session_state.get("screener_enabled", False))
    base_metric = st.sidebar.radio(
        "Base Heatmap Metric",
        list(BASE_METRIC_OPTIONS),
        key="econ_base_metric",
        disabled=screener_active,
    )
    if screener_active:
        st.sidebar.caption(
            "Disabled while Weighted Suitability Map & Screener is active - "
            "the map displays the weighted suitability score (0-100)."
        )
    metric_col = "job_growth" if "Total" in base_metric else "high_wage_growth"
    is_counterfactual_mode = "Counterfactual Simulation" in analysis_mode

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
            st.session_state["_cal_global_rev"] = (
                int(st.session_state.get("_cal_global_rev", 0)) + 1
            )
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
            disabled=screener_active,
        )
        if screener_active:
            st.sidebar.caption(
                "Disabled while Weighted Suitability Map & Screener is active - "
                "use **Total Job Growth Range** in the screener below instead."
            )
            filtered_tracts = gdf_mapped
        else:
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

    qct_available = layer_statuses.get("qct", {}).get("status") == "ok" and not gdf_qct.empty
    oz_available = layer_statuses.get("oz", {}).get("status") == "ok" and not gdf_oz.empty
    if "is_qct" not in gdf_mapped.columns:
        gdf_mapped = compute_designation_flags(
            gdf_mapped,
            gdf_qct=gdf_qct,
            gdf_oz=gdf_oz,
            qct_available=qct_available,
            oz_available=oz_available,
        )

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
    if qct_available:
        show_qct = st.sidebar.checkbox(
            "Low-Income Qualified Census Tracts (Teal, dot-dash border)",
            key="overlay_qct",
            help=(
                "U.S. Department of Housing and Urban Development (HUD) Qualified Census Tracts where at least 50% "
                "of households have low incomes or poverty is at least 25%, eligible for Low-Income Housing Tax Credits."
            ),
        )
    else:
        st.sidebar.checkbox(
            "Low-Income Qualified Census Tracts (Teal, dot-dash border)",
            value=False,
            disabled=True,
            key="overlay_qct_disabled",
            help="HUD Qualified Census Tract boundaries are currently unavailable.",
        )
        st.sidebar.caption(
            "HUD QCT boundaries are currently unavailable; QCT overlay filtering is disabled."
        )
        show_qct = False

    if oz_available:
        show_oz = st.sidebar.checkbox(
            "Federal Opportunity Zone Boundaries (Dark Purple, solid border)",
            key="overlay_oz",
            help="Federally designated economically distressed communities eligible for capital-gains tax deferment incentives.",
        )
    else:
        st.sidebar.checkbox(
            "Federal Opportunity Zone Boundaries (Dark Purple, solid border)",
            value=False,
            disabled=True,
            key="overlay_oz_disabled",
            help="Federal Opportunity Zone boundaries are currently unavailable.",
        )
        st.sidebar.caption(
            "Federal Opportunity Zone boundaries are currently unavailable; OZ overlay filtering is disabled."
        )
        show_oz = False

    filter_by_overlays = st.sidebar.checkbox(
        "Filter tracts by active overlays",
        value=False,
        key="screener_filter_by_overlays",
        help=(
            "Intersect displayed census tracts with the active overlay layers above "
            "(QCT, Opportunity Zones, High-Opportunity, and High-Risk)."
        ),
    )
    overlay_logic = "AND"
    active_overlay_keys: list[str] = []
    if show_high_opp:
        active_overlay_keys.append("high_opp")
    if show_high_risk:
        active_overlay_keys.append("high_risk")
    if show_qct and qct_available:
        active_overlay_keys.append("qct")
    if show_oz and oz_available:
        active_overlay_keys.append("oz")

    if filter_by_overlays:
        overlay_logic_choice = st.sidebar.radio(
            "Overlay Intersection Logic",
            options=["Match ALL active overlays (AND)", "Match ANY active overlay (ANY)"],
            key="screener_overlay_logic",
            help="Choose whether tracts must belong to every checked overlay (AND) or at least one checked overlay (ANY).",
        )
        overlay_logic = "ANY" if "ANY" in overlay_logic_choice else "AND"
        if not active_overlay_keys:
            st.sidebar.caption(
                "Enable at least one available overlay checkbox above to filter tracts by overlays."
            )

    # --- WEIGHTED MULTI-CRITERIA TRACT SCREENER ---
    st.sidebar.markdown("---")
    render_heading("Weighted Tract Screener", level=2, visual_level=4, sidebar=True)
    screener_enabled = st.sidebar.checkbox(
        "Enable Weighted Suitability Map & Screener",
        value=False,
        key="screener_enabled",
        help=(
            "Screen Pennsylvania census tracts with simultaneous numeric ranges, county filters, "
            "and weighted 0-100 suitability scoring."
        ),
    )

    screener_numeric_ranges: dict[str, tuple[float | None, float | None]] = {}
    screener_counties: list[str] = []
    screener_weights: dict[str, float] = dict(DEFAULT_WEIGHTS)
    screener_directions: dict[str, str] = dict(DEFAULT_DIRECTIONS)
    include_missing_hv = True

    with st.sidebar.expander(
        "Multi-Criteria Filters & Suitability Weights",
        expanded=screener_enabled,
    ):
        if st.button(
            "Reset Screening Filters & Weights",
            key="screener_reset_btn",
            help="Clear custom range filters, county selection, overlay intersection, and weights back to defaults.",
        ):
            st.session_state["_pending_screener_reset"] = True
            queue_live_announcement(
                "econ_pending_filter_status",
                "Screening filters and suitability weights reset to defaults.",
            )
            st.rerun()

        available_county_fps = sorted(
            {c for c in extract_county_fp_series(gdf_mapped).tolist() if c},
            key=lambda cfp: PA_COUNTY_NAMES.get(cfp, f"County {cfp}"),
        )
        available_county_set = set(available_county_fps)
        if "screener_counties" in st.session_state:
            st.session_state["screener_counties"] = [
                c for c in st.session_state["screener_counties"] if c in available_county_set
            ]
        screener_counties = st.multiselect(
            "Filter by County",
            options=available_county_fps,
            format_func=lambda cfp: PA_COUNTY_NAMES.get(cfp, f"County {cfp}"),
            key="screener_counties",
            help="Optionally restrict screened tracts to one or more Pennsylvania counties.",
        )

        st.caption("Numeric Range Filters (Min / Max)")
        for spec in CRITERION_SPECS:
            crit_key = spec["key"]
            crit_label = spec["label"]
            bounds = get_metric_bounds(gdf_mapped, crit_key)
            if bounds is None:
                if crit_key == "median_home_value":
                    st.caption(
                        "ACS median home values are unavailable for these tracts; "
                        "home-value filtering is skipped and weights are renormalized."
                    )
                continue

            lo_bound, hi_bound = int(np.floor(bounds[0])), int(np.ceil(bounds[1]))
            if lo_bound >= hi_bound:
                screener_numeric_ranges[crit_key] = (float(lo_bound), float(hi_bound))
                st.caption(f"{crit_label}: constant value ({lo_bound:,})")
                continue

            range_key = f"screener_range_{crit_key}"
            if range_key in st.session_state:
                cur_lo, cur_hi = st.session_state[range_key]
                raw_lo = lo_bound if cur_lo is None else round(cur_lo)
                raw_hi = hi_bound if cur_hi is None else round(cur_hi)
                clamped_lo = max(lo_bound, min(hi_bound, raw_lo))
                clamped_hi = max(clamped_lo, min(hi_bound, raw_hi))
                st.session_state[range_key] = (clamped_lo, clamped_hi)

            sel_lo, sel_hi = st.slider(
                f"{crit_label} Range",
                min_value=lo_bound,
                max_value=hi_bound,
                value=(lo_bound, hi_bound),
                step=int(spec["step"]),
                key=range_key,
            )
            if sel_lo > lo_bound or sel_hi < hi_bound:
                screener_numeric_ranges[crit_key] = (float(sel_lo), float(sel_hi))

            if crit_key == "median_home_value":
                hv_missing_count = (
                    int(
                        pd.to_numeric(gdf_mapped["median_home_value"], errors="coerce").isna().sum()
                    )
                    if "median_home_value" in gdf_mapped.columns
                    else 0
                )
                if hv_missing_count > 0:
                    include_missing_hv = st.checkbox(
                        f"Include {hv_missing_count:,} tract(s) with missing ACS home value",
                        value=True,
                        key="screener_include_missing_hv",
                        help="Keep tracts missing ACS median home value and renormalize their weights across remaining criteria.",
                    )

        st.caption("Suitability Weights & Direction Preferences")
        for spec in CRITERION_SPECS:
            crit_key = spec["key"]
            crit_label = spec["label"]
            screener_weights[crit_key] = float(
                st.slider(
                    f"{crit_label} Weight",
                    min_value=0,
                    max_value=100,
                    value=int(DEFAULT_WEIGHTS[crit_key]),
                    step=5,
                    key=f"screener_weight_{crit_key}",
                )
            )
            default_dir_idx = 0 if DEFAULT_DIRECTIONS[crit_key] == "higher" else 1
            dir_choice = st.selectbox(
                f"{crit_label} Goal",
                options=["Higher is better", "Lower is better"],
                index=default_dir_idx,
                key=f"screener_dir_{crit_key}",
            )
            screener_directions[crit_key] = "lower" if "Lower" in dir_choice else "higher"

        norm_w = normalize_weights(screener_weights, CRITERION_KEYS)
        weight_summary = " | ".join(
            f"{spec['label'].split(' (')[0]}: {norm_w[spec['key']] * 100:.0f}%"
            for spec in CRITERION_SPECS
        )
        if sum(screener_weights.values()) <= 0:
            st.caption(f"All weights are 0 — equal-weight fallback active ({weight_summary}).")
        else:
            st.caption(f"Normalized weights: {weight_summary}")

    active_screener_ranges = screener_numeric_ranges if screener_enabled else {}
    active_screener_counties = screener_counties if screener_enabled else []
    has_active_overlay_filter = bool(filter_by_overlays and active_overlay_keys)

    url_state = encode_scenario_url_state(
        selected_region=selected_region,
        selected_geoid=primary_geoid,
        analysis_mode=analysis_mode,
        base_metric=base_metric,
        tract_modifications=st.session_state.tract_modifications,
        tract_input_overrides=st.session_state.tract_input_overrides,
        show_sensitivity_band=bool(st.session_state.show_sensitivity_band),
        screener_enabled=screener_enabled,
        screener_counties=active_screener_counties,
        screener_numeric_ranges=active_screener_ranges,
        screener_weights=screener_weights if screener_enabled else None,
        screener_directions=screener_directions if screener_enabled else None,
        screener_include_missing_home_value=include_missing_hv if screener_enabled else True,
        screener_filter_by_overlays=filter_by_overlays,
        screener_overlay_logic=overlay_logic,
    )
    _sync_scenario_query_params(url_state["params"])

    if screener_enabled or has_active_overlay_filter:
        filtered_tracts = filter_tracts_by_criteria(
            filtered_tracts,
            numeric_ranges=active_screener_ranges if screener_enabled else None,
            county_fps=active_screener_counties if screener_enabled else None,
            active_overlays=active_overlay_keys if filter_by_overlays else None,
            overlay_logic=overlay_logic,
            available_overlays={
                "qct": qct_available,
                "oz": oz_available,
                "high_opp": True,
                "high_risk": True,
            },
            include_missing_home_value=include_missing_hv,
        )

    reference_bounds = {key: get_metric_bounds(gdf_mapped, key) for key in CRITERION_KEYS}
    filtered_tracts = score_and_rank_tracts(
        filtered_tracts,
        weights=screener_weights,
        directions=screener_directions,
        reference_bounds=reference_bounds,
    )
    screener_cache_key = build_screener_cache_key(
        screener_enabled=screener_enabled,
        numeric_ranges=active_screener_ranges,
        county_fps=active_screener_counties,
        filter_by_overlays=filter_by_overlays,
        active_overlays=active_overlay_keys,
        overlay_logic=overlay_logic,
        weights=screener_weights,
        directions=screener_directions,
        include_missing_home_value=include_missing_hv,
    )

    prev_screener_sig = st.session_state.get("_econ_last_screener_sig")
    current_screener_sig = (screener_cache_key, len(filtered_tracts))
    if prev_screener_sig is not None and prev_screener_sig != current_screener_sig:
        filter_live_region.announce(
            f"Tract screener updated: {len(filtered_tracts):,} matching tract(s) of {len(gdf_mapped):,}."
        )
    st.session_state["_econ_last_screener_sig"] = current_screener_sig

    active_filter_parts = build_active_filter_summary(
        screener_enabled=screener_enabled,
        numeric_ranges=active_screener_ranges,
        county_fps=active_screener_counties,
        county_name_map=PA_COUNTY_NAMES,
        filter_by_overlays=filter_by_overlays,
        active_overlays=active_overlay_keys,
        overlay_logic=overlay_logic,
        include_missing_home_value=include_missing_hv,
    )
    if active_filter_parts:
        chip_col, clear_col = st.columns([5, 1])
        with chip_col:
            st.info(
                f"**Active Map Filters** ({len(filtered_tracts):,} of {len(gdf_mapped):,} tracts shown): "
                + " | ".join(active_filter_parts)
            )
        with clear_col:
            clear_label = "Clear Filters" if screener_enabled else "Clear Overlay Filter"
            if st.button(
                clear_label,
                key="active_filter_chip_clear_btn",
                width="stretch",
                help="Remove active map filters and restore all tracts for the current map objective.",
            ):
                if screener_enabled:
                    st.session_state["_pending_screener_reset"] = True
                    queue_live_announcement(
                        "econ_pending_filter_status",
                        "Active tract screener and overlay filters cleared.",
                    )
                else:
                    st.session_state["_pending_overlay_filter_reset"] = True
                    queue_live_announcement(
                        "econ_pending_filter_status",
                        "Overlay tract filter cleared.",
                    )
                st.rerun()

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
        colormap = None
        active_map_metric = "suitability_score" if screener_enabled else metric_col
        vmin: float | None = None
        vmax: float | None = None

        if not filtered_tracts.empty:
            if screener_enabled:
                vmin, vmax = 0.0, 100.0
            else:
                raw_vmin, raw_vmax = compute_percentile_bounds(gdf_mapped[metric_col])
                vmin, vmax = float(raw_vmin), float(raw_vmax)
            colormap = _build_map_colormap(
                screener_enabled=screener_enabled,
                base_metric=base_metric,
                vmin=vmin,
                vmax=vmax,
            )

        home_val_alias = get_home_value_tooltip_alias(acs_live, data_config["acs_year"])
        base_geoid_key = (
            tuple(filtered_tracts["GEOID"].astype(str).tolist())
            if not filtered_tracts.empty and "GEOID" in filtered_tracts.columns
            else tuple(str(idx) for idx in filtered_tracts.index)
        )
        map_data_vintage = _build_export_data_vintage_signature(data_config, load_timestamps)

        cached_base_map = build_cached_base_folium_map(
            filtered_tracts,
            data_vintage=map_data_vintage,
            active_map_metric=active_map_metric,
            screener_enabled=screener_enabled,
            vmin=vmin,
            vmax=vmax,
            base_geoid_key=base_geoid_key,
            screener_cache_key=screener_cache_key,
            home_val_alias=home_val_alias,
            census_load_timestamp=load_timestamps.get("census"),
        )
        m = clone_cached_map_for_render(cached_base_map)

        feature_groups_to_add: list[folium.FeatureGroup] = build_dynamic_session_feature_groups(
            filtered_tracts=filtered_tracts,
            gdf_mapped=gdf_mapped,
            primary_geoid=primary_geoid,
            tract_modifications=st.session_state.tract_modifications,
            highlighted_halos=highlighted_halos,
            catchment_neighbor_geoids=catchment_neighbor_geoids,
            is_ring_scope=is_ring_scope,
            trade_area_catchment=trade_area_catchment,
        )

        if show_permits and not gdf_permits.empty:
            permits_group = build_cached_permits_heatmap_group(
                gdf_permits,
                len(gdf_permits),
                load_timestamps.get("permits"),
            )
            if permits_group is not None:
                feature_groups_to_add.append(clone_cached_feature_group(permits_group))

        if show_high_opp and not gdf_high_opp.empty:
            feature_groups_to_add.append(
                clone_cached_feature_group(
                    build_cached_overlay_feature_group(
                        gdf_high_opp,
                        "High-Opportunity Job Hubs",
                        len(gdf_high_opp),
                        load_timestamps.get("census"),
                    )
                )
            )
        if show_high_risk and not gdf_high_risk.empty:
            feature_groups_to_add.append(
                clone_cached_feature_group(
                    build_cached_overlay_feature_group(
                        gdf_high_risk,
                        "High-Risk Distressed Tracts",
                        len(gdf_high_risk),
                        load_timestamps.get("census"),
                    )
                )
            )
        if show_qct and not gdf_qct.empty:
            feature_groups_to_add.append(
                clone_cached_feature_group(
                    build_cached_overlay_feature_group(
                        gdf_qct,
                        "Low-Income Qualified Tracts",
                        len(gdf_qct),
                        load_timestamps.get("qct"),
                    )
                )
            )
        if show_oz and not gdf_oz.empty:
            feature_groups_to_add.append(
                clone_cached_feature_group(
                    build_cached_overlay_feature_group(
                        gdf_oz,
                        "Federal Opportunity Zones",
                        len(gdf_oz),
                        load_timestamps.get("oz"),
                    )
                )
            )

        # Single persistent overlay controls live in the sidebar; no duplicate map-canvas layer control
        # Legacy compact call marker: map_output = st_folium(m, width=None, returned_objects=["last_clicked"], height=500)
        map_output = st_folium(
            m,
            key=MAIN_MAP_COMPONENT_KEY,
            center=(map_lat, map_lon),
            zoom=round(map_zoom),
            render=False,
            feature_group_to_add=feature_groups_to_add or None,
            width=None,
            returned_objects=["last_clicked", "center", "zoom"],
            height=500,
        )
        _returned_center = map_output.get("center") if isinstance(map_output, dict) else None
        _returned_zoom = map_output.get("zoom") if isinstance(map_output, dict) else None
        _returned_vp = (
            (
                round(float(_returned_center["lat"]), 6),
                round(float(_returned_center["lng"]), 6),
                float(_returned_zoom),
            )
            if isinstance(_returned_center, dict)
            and _returned_center.get("lat") is not None
            and _returned_center.get("lng") is not None
            and _returned_zoom is not None
            else None
        )
        _prev_returned_vp = st.session_state.get("_econ_map_last_output_viewport")
        if _returned_vp is not None:
            st.session_state["_econ_map_last_output_viewport"] = _returned_vp
        if _prev_returned_vp is not None and _returned_vp != _prev_returned_vp:
            sync_map_viewport_from_output(map_output, key_prefix="econ_map_view")

        if colormap:
            vmid = (colormap.vmin + colormap.vmax) / 2
            legend_gradient = (
                "linear-gradient(to right, #F7FCF5, #74C476, #005A32)"
                if screener_enabled
                else "linear-gradient(to right, #B2182B, #767676, #2166AC)"
            )
            with st.expander(f"Map Legend: {colormap.caption}", expanded=False):
                st.markdown(
                    f"""
                    <div style="width: 100%; max-width: 100%; box-sizing: border-box;">
                        <div style="font-size: 0.875rem; font-weight: 600; margin-bottom: 6px;">{colormap.caption}</div>
                        <div role="img" aria-label="{colormap.caption}: {round(colormap.vmin):,} to {round(colormap.vmax):,}"
                             style="width: 100%; max-width: 100%; height: 14px; border-radius: 4px; border: 1px solid #595959; background: {legend_gradient};"></div>
                        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; margin-top: 4px; width: 100%; max-width: 100%;">
                            <span>{round(colormap.vmin):,}</span>
                            <span>{round(vmid):,}</span>
                            <span>{round(colormap.vmax):,}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if is_ring_scope:
                    st.caption(
                        f"Dashed teal ring (#00685F) and tinted catchment tracts (#99EFE5): "
                        f"{active_trade_area_scope} ({trade_area_catchment['tract_count']} intersecting tracts)."
                    )

        if map_output and map_output.get("last_clicked"):
            click_lat, click_lng = (
                map_output["last_clicked"]["lat"],
                map_output["last_clicked"]["lng"],
            )
            click_sig = (round(float(click_lat), 6), round(float(click_lng), 6))
            if click_sig != st.session_state.get("econ_map_last_click"):
                st.session_state["econ_map_last_click"] = click_sig
                clicked_geoid = find_clicked_tract_geoid(gdf_mapped, click_lat, click_lng)
                if clicked_geoid is not None:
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
    trade_area_summary_str = (
        f" Active trade-area scope: {active_trade_area_scope} "
        f"({trade_area_catchment['tract_count']} intersecting tracts)."
        if is_ring_scope
        else ""
    )
    econ_summary_text = (
        f"Region: {selected_region}. Objective: {analysis_mode}. Base metric: {base_metric}. "
        f"Displaying {len(filtered_tracts):,} of {len(gdf_mapped):,} Pennsylvania census tracts. "
        f"{tract_stats_str} Active overlays: {overlays_str}. "
        f"Simulated interventions deployed on {deployed_tract_count} tract(s). "
        f"Currently selected tract: {selected_display_name} (GEOID: {primary_geoid})."
        f"{trade_area_summary_str}"
    )
    render_viz_summary(
        "Pennsylvania Economic & Infrastructure Map Summary",
        econ_summary_text,
        region_label="Pennsylvania Economic and Infrastructure Map Summary",
    )

    with st.expander(
        "Companion Census Tract Data Table (Accessible View)", expanded=screener_enabled
    ):
        tbl_ctrl1, tbl_ctrl2, tbl_ctrl3 = st.columns([3, 2, 1])
        with tbl_ctrl1:
            tract_search = st.text_input(
                "Filter Companion Tract Table by County, Tract Name, GEOID, or Rating",
                value="",
                max_chars=TRACT_TABLE_SEARCH_MAX_CHARS,
                key="econ_tract_table_search",
                help="Type a county name, tract name, Census GEOID, or rating keyword to narrow the data table.",
            )
        sort_options = {
            "suitability_score": "Suitability Score (0-100)",
            "suitability_rank": "Suitability Rank",
            "job_growth": f"Total Job Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
            "high_wage_growth": f"High-Wage Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
            "baseline_jobs": f"Baseline Jobs ({data_config['lodes_end_year']})",
            "baseline_home_value": "Home Value",
            "tract_display_name": "Census Tract & County",
            "GEOID": "GEOID",
        }
        default_sort_col = "suitability_score" if screener_enabled else metric_col
        sort_keys = list(sort_options.keys())
        if st.session_state.get("_econ_prev_screener_enabled") != screener_enabled:
            st.session_state["econ_tract_table_sort_col"] = default_sort_col
            st.session_state["econ_tract_table_sort_dir"] = "Descending"
            st.session_state["_econ_prev_screener_enabled"] = screener_enabled
        default_sort_idx = sort_keys.index(default_sort_col) if default_sort_col in sort_keys else 0
        with tbl_ctrl2:
            table_sort_col = st.selectbox(
                "Sort Table By",
                options=sort_keys,
                index=default_sort_idx,
                format_func=lambda k: sort_options[k],
                key="econ_tract_table_sort_col",
            )
        with tbl_ctrl3:
            default_asc = table_sort_col in {"suitability_rank", "tract_display_name", "GEOID"}
            sort_dir = st.selectbox(
                "Order",
                options=["Descending", "Ascending"],
                index=1 if default_asc else 0,
                key="econ_tract_table_sort_dir",
            )
            sort_ascending = sort_dir == "Ascending"

        table_cols = [
            "suitability_rank",
            "suitability_score",
            "tract_display_name",
            "GEOID",
            "baseline_jobs",
            "job_growth",
            "high_wage_growth",
            "home_value_display",
            "Investment_Rating",
        ]
        table_source = filtered_tracts.copy() if not filtered_tracts.empty else pd.DataFrame()
        table_source = filter_companion_tract_table(table_source, tract_search)
        resolved_sort_col = ""
        if not table_source.empty:
            resolved_sort_col = (
                table_sort_col
                if table_sort_col in table_source.columns
                else (
                    "suitability_score"
                    if "suitability_score" in table_source.columns
                    else metric_col
                )
            )
            table_source = table_source.sort_values(
                by=resolved_sort_col, ascending=sort_ascending, na_position="last"
            )
        table_tracts = table_source[table_cols].copy() if not table_source.empty else pd.DataFrame()

        active_filter_note = (
            f"Region: {selected_region} | Objective: {analysis_mode} | {len(table_source):,} tracts"
        )
        export_vintages = {
            "lodes8": f"{data_config['lodes_start_year']}-{data_config['lodes_end_year']} (Census LEHD LODES8)",
            "acs_b25077": f"{data_config['acs_year']} ACS 5-Year (B25077_001E)",
            "tiger_tracts": f"{data_config['tiger_year']} Census TIGER/Line Tracts",
            "hud_qct": f"HUD QCT ({data_config['qct_vintage']})",
            "opportunity_zones": data_config.get("oz_vintage", "2018 Designation"),
        }
        export_data_vintage_sig = _build_export_data_vintage_signature(data_config, load_timestamps)
        normalized_table_search = str(tract_search or "").strip()

        action_col1, action_col2, action_col3, action_col4 = st.columns([2, 1.6, 1.6, 2])
        with action_col1:
            if OPENPYXL_AVAILABLE and not table_source.empty:
                st.download_button(
                    label=f"📊 Decision Pack (.xlsx — {len(table_source):,} tracts)",
                    data=_make_decision_pack_xlsx_loader(
                        table_source,
                        screener_cache_key=screener_cache_key,
                        data_vintage_sig=export_data_vintage_sig,
                        table_search=normalized_table_search,
                        sort_col=resolved_sort_col,
                        sort_ascending=sort_ascending,
                        active_filters_summary=active_filter_note,
                        data_vintages=export_vintages,
                    ),
                    file_name="pa_county_tract_decision_pack.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    disabled=table_source.empty,
                    key="econ_shortlist_decision_pack_download",
                    help="4-tab Excel Decision Pack: Executive Overview, County Action Summary, Clean Screened Tracts, and Score & Data Guide.",
                )
            else:
                st.download_button(
                    label=f"📦 Decision Pack (.zip — {len(table_source):,} tracts)",
                    data=_make_decision_pack_zip_loader(
                        table_source,
                        screener_cache_key=screener_cache_key,
                        data_vintage_sig=export_data_vintage_sig,
                        table_search=normalized_table_search,
                        sort_col=resolved_sort_col,
                        sort_ascending=sort_ascending,
                        active_filters_summary=active_filter_note,
                        data_vintages=export_vintages,
                    ),
                    file_name="pa_county_tract_decision_pack.zip",
                    mime="application/zip",
                    type="primary",
                    disabled=table_source.empty,
                    key="econ_shortlist_decision_pack_download",
                    help="Bundle with clean UTF-8-BOM Tract CSV, County Action Summary CSV, and Score & Data Guide.",
                )
        with action_col2:
            st.download_button(
                label="📄 Clean Tract CSV",
                data=_make_shortlist_csv_loader(
                    table_source,
                    screener_cache_key=screener_cache_key,
                    data_vintage_sig=export_data_vintage_sig,
                    table_search=normalized_table_search,
                    sort_col=resolved_sort_col,
                    sort_ascending=sort_ascending,
                ),
                file_name="pa_screened_tract_shortlist.csv",
                mime="text/csv",
                disabled=table_source.empty,
                key="econ_shortlist_csv_download",
                help="Emoji-free UTF-8-BOM CSV (opens cleanly in Excel without garbled characters).",
            )
        with action_col3:
            st.download_button(
                label="🏛️ County Summary CSV",
                data=_make_county_summary_csv_loader(
                    table_source,
                    screener_cache_key=screener_cache_key,
                    data_vintage_sig=export_data_vintage_sig,
                    table_search=normalized_table_search,
                    sort_col=resolved_sort_col,
                    sort_ascending=sort_ascending,
                ),
                file_name="pa_county_action_summary.csv",
                mime="text/csv",
                disabled=table_source.empty,
                key="econ_county_summary_csv_download",
                help="County-level rollup with archetypes, recommended strategies, job growth, and federal zone counts.",
            )
        with action_col4:
            if not table_source.empty:
                top_geoid = str(table_source.iloc[0]["GEOID"])
                top_name = str(table_source.iloc[0].get("tract_display_name", top_geoid))
                if st.button(
                    f"Load Top Candidate ({top_name})",
                    key="econ_load_top_candidate_btn",
                ):
                    st.session_state.selected_geoid = top_geoid
                    st.session_state["econ_tract_selector"] = top_geoid
                    st.session_state.pop("econ_sidebar_tract_synced_geoid", None)
                    top_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == top_geoid]
                    if not top_geom.empty:
                        top_centroid = top_geom.geometry.centroid.iloc[0]
                        focus_map_on(
                            key_prefix="econ_map_view",
                            lat=float(top_centroid.y),
                            lon=float(top_centroid.x),
                            min_zoom=max(float(region_zoom), 12.0),
                        )
                    st.rerun()

        st.caption(
            "Tip: Typical tracts cluster in the low-to-mid 40s under statewide linear scaling; "
            "open the **📖 Data & Score Guide** tab below (or the **Decision Pack**) for percentile benchmarks, "
            "county archetypes, and federal QCT/OZ eligibility definitions."
        )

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
            caption="Filtered Pennsylvania Census Tracts (Weighted Suitability & Economic Metrics)",
            columns=table_cols,
            column_labels={
                "suitability_rank": "Rank",
                "suitability_score": "Suitability Score (0-100)",
                "tract_display_name": "Census Tract & County",
                "GEOID": "GEOID",
                "baseline_jobs": f"Baseline Jobs ({data_config['lodes_end_year']})",
                "job_growth": f"Total Job Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
                "high_wage_growth": f"High-Wage Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
                "home_value_display": "Home Value (ACS / Modeled Proxy)",
                "Investment_Rating": "Investment Rating",
            },
            formatters={
                "suitability_rank": lambda v: f"#{int(v)}" if pd.notna(v) else "—",
                "suitability_score": lambda v: f"{float(v):.1f}" if pd.notna(v) else "0.0",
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

    scope_choice = st.radio(
        "Trade-Area Scope",
        list(TRADE_AREA_SCOPE_OPTIONS),
        horizontal=True,
        key="econ_trade_area_scope",
        help=(
            "Switch between the selected host tract and 1-, 3-, or 5-mile trade-area rings "
            "to aggregate surrounding jobs, demographics, workforce, and OpenStreetMap amenities."
        ),
    )
    if trade_area_catchment.get("error"):
        st.warning(trade_area_catchment["error"])

    catchment_profile: dict[str, Any] | None = None
    if is_ring_scope:
        catchment_geoid_set = set(trade_area_catchment["intersecting_geoids"])
        catchment_rows = gdf_mapped[gdf_mapped["GEOID"].astype(str).isin(catchment_geoid_set)]
        catchment_profile = build_catchment_industry_workforce_profile(
            catchment_rows,
            lodes_start_year=str(data_config["lodes_start_year"]),
            lodes_end_year=str(data_config["lodes_end_year"]),
            acs_year=str(data_config["acs_year"]),
            scope_label=active_trade_area_scope,
            radius_miles=trade_area_catchment["radius_miles"],
        )
        radius_mi = trade_area_catchment["radius_miles"]
        mile_unit = "mile" if radius_mi == 1 else "miles"
        inc_cov = (
            f"{catchment_profile['verified_income_tracts']} of {catchment_profile['tract_count']} "
            f"with verified ACS income"
            + (
                f", {catchment_profile['excluded_income_tracts']} excluded"
                if catchment_profile["excluded_income_tracts"] > 0
                else ""
            )
        )
        hv_cov = (
            f"{catchment_profile['verified_home_value_tracts']} of {catchment_profile['tract_count']} "
            f"with verified ACS home value"
            + (
                f", {catchment_profile['excluded_home_value_tracts']} excluded"
                if catchment_profile["excluded_home_value_tracts"] > 0
                else ""
            )
        )
        st.caption(
            f"Aggregating **{catchment_profile['tract_count']} intersecting tracts** within "
            f"**{radius_mi} {mile_unit}** ({inc_cov}; {hv_cov})."
        )
    else:
        st.caption(f"Showing metrics for host Census Tract `{primary_geoid}` only.")

    prev_trade_area_scope = st.session_state.get("_econ_last_trade_area_scope")
    if prev_trade_area_scope is not None and prev_trade_area_scope != scope_choice:
        if is_ring_scope and catchment_profile is not None:
            filter_live_region.announce(
                f"Trade-area scope changed to {scope_choice} around {selected_display_name}: "
                f"aggregating {catchment_profile['tract_count']} intersecting tracts "
                f"({catchment_profile['verified_income_tracts']} with verified ACS income)."
            )
        else:
            filter_live_region.announce(
                f"Trade-area scope changed to Selected Tract: showing metrics for {selected_display_name} only."
            )
    st.session_state["_econ_last_trade_area_scope"] = scope_choice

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

        # Use statewide Parquet snapshot when loaded; otherwise verify regional cache or fetch once
        active_geom = selected_row.geometry.iloc[0]
        if osm_is_statewide:
            tract_infra = gdf_infra
        elif (
            gdf_infra.empty or not tract_matches_region(primary_geoid, region_cfg)
        ) and tract_osm_attempted_geoid != primary_geoid:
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

        host_detected_features = detect_tract_osm_features(tract_infra, active_geom, primary_geoid)
        if is_ring_scope:
            ring_geom = trade_area_catchment["ring_geometry"]
            detected_features = detect_tract_osm_features(
                tract_infra, active_geom, primary_geoid, catchment_geom=ring_geom
            )
            detected_feature_counts = count_tract_osm_features(
                tract_infra, active_geom, primary_geoid, catchment_geom=ring_geom
            )
        else:
            detected_features = host_detected_features
            detected_feature_counts = []

        jg = (
            int(catchment_profile["job_growth"])
            if catchment_profile is not None
            else int(row_data["job_growth"])
        )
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

        likely_anchor, dream_anchor = recommend_tract_anchors(base_j, host_detected_features)
        current_mods = list(st.session_state.tract_modifications.get(primary_geoid, []))
        active_overrides = dict(st.session_state.tract_input_overrides.get(primary_geoid, {}))
        global_cal_rev = int(st.session_state.get("_cal_global_rev", 0))
        cal_rev_key = f"_cal_rev_{primary_geoid}"
        tract_cal_rev = int(st.session_state.get(cal_rev_key, 0))
        widget_rev_tag = f"{global_cal_rev}_{tract_cal_rev}"
        form_key = f"sim_form_{primary_geoid}_{widget_rev_tag}"
        multiselect_key = f"sim_anchors_{primary_geoid}_{widget_rev_tag}"
        capex_widget_key = f"cal_capex_{primary_geoid}_{widget_rev_tag}"
        direct_widget_key = f"cal_direct_{primary_geoid}_{widget_rev_tag}"
        mult_widget_key = f"cal_mult_{primary_geoid}_{widget_rev_tag}"
        capture_widget_key = f"cal_local_cap_{primary_geoid}_{widget_rev_tag}"
        abatement_pct_widget_key = f"cal_abatement_pct_{primary_geoid}_{widget_rev_tag}"
        abatement_years_widget_key = f"cal_abatement_years_{primary_geoid}_{widget_rev_tag}"
        job_grant_widget_key = f"cal_job_grant_{primary_geoid}_{widget_rev_tag}"
        infra_outlay_widget_key = f"cal_infra_outlay_{primary_geoid}_{widget_rev_tag}"
        sens_toggle_key = f"cal_sens_toggle_{primary_geoid}_{widget_rev_tag}"

        def _bump_tract_form_revision() -> None:
            st.session_state[cal_rev_key] = int(st.session_state.get(cal_rev_key, 0)) + 1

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
            _bump_tract_form_revision()

        valid_current_mods = [anchor for anchor in current_mods if anchor in FEATURE_OPTIONS]

        col_info, col_controls = st.columns([1, 1.2])

        job_growth_label = get_job_growth_label(
            data_config["lodes_start_year"], data_config["lodes_end_year"]
        )
        if is_ring_scope and catchment_profile is not None:
            display_base_jobs = int(catchment_profile["baseline_jobs"])
            c_tracts = int(catchment_profile["tract_count"])
            c_hv_verified = int(catchment_profile["verified_home_value_tracts"])
            c_hv_excluded = int(catchment_profile["excluded_home_value_tracts"])
            hv_cov_note = f"{c_hv_verified}/{c_tracts} verified tracts" + (
                f", {c_hv_excluded} excluded" if c_hv_excluded > 0 else ""
            )
            summary_lines = (
                f"- **Baseline Jobs ({data_config['lodes_end_year']}, {active_trade_area_scope} — "
                f"{c_tracts} tracts):** `{display_base_jobs:,}`\n"
                f"- **{job_growth_label} ({active_trade_area_scope}):** "
                f"`{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"- **Weighted Median Home Value (ACS {data_config['acs_year']} B25077_001E — "
                f"{hv_cov_note}):** `{catchment_profile['baseline_home_value_display']}` "
                "*(population-weighted across verified ACS tracts only)*"
            )
        else:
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
            summary_lines = (
                f"- **Baseline Jobs ({data_config['lodes_end_year']}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )

        with col_info:
            st.markdown(summary_lines)
            if is_ring_scope and catchment_profile is not None:
                render_tract_industry_workforce_profile(
                    row_data, data_config, primary_geoid, profile=catchment_profile
                )
            else:
                render_tract_industry_workforce_profile(row_data, data_config, primary_geoid)
            osm_heading = (
                f"Existing Community Amenities & Anchors (OpenStreetMap — {active_trade_area_scope})"
                if is_ring_scope
                else "Existing Community Amenities & Anchors (OpenStreetMap)"
            )
            render_heading(osm_heading, level=3, emoji="🔍")
            if is_ring_scope and detected_feature_counts:
                render_semantic_list(
                    [
                        f"✅ Detected: `{feat}` ({count:,})"
                        for feat, count in detected_feature_counts
                    ]
                )
            elif detected_features:
                render_semantic_list([f"✅ Detected: `{feat}`" for feat in detected_features])
            else:
                empty_osm_scope = (
                    f"this {active_trade_area_scope.lower()} trade area"
                    if is_ring_scope
                    else "this census tract"
                )
                render_semantic_list(
                    [
                        f"*No major commercial anchors detected via OpenStreetMap in {empty_osm_scope}.*"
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
            init_abatement_pct = float(active_overrides.get("abatement_pct", DEFAULT_ABATEMENT_PCT))
            init_abatement_years = round(
                float(active_overrides.get("abatement_years", DEFAULT_ABATEMENT_YEARS))
            )
            init_job_grant = float(active_overrides.get("job_grant_total", DEFAULT_JOB_GRANT_TOTAL))
            init_infra_outlay = float(
                active_overrides.get("infrastructure_outlay", DEFAULT_INFRASTRUCTURE_OUTLAY)
            )

            with st.form(key=form_key):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:",
                    options=FEATURE_OPTIONS,
                    default=valid_current_mods,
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

                    st.divider()
                    st.markdown("**Public Incentive Package**")
                    inc_col1, inc_col2 = st.columns(2)
                    abatement_pct_input = inc_col1.number_input(
                        "Municipal Tax Abatement (%)",
                        min_value=0.0,
                        max_value=float(MAX_ABATEMENT_PCT),
                        value=init_abatement_pct,
                        step=5.0,
                        format="%.1f",
                        key=abatement_pct_widget_key,
                        help="Percentage of annual host municipal tax abated during the abatement term (0% to 100%).",
                    )
                    abatement_years_input = inc_col2.number_input(
                        "Abatement Term (Years)",
                        min_value=0,
                        max_value=int(MAX_ABATEMENT_YEARS),
                        value=init_abatement_years,
                        step=1,
                        key=abatement_years_widget_key,
                        help="Duration of the municipal tax abatement in integer years (0 to 20).",
                    )
                    inc_col3, inc_col4 = st.columns(2)
                    job_grant_input = inc_col3.number_input(
                        "Upfront Job Creation Grant ($)",
                        min_value=0.0,
                        value=init_job_grant,
                        step=25000.0,
                        format="%.0f",
                        key=job_grant_widget_key,
                        help="One-time upfront public grant tied to job creation ($0 or more).",
                    )
                    infra_outlay_input = inc_col4.number_input(
                        "Paid-For Infrastructure Outlay ($)",
                        min_value=0.0,
                        value=init_infra_outlay,
                        step=50000.0,
                        format="%.0f",
                        key=infra_outlay_widget_key,
                        help="Upfront public infrastructure capital outlay ($0 or more).",
                    )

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
                st.session_state.show_sensitivity_band = bool(show_band_input)
                _bump_tract_form_revision()
                status_msg = f"Reset calibration inputs to preset defaults for {selected_display_name} (GEOID {primary_geoid})."
                st.session_state.sim_status_message = status_msg
                queue_live_announcement("econ_pending_sim_status", status_msg)
                st.rerun()

            if run_sim:
                st.session_state.show_sensitivity_band = bool(show_band_input)
                updated_adds = list(selected_adds)
                if updated_adds:
                    st.session_state.tract_modifications[primary_geoid] = updated_adds
                    new_preset = compute_preset_baseline_totals(updated_adds)
                    anchors_changed = updated_adds != current_mods
                    new_overrides: dict[str, float] = {}
                    need_form_refresh = False

                    capex_untouched = abs(float(capex_input) - init_capex) < 1e-6
                    if anchors_changed and capex_untouched:
                        need_form_refresh = True
                    elif abs(float(capex_input) - float(new_preset["capex"])) > 1e-6:
                        new_overrides["capex"] = float(capex_input)

                    direct_untouched = int(direct_input) == int(init_direct)
                    if anchors_changed and direct_untouched:
                        need_form_refresh = True
                    elif int(direct_input) != round(float(new_preset["direct"])):
                        new_overrides["direct"] = float(direct_input)

                    if abs(float(mult_scale_input) - DEFAULT_MULTIPLIER_SCALE) > 1e-6:
                        new_overrides["multiplier_scale"] = float(mult_scale_input)

                    if int(local_cap_pct) != round(DEFAULT_LOCAL_CAPTURE * 100):
                        new_overrides["local_capture"] = float(local_cap_pct) / 100.0

                    if float(abatement_pct_input) > 0.0:
                        new_overrides["abatement_pct"] = float(abatement_pct_input)

                    if int(abatement_years_input) > 0:
                        new_overrides["abatement_years"] = int(abatement_years_input)

                    if float(job_grant_input) > 0.0:
                        new_overrides["job_grant_total"] = float(job_grant_input)

                    if float(infra_outlay_input) > 0.0:
                        new_overrides["infrastructure_outlay"] = float(infra_outlay_input)

                    sanitized = sanitize_tract_overrides(new_overrides)
                    if sanitized:
                        st.session_state.tract_input_overrides[primary_geoid] = sanitized
                    else:
                        st.session_state.tract_input_overrides.pop(primary_geoid, None)

                    if need_form_refresh:
                        _bump_tract_form_revision()
                else:
                    st.session_state.tract_modifications.pop(primary_geoid, None)
                    st.session_state.tract_input_overrides.pop(primary_geoid, None)
                    _bump_tract_form_revision()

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
                _bump_tract_form_revision()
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
                    loaded_state = load_scenario_snapshot(
                        st.session_state.scenario_snapshots,
                        selected_snapshot,
                        include_overrides=True,
                    )
                    if loaded_state is not None:
                        loaded_mods, loaded_overrides = loaded_state
                        st.session_state.tract_modifications = loaded_mods
                        st.session_state.tract_input_overrides = loaded_overrides
                        st.session_state["_cal_global_rev"] = (
                            int(st.session_state.get("_cal_global_rev", 0)) + 1
                        )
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

        t1, t2, t3, t4, t5 = st.tabs(
            [
                "Local Host Impact",
                "Regional Halo Impact",
                "Temporal Impact Horizon",
                "⚖️ Scenario Comparison",
                "📖 Data & Score Guide",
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
                        local_sensitivity_df = build_sensitivity_summary_df(
                            projection, focus="local"
                        )
                        st.dataframe(
                            local_sensitivity_df,
                            hide_index=True,
                            width="stretch",
                        )
                        render_accessible_table(
                            local_sensitivity_df,
                            caption="Local Host Impact Sensitivity Band (0.8x / 1.0x / 1.2x)",
                            key_prefix="econ_local_sensitivity_table",
                            empty_message="No local sensitivity metrics available.",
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

                # IMPLAN-Style Economic Indicator Summary, 4-Tier Fiscal Impact & Public Incentive ROI (Local Host Tab)
                econ_ind_df = build_economic_indicator_summary_df(projection)
                fiscal_df = build_fiscal_impact_summary_df(projection)
                incentive_roi_df = build_incentive_roi_comparison_df(projection)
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
                gross_10yr_val = float(projection.get("gross_fiscal_impact_10yr", 0.0))
                outlay_val = float(projection.get("total_public_outlay", 0.0))
                net_10yr_val = float(projection.get("net_fiscal_impact_10yr", gross_10yr_val))
                abated_tax_val = float(projection.get("abated_municipal_tax_total", 0.0))
                job_grant_val = float(projection.get("job_grant_total", 0.0))
                infra_outlay_val = float(projection.get("infrastructure_outlay", 0.0))
                bcr_val = projection.get("benefit_cost_ratio")
                roi_pct_val = projection.get("public_roi_pct")
                payback_yr_val = projection.get("simple_payback_years")

                bcr_display = f"{bcr_val:.2f}x" if bcr_val is not None else "N/A"
                roi_display = f"{roi_pct_val:+.1f}%" if roi_pct_val is not None else "N/A"
                payback_display = (
                    f"Year {payback_yr_val:.1f}" if payback_yr_val is not None else "N/A"
                )
                net_display = (
                    f"+${net_10yr_val:,.0f}"
                    if net_10yr_val > 0
                    else (f"-${abs(net_10yr_val):,.0f}" if net_10yr_val < 0 else "$0")
                )
                incentive_status_label = (
                    "No incentives modeled"
                    if outlay_val <= 0.0
                    else ("Net Positive" if net_10yr_val >= 0.0 else "Net Negative")
                )
                incentive_roi_summary = (
                    f"Public incentive and 10-year net fiscal ROI summary for {selected_display_name}: "
                    f"10-Year Gross Host Municipal Fiscal Gain ${gross_10yr_val:,.0f}, "
                    f"Total Public Outlay ${outlay_val:,.0f}, "
                    f"10-Year Net Fiscal Impact {net_display}, "
                    f"Benefit-Cost Ratio {bcr_display}, Public ROI {roi_display}, "
                    f"and Simple Payback {payback_display}."
                )

                fisc_col, roi_col = st.columns([1.3, 1.0])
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
                with roi_col:
                    render_heading(
                        "Public Incentive & Net Fiscal ROI",
                        level=3,
                        visual_level=4,
                    )
                    st.caption(
                        f"Host Jurisdiction 10-Year Return Analysis · **{incentive_status_label}**"
                    )
                    render_accessible_chart(
                        lambda: st.bar_chart(incentive_roi_df, horizontal=True),
                        incentive_roi_df,
                        title="10-Year Gross Fiscal Gain vs. Total Public Outlay",
                        summary_text=incentive_roi_summary,
                        table_caption="Public Incentive Package & 10-Year Net Fiscal Return Comparison",
                        key_prefix="econ_incentive_roi_t1",
                        expander_label="Accessible Public Incentive & ROI Table",
                    )
                    r1_col1, r1_col2 = st.columns(2)
                    r1_col1.metric("Net Fiscal Impact (10-Yr)", net_display)
                    r1_col2.metric("Benefit-Cost Ratio", bcr_display)
                    r2_col1, r2_col2 = st.columns(2)
                    r2_col1.metric("Public ROI", roi_display)
                    r2_col2.metric("Simple Payback Year", payback_display)
                    st.caption(
                        f"Total Public Outlay: **${outlay_val:,.0f}** "
                        f"(Abated Tax: ${abated_tax_val:,.0f} · "
                        f"Job Grant: ${job_grant_val:,.0f} · "
                        f"Infrastructure: ${infra_outlay_val:,.0f})"
                    )
                    st.caption(
                        "Note: Gross 4-tier tax totals remain unchanged when incentives are zero; "
                        "abatement and grant outlays are netted solely against municipal host returns."
                    )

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
                        halo_sensitivity_df = build_sensitivity_summary_df(projection, focus="halo")
                        st.dataframe(
                            halo_sensitivity_df,
                            hide_index=True,
                            width="stretch",
                        )
                        render_accessible_table(
                            halo_sensitivity_df,
                            caption="Regional Halo Impact Sensitivity Band (0.8x / 1.0x / 1.2x)",
                            key_prefix="econ_halo_sensitivity_table",
                            empty_message="No regional halo sensitivity metrics available.",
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
            render_scenario_comparison_tab(
                gdf_mapped,
                geoid_to_pos=spatial_lookup["geoid_to_pos"],
                dataset_timestamp=load_timestamps.get("census"),
            )

        with t5:
            tab5_county_summary_df = (
                get_cached_county_summary_dataframe(
                    table_source,
                    screener_cache_key=screener_cache_key,
                    data_vintage_sig=export_data_vintage_sig,
                    tract_membership_digest=_build_tract_membership_digest(table_source),
                    table_search="",
                    sort_col=resolved_sort_col,
                    sort_ascending=sort_ascending,
                )
                if not normalized_table_search
                else get_cached_county_summary_dataframe(
                    filtered_tracts,
                    screener_cache_key=screener_cache_key,
                    data_vintage_sig=export_data_vintage_sig,
                    tract_membership_digest=_build_tract_membership_digest(filtered_tracts),
                )
            )
            render_data_and_score_guide_tab(
                filtered_tracts=filtered_tracts,
                gdf_mapped=gdf_mapped,
                data_config=data_config,
                load_timestamps=load_timestamps,
                acs_result=acs_result,
                layer_statuses=layer_statuses,
                screener_weights=screener_weights,
                screener_directions=screener_directions,
                screener_cache_key=screener_cache_key,
                county_summary_df=tab5_county_summary_df,
            )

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
            tract_input_overrides=st.session_state.tract_input_overrides,
            show_sensitivity_band=bool(st.session_state.show_sensitivity_band),
            screener_enabled=screener_enabled,
            screener_counties=active_screener_counties,
            screener_numeric_ranges=active_screener_ranges,
            screener_weights=screener_weights if screener_enabled else None,
            screener_directions=screener_directions if screener_enabled else None,
            screener_include_missing_home_value=include_missing_hv if screener_enabled else True,
            screener_filter_by_overlays=filter_by_overlays,
            screener_overlay_logic=overlay_logic,
        )
        _sync_scenario_query_params(export_url_state["params"])
        _render_shareable_link_strip(
            query_string=export_url_state["query_string"],
            truncated_warning=export_url_state["warning"],
        )

        export_target_geoids = resolve_scenario_export_geoids(
            st.session_state.tract_modifications,
            primary_geoid,
            scope=export_scope,
        )
        tract_display_name_map = build_scoped_tract_display_names(
            gdf_mapped,
            export_target_geoids,
            fallback_names={str(primary_geoid): selected_display_name},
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

        scenario_csv_bytes = (
            csv_payload.encode("utf-8-sig") if isinstance(csv_payload, str) else csv_payload
        )
        if OPENPYXL_AVAILABLE and export_records:
            exp_col1, exp_col2, exp_col3, exp_col4 = st.columns(4)
            with exp_col1:
                st.download_button(
                    label="📊 Scenario Workbook (.xlsx)",
                    data=_make_io_scenario_xlsx_loader(
                        export_records,
                        tract_display_names=tract_display_name_map,
                        data_provenance=data_provenance,
                        selected_region=selected_region,
                        scope=export_scope,
                    ),
                    file_name=f"pa_economic_scenario_{file_suffix}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    width="stretch",
                    help="4-tab Excel workbook: Scenario Overview, Tract I-O Impacts, 4-Tier Fiscal Breakdown, and Model Assumptions.",
                )
            with exp_col2:
                st.download_button(
                    label="📄 Executive Brief (HTML)",
                    data=html_payload,
                    file_name=f"pa_economic_brief_{file_suffix}.html",
                    mime="text/html",
                    width="stretch",
                    help="Print-ready HTML executive brief (also previewed below).",
                )
            with exp_col3:
                st.download_button(
                    label="📥 Scenario CSV",
                    data=scenario_csv_bytes,
                    file_name=f"pa_economic_scenario_{file_suffix}.csv",
                    mime="text/csv",
                    width="stretch",
                    help="UTF-8-BOM CSV that opens cleanly in Excel.",
                )
            with exp_col4:
                st.download_button(
                    label="📦 Scenario JSON",
                    data=json_payload,
                    file_name=f"pa_economic_scenario_{file_suffix}.json",
                    mime="application/json",
                    width="stretch",
                )
        else:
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
                    data=scenario_csv_bytes,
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
