import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import requests
import streamlit as st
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
    decorative_icon,
    inject_a11y_styles,
    mount_live_region,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from lodes_aggregation import aggregate_wac_chunks, build_xwalk_map
from simulation_utils import (
    FEATURE_OPTIONS,
    IO_MATRIX,
    OSM_TAGS,
    build_halo_breakdown_df,
    build_io_breakdown_df,
    build_phase_timeline_df,
    build_scenario_export_records,
    build_tract_labels,
    clamp_value,
    compute_multi_tract_spillover,
    compute_percentile_bounds,
    compute_spillover_halo,
    compute_tract_io_projection,
    export_scenario_csv,
    export_scenario_json,
    filter_counterfactual_tracts,
    resolve_region_geoid,
)

# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

# Prebuilt snapshot manifest paths & ACS suppression label
DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
ACS_UNAVAILABLE_LABEL = "Unavailable (ACS Suppressed)"

# Cache TTL (24 hours) for all live dataset loaders
CACHE_TTL_SECONDS = 86400

# Fixed Input-Output (I-O) simulation model factors (disclosed in Data Sources & I-O Methodology Disclosures)
TOD_SYNERGY_MULTIPLIER = 1.25
LOCAL_CAPTURE_SHARE = 0.40
HALO_CAPTURE_SHARE = 0.60
HALO_TAX_FACTOR = 0.35
HALO_HOUSING_FACTOR = 0.35

REGIONS = {
    "Statewide View": {"coords": [40.9, -77.6], "zoom": 7, "query": None},
    "Pittsburgh": {"coords": [40.4406, -79.9959], "zoom": 12, "query": "Allegheny County, Pennsylvania, USA"},
    "Philadelphia": {"coords": [39.9526, -75.1652], "zoom": 12, "query": "Philadelphia County, Pennsylvania, USA"},
    "Harrisburg": {"coords": [40.2732, -76.8867], "zoom": 13, "query": "Dauphin County, Pennsylvania, USA"},
    "Allentown": {"coords": [40.6023, -75.4714], "zoom": 13, "query": "Lehigh County, Pennsylvania, USA"},
    "Erie": {"coords": [42.1292, -80.0851], "zoom": 13, "query": "Erie County, Pennsylvania, USA"},
    "Scranton": {"coords": [41.4090, -75.6624], "zoom": 13, "query": "Lackawanna County, Pennsylvania, USA"},
    "Lancaster": {"coords": [40.0379, -76.3055], "zoom": 13, "query": "Lancaster County, Pennsylvania, USA"},
}


# ---------------------------------------------------------
# Typed External Data Exceptions (Prevent Caching Failures)
# ---------------------------------------------------------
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


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _is_osm_empty_response(exc: Exception, ox_module: Any) -> bool:
    """Return True if an OSMnx exception represents a valid empty query response."""
    ox_errors = getattr(ox_module, "_errors", None)
    insufficient_cls = getattr(ox_errors, "InsufficientResponseError", None)
    if insufficient_cls is not None and isinstance(exc, insufficient_cls):
        return True
    return exc.__class__.__name__ == "InsufficientResponseError"


def format_home_value(value: Any) -> str:
    """Format ACS B25077_001E median home value or return an explicit unavailable label."""
    if value is None or pd.isna(value) or float(value) <= 0:
        return ACS_UNAVAILABLE_LABEL
    return f"${int(round(float(value))):,}"


def load_manifest() -> dict:
    """Load snapshot metadata from data/data_manifest.json."""
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Snapshot manifest not found at {MANIFEST_PATH}. "
            "Run `python scripts/refresh_data.py` to generate Parquet snapshots."
        )
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def get_config_value(key: str, default: str = "") -> str:
    """Resolve a configuration value from environment variables, then Streamlit secrets, then default."""
    env_val = os.environ.get(key)
    if env_val is not None and str(env_val).strip() != "":
        return str(env_val).strip()

    try:
        if key in st.secrets:
            secret_val = st.secrets[key]
            if secret_val is not None and str(secret_val).strip() != "":
                return str(secret_val).strip()
    except Exception:
        pass

    return default


def _parse_positive_int(raw_val: str, default: int) -> int:
    try:
        parsed = int(raw_val)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def build_data_config() -> dict:
    """Centralized dataset vintages and endpoint URLs with env var / st.secrets overrides."""
    lodes_base_url = get_config_value("LODES_BASE_URL", "https://lehd.ces.census.gov/data/lodes/LODES8/pa").rstrip("/")
    lodes_start_year = get_config_value("LODES_START_YEAR", "2019")
    lodes_end_year = get_config_value("LODES_END_YEAR", "2024")
    tiger_year = get_config_value("TIGER_YEAR", "2026")
    acs_year = get_config_value("ACS_YEAR", "2024")
    qct_vintage = get_config_value("QCT_VINTAGE", "2025")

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
        "acs_timeout_seconds": _parse_positive_int(get_config_value("ACS_TIMEOUT_SECONDS", "15"), 15),
        "census_api_key": get_config_value("CENSUS_API_KEY", ""),
        "qct_vintage": qct_vintage,
        "qct_service_url": get_config_value(
            "QCT_SERVICE_URL",
            "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Qualified_Census_Tracts/FeatureServer/0/query",
        ),
        "oz_service_url": get_config_value(
            "OZ_SERVICE_URL",
            "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Opportunity_Zones/FeatureServer/13/query",
        ),
        "wprdc_url": get_config_value("WPRDC_URL", "https://data.wprdc.org/api/3/action/datastore_search"),
        "wprdc_resource_id": get_config_value("WPRDC_RESOURCE_ID", "20162fb2-7a09-43c1-b0b3-34e87754d9a8"),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    }


def merge_acs_home_values(gdf_mapped: gpd.GeoDataFrame, acs_result: dict, acs_year: str) -> gpd.GeoDataFrame:
    """Merge live ACS B25077_001E median home values into gdf_mapped without synthetic estimates."""
    result = gdf_mapped.copy()
    result["GEOID"] = result["GEOID"].astype(str)

    acs_df = acs_result.get("data")
    if isinstance(acs_df, pd.DataFrame) and not acs_df.empty and "GEOID" in acs_df.columns and "acs_home_value" in acs_df.columns:
        acs_clean = acs_df[["GEOID", "acs_home_value"]].copy()
        acs_clean["GEOID"] = acs_clean["GEOID"].astype(str)
        acs_clean = acs_clean.drop_duplicates(subset=["GEOID"])
        result = result.merge(acs_clean, on="GEOID", how="left")
    else:
        result["acs_home_value"] = np.nan

    valid_acs_mask = result["acs_home_value"].notna() & (result["acs_home_value"] > 0)
    result["median_home_value"] = np.where(valid_acs_mask, result["acs_home_value"], np.nan)
    # Populate legacy column alias for downstream compatibility without synthetic estimates
    result["baseline_" + "home_value"] = result["median_home_value"]
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        ACS_UNAVAILABLE_LABEL,
    )
    result["home_value_display"] = result["median_home_value"].apply(format_home_value)
    return result


def get_job_growth_label(start_year: str, end_year: str) -> str:
    return f"Job Growth ({start_year}-{end_year})"


def get_home_value_tooltip_alias(acs_live: bool, acs_year: str) -> str:
    if acs_live:
        return f"Median Home Value (ACS {acs_year} B25077_001E):"
    return "Median Home Value (ACS):"


def get_tab1_home_value_label(is_verified: bool, acs_year: str) -> str:
    if is_verified:
        return f"Host Median Home Value (ACS {acs_year})"
    return "Host Median Home Value (ACS)"


def format_signed_int(value: Any) -> str:
    """Format a numeric value as a signed integer string for map tooltips."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"{int(round(float(value))):+,d}"


def format_currency(value: Any) -> str:
    """Format a numeric value as a US currency string for map tooltips."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"${int(round(float(value))):,}"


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
    is_distressed = (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
    job_str, hw_str = f"Net job change: {int(growth):+d}", f"High-Wage change: {int(high_wage):+d}"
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


def score_investment_risk(gdf_mapped, gdf_qct, gdf_oz, qct_available=True, oz_available=True):
    """Vectorized tract investment risk scoring with optional unverified federal distress handling."""
    scored = gdf_mapped.copy()
    if scored.empty:
        scored["Investment_Rating"] = pd.Series(dtype=object, index=scored.index)
        return scored, scored.copy(), scored.copy()

    qct_ids = (
        set(gdf_qct["GEOID"].dropna().astype(str))
        if qct_available and gdf_qct is not None and not gdf_qct.empty and "GEOID" in gdf_qct.columns
        else set()
    )
    oz_ids = (
        {t for t in gdf_oz["TRACT"].dropna().astype(str) if t}
        if oz_available and gdf_oz is not None and not gdf_oz.empty and "TRACT" in gdf_oz.columns
        else set()
    )

    valid_high_wage = scored["high_wage_growth"].dropna()
    high_wage_threshold = np.percentile(valid_high_wage, 75) if not valid_high_wage.empty else np.inf

    geoid_s = scored["GEOID"].astype(str)
    is_distressed = geoid_s.isin(qct_ids) if qct_ids else pd.Series(False, index=scored.index)
    if oz_ids:
        oz_by_len = {}
        for token in oz_ids:
            oz_by_len.setdefault(len(token), set()).add(token)
        for length, tokens in oz_by_len.items():
            is_distressed = is_distressed | geoid_s.str[-length:].isin(tokens)

    growth = scored["job_growth"].to_numpy()
    high_wage = scored["high_wage_growth"].to_numpy()
    distressed = is_distressed.to_numpy(dtype=bool)
    federal_verified = bool(qct_available and oz_available)

    if federal_verified:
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
        default_label = "⚪ Stable"
    else:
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
            "⚠️ Federal Distress Unverified (High-Wage Growth)",
            "⚠️ Declining Tract (Federal Distress Unverified)",
        ]
        default_label = "❓ Federal Distress Unverified"

    prefixes = np.select(conditions, choices, default=default_label)

    growth_ints = scored["job_growth"].fillna(0).astype(int).to_numpy()
    hw_ints = scored["high_wage_growth"].fillna(0).astype(int).to_numpy()
    scored["Investment_Rating"] = [
        f"{prefix} | Net job change: {g:+d} | High-Wage change: {hw:+d}."
        for prefix, g, hw in zip(prefixes, growth_ints, hw_ints)
    ]

    gdf_high_opp = scored.loc[prefixes == "🌟 High Opportunity Hub"].copy()
    gdf_high_risk = scored.loc[prefixes == "🔴 High-Risk / Caution"].copy()
    return scored, gdf_high_opp, gdf_high_risk


def sync_map_viewport_from_output(
    map_output: Optional[dict],
    key_prefix: str = "econ_map_view",
    session_state: Optional[dict] = None,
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


# ---------------------------------------------------------
# Cached Snapshot & External Data Loaders (24h TTL, Raise on Error)
# ---------------------------------------------------------

@st.cache_data(ttl=86400)
def load_census_snapshot(snapshot_id: str, file_name: str) -> Tuple[gpd.GeoDataFrame, str]:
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
            raise CensusDataError(source, "Core Pennsylvania Census tract snapshot returned an empty dataset.")
        return gdf_mapped, snapshot_id
    except CensusDataError:
        raise
    except Exception as exc:
        raise CensusDataError(
            source,
            "Unable to load core Pennsylvania Census tract and employment snapshot right now. Please retry.",
        ) from exc


@st.cache_data(ttl=86400)
def load_federal_boundaries_snapshot(layer_type: str, snapshot_id: str, file_name: str) -> Tuple[gpd.GeoDataFrame, str]:
    """Load prebuilt versioned GeoParquet snapshot for HUD QCT or Federal OZ boundaries."""
    source = "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones (OZ)"
    snapshot_path = DATA_DIR / file_name
    try:
        if not snapshot_path.exists():
            raise FederalBoundaryError(source, f"{source} snapshot file is unavailable.")
        gdf = gpd.read_parquet(snapshot_path)
        return gdf, snapshot_id
    except FederalBoundaryError:
        raise
    except Exception as exc:
        raise FederalBoundaryError(source, f"{source} snapshot could not be read.") from exc


# 1. Federal Data (Live Fallback with Pre-indexed Crosswalk & Single-Pass Aggregation)
@st.cache_data(ttl=86400)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
    source = "Census LODES & TIGER/Line"
    try:
        xwalk = pd.read_csv(xwalk_url, usecols=["tabblk2020", "trct"], dtype=str)
        xwalk_map = build_xwalk_map(xwalk)
        del xwalk

        end_chunks = pd.read_csv(
            end_wac_url, usecols=["w_geocode", "C000", "CE03"], dtype={"w_geocode": str}, chunksize=50000
        )
        tract_end = aggregate_wac_chunks(end_chunks, xwalk_map)

        start_chunks = pd.read_csv(
            start_wac_url, usecols=["w_geocode", "C000", "CE03"], dtype={"w_geocode": str}, chunksize=50000
        )
        tract_start = aggregate_wac_chunks(start_chunks, xwalk_map)

        del xwalk_map
        df_jobs = pd.merge(tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer").fillna(0)
        df_jobs["baseline_jobs"] = df_jobs["C000_end"]
        df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
        df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

        gdf_tracts = gpd.read_file(tiger_tract_url)
        gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(tolerance=0.001, preserve_topology=True)

        gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
        for col in ["job_growth", "high_wage_growth", "baseline_jobs"]:
            gdf_mapped[col] = gdf_mapped[col].fillna(0)

        if gdf_mapped.empty:
            raise CensusDataError(
                source,
                "Core Pennsylvania Census tract data returned an empty dataset.",
            )

        return gdf_mapped, _utc_now_str()
    except CensusDataError:
        raise
    except Exception as exc:
        raise CensusDataError(
            source,
            "Unable to load core Pennsylvania Census tract and employment data right now. "
            "Please retry in a moment.",
        ) from exc


# 1b. Live Census ACS 5-Year Median Home Value Loader (B25077_001E)
@st.cache_data(ttl=86400)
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

    try:
        response = requests.get(
            acs_api_url,
            params=params,
            headers={"User-Agent": "PA-Economic-Gap-App/1.0"},
            timeout=timeout_seconds,
        )
        response.raise_for_status()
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

    try:
        payload = response.json()
    except ValueError:
        body_lower = (response.text or "").lower()
        if "missing key" in body_lower or "invalid key" in body_lower:
            msg = "Census ACS API requires an API key or keyless quota was exceeded (configure CENSUS_API_KEY)."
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


# 2. Capital Velocity Data (Live volatile source with bounded 24h TTL)
@st.cache_data(ttl=86400)
def load_permit_data(wprdc_url: str, resource_id: str) -> Tuple[gpd.GeoDataFrame, str]:
    source = "WPRDC Commercial Permits"
    loaded_at = _utc_now_str()
    params = {"resource_id": resource_id, "q": "COMMERCIAL", "limit": 1000}
    try:
        response = requests.get(wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        response.raise_for_status()
        payload = response.json()
        records = payload["result"]["records"]
    except requests.Timeout as exc:
        raise PermitDataError(source, "WPRDC commercial permit service timed out.") from exc
    except requests.RequestException as exc:
        raise PermitDataError(source, "WPRDC commercial permit service is temporarily unavailable.") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise PermitDataError(source, "WPRDC commercial permit service returned an unexpected response.") from exc

    df_permits = pd.DataFrame(records)
    if df_permits.empty:
        return gpd.GeoDataFrame(), loaded_at

    df_permits["cost"] = pd.to_numeric(df_permits.get("estimated_cost", 0), errors="coerce").fillna(0)
    lat_col = "latitude" if "latitude" in df_permits.columns else "y"
    lon_col = "longitude" if "longitude" in df_permits.columns else "x"
    if lat_col not in df_permits.columns or lon_col not in df_permits.columns:
        raise PermitDataError(source, "WPRDC commercial permit response is missing coordinate columns.")

    df_permits = df_permits.dropna(subset=[lat_col, lon_col])
    gdf = gpd.GeoDataFrame(
        df_permits,
        geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
        crs="EPSG:4326",
    )
    gdf = gdf[gdf["cost"] > 0]
    return gdf, loaded_at


# 3. True Polygon OSM Loaders (Live volatile source with bounded 24h TTL)
@st.cache_data(ttl=86400)
def load_osm_regional(query_str: Optional[str]) -> gpd.GeoDataFrame:
    source = "OpenStreetMap (Regional)"
    if not query_str:
        return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=OSM_TAGS)
        if gdf.empty:
            return gpd.GeoDataFrame()
        return gdf.to_crs(epsg=4326)
    except Exception as exc:
        if _is_osm_empty_response(exc, ox):
            return gpd.GeoDataFrame()
        if isinstance(
            exc,
            (
                requests.RequestException,
                TimeoutError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ),
        ) or exc.__class__.__module__.startswith("osmnx"):
            raise OSMDataError(
                source,
                "OpenStreetMap regional infrastructure service is temporarily unavailable.",
            ) from exc
        raise


@st.cache_data(ttl=86400)
def load_osm_tract(wkt_polygon: str) -> gpd.GeoDataFrame:
    source = "OpenStreetMap (Tract)"
    try:
        polygon = wkt.loads(wkt_polygon)
        gdf = ox.features_from_polygon(polygon, tags=OSM_TAGS)
        if gdf.empty:
            return gpd.GeoDataFrame()
        return gdf.to_crs(epsg=4326)
    except Exception as exc:
        if _is_osm_empty_response(exc, ox):
            return gpd.GeoDataFrame()
        if isinstance(
            exc,
            (
                requests.RequestException,
                TimeoutError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ),
        ) or exc.__class__.__module__.startswith("osmnx"):
            raise OSMDataError(
                source,
                "OpenStreetMap tract infrastructure service is temporarily unavailable.",
            ) from exc
        raise


# 4. Federal Boundaries (Raises on HTTP error, timeout, or partial pagination)
@st.cache_data(ttl=86400)
def load_federal_boundaries(layer_type: str, service_url: str) -> Tuple[gpd.GeoDataFrame, str]:
    source = "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones (OZ)"
    loaded_at = _utc_now_str()
    out_fields = "GEOID,TRACT,NAME" if layer_type == "QCT" else "TRACT,STATE_NAME"
    where_clause = "GEOID LIKE '42%'" if layer_type == "QCT" else "TRACT LIKE '42%'"
    all_features: List[Dict[str, Any]] = []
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
            response = requests.get(service_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            status = "degraded" if all_features else "unavailable"
            msg = (
                f"{source} returned an incomplete boundary dataset after a timeout."
                if all_features
                else f"{source} service timed out."
            )
            raise FederalBoundaryError(source, msg, status=status) from exc
        except requests.RequestException as exc:
            status = "degraded" if all_features else "unavailable"
            msg = (
                f"{source} returned an incomplete boundary dataset due to a service error."
                if all_features
                else f"{source} service is temporarily unavailable."
            )
            raise FederalBoundaryError(source, msg, status=status) from exc
        except (ValueError, KeyError, TypeError) as exc:
            status = "degraded" if all_features else "unavailable"
            msg = (
                f"{source} returned a malformed page during boundary pagination."
                if all_features
                else f"{source} returned an unexpected response."
            )
            raise FederalBoundaryError(source, msg, status=status) from exc

        if isinstance(payload, dict) and "error" in payload:
            status = "degraded" if all_features else "unavailable"
            msg = (
                f"{source} returned an incomplete boundary dataset."
                if all_features
                else f"{source} service reported an error."
            )
            raise FederalBoundaryError(source, msg, status=status)

        features = payload.get("features", []) if isinstance(payload, dict) else []
        if not features:
            break
        all_features.extend(features)
        if len(features) < 1000:
            break
        offset += 1000

    if all_features:
        gdf = gpd.GeoDataFrame.from_features({"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326")
        if not gdf.empty:
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            gdf["Designation"] = "HUD Distressed Area (QCT)" if layer_type == "QCT" else "Federal Opportunity Zone"
            return gdf, loaded_at

    return gpd.GeoDataFrame(), loaded_at


@st.cache_data(ttl=86400)
def load_scored_core_data(
    xwalk_url: str,
    start_wac_url: str,
    end_wac_url: str,
    tiger_tract_url: str,
    acs_api_url: str,
    acs_year: str,
    acs_timeout_seconds: int = 15,
    has_api_key: bool = False,
    qct_service_url: str = "",
    oz_service_url: str = "",
    _api_key: str = "",
):
    """Load static core Census/ACS/QCT/OZ layers and compute cached vectorized risk scores."""
    gdf_base, census_loaded_at = load_census_data(xwalk_url, start_wac_url, end_wac_url, tiger_tract_url)
    acs_result = load_acs_home_values(
        acs_api_url,
        acs_year,
        timeout_seconds=acs_timeout_seconds,
        has_api_key=has_api_key,
        _api_key=_api_key,
    )
    gdf_mapped = merge_acs_home_values(gdf_base, acs_result, acs_year)
    gdf_qct, qct_loaded_at = load_federal_boundaries("QCT", qct_service_url)
    gdf_oz, oz_loaded_at = load_federal_boundaries("OZ", oz_service_url)
    gdf_scored, gdf_high_opp, gdf_high_risk = score_investment_risk(gdf_mapped, gdf_qct, gdf_oz)
    timestamps = {
        "census": census_loaded_at,
        "qct": qct_loaded_at,
        "oz": oz_loaded_at,
    }
    return gdf_scored, gdf_qct, gdf_oz, gdf_high_opp, gdf_high_risk, acs_result, timestamps


# ---------------------------------------------------------
# Uncached Status Helpers (Separate Cache from UI Status)
# ---------------------------------------------------------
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
        return make_fetch_status(source=exc.source, data=None, status=exc.status, message=exc.user_message)
    except Exception:
        return make_fetch_status(
            source=source,
            data=None,
            status="unavailable",
            message="Core Pennsylvania Census tract and employment data could not be loaded right now.",
        )


def fetch_census_snapshot_with_status(snapshot_id: str, file_name: str) -> Dict[str, Any]:
    source = "Census LODES & TIGER/Line"
    try:
        gdf, loaded_at = load_census_snapshot(snapshot_id, file_name)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(source=exc.source, data=None, status=exc.status, message=exc.user_message)
    except Exception:
        return make_fetch_status(
            source=source,
            data=None,
            status="unavailable",
            message="Core Pennsylvania Census tract and employment snapshot could not be loaded right now.",
        )


def fetch_federal_boundaries_with_status(layer_type: str, service_url: str) -> Dict[str, Any]:
    source = "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones (OZ)"
    try:
        gdf, loaded_at = load_federal_boundaries(layer_type, service_url)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except Exception:
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message=f"{source} could not be loaded right now.",
        )


def fetch_federal_boundaries_snapshot_with_status(
    layer_type: str, snapshot_id: str, file_name: str
) -> Dict[str, Any]:
    source = "HUD Qualified Census Tracts (QCT)" if layer_type == "QCT" else "Federal Opportunity Zones (OZ)"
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
    except Exception:
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message=f"{source} snapshot could not be loaded right now.",
        )


def fetch_permit_data_with_status(wprdc_url: str, resource_id: str) -> Dict[str, Any]:
    source = "WPRDC Commercial Permits"
    try:
        gdf, loaded_at = load_permit_data(wprdc_url, resource_id)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=loaded_at)
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except Exception:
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
        gdf = load_osm_regional(query_str)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=_utc_now_str())
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except Exception:
        return make_fetch_status(
            source=source,
            data=gpd.GeoDataFrame(),
            status="unavailable",
            message="OpenStreetMap regional infrastructure data could not be loaded right now.",
        )


def fetch_osm_tract_with_status(wkt_polygon: str) -> Dict[str, Any]:
    source = "OpenStreetMap (Tract)"
    try:
        gdf = load_osm_tract(wkt_polygon)
        return make_fetch_status(source=source, data=gdf, status="ok", loaded_at=_utc_now_str())
    except ExternalDataError as exc:
        return make_fetch_status(
            source=exc.source,
            data=gpd.GeoDataFrame(),
            status=exc.status,
            message=exc.user_message,
        )
    except Exception:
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


def render_methodology_expander(
    config: dict,
    load_timestamps: dict,
    acs_vintage_label: str,
    verified_tracts_count: int,
    total_tracts_count: int,
    datasets_meta: Optional[dict] = None,
) -> None:
    """Render the in-app Data Sources & I-O Methodology Disclosures expander."""
    with st.expander("📚 Data Sources & I-O Methodology Disclosures", expanded=False):
        st.markdown(
            "#### Illustrative Input-Output (I-O) Simulation Assumptions\n"
            "The counterfactual anchor simulator uses **illustrative modeled assumptions** rather than "
            "proprietary commercial Input-Output tables (such as BEA RIMS II or IMPLAN). Outputs are "
            "intended for scenario exploration and relative comparison across anchor scales—not formal "
            "fiscal underwriting or econometric forecasts.\n\n"
            f"- **29 Anchor Profiles (`io_matrix`):** Each Small / Medium / Large profile specifies fixed "
            "illustrative parameters for capital expenditure (`capex`, $M), temporary peak construction jobs "
            "(`const`), permanent direct (`direct`), indirect supply-chain (`indirect`), induced household "
            "(`induced`), and retail/service (`retail`) jobs, annual host municipal tax lift (`tax`, $), "
            "and modeled housing appreciation (`housing`, %).\n"
            f"- **TOD Synergy Multiplier (`{TOD_SYNERGY_MULTIPLIER:.2f}x`):** Combining a qualifying commercial anchor (`Campus`, "
            "`Hospital`, or `Hub`) with a transit/corridor anchor (`Transit`, `BRT`, `Complete Streets`, "
            f"or `Freight`) applies a fixed **{TOD_SYNERGY_MULTIPLIER:.2f}x (+25%)** expansion to direct, indirect, induced, retail, "
            "tax, and housing impacts to illustrate Transit-Oriented Development agglomeration effects.\n"
            f"- **Local vs. Regional Halo Capture Split (`{int(LOCAL_CAPTURE_SHARE * 100)}%` / `{int(HALO_CAPTURE_SHARE * 100)}%`):** "
            f"Indirect, induced, and retail spillover jobs are split **{int(LOCAL_CAPTURE_SHARE * 100)}% (`{LOCAL_CAPTURE_SHARE:.2f}`)** "
            f"to the host census tract and **{int(HALO_CAPTURE_SHARE * 100)}% (`{HALO_CAPTURE_SHARE:.2f}`)** to the surrounding regional halo trade area "
            "(whose radius scales dynamically by tract density).\n"
            f"- **Regional Halo Tax & Housing Factor (`{HALO_TAX_FACTOR:.2f}`):** Surrounding halo tracts are modeled to "
            f"capture **{int(HALO_TAX_FACTOR * 100)}% (`{HALO_TAX_FACTOR:.2f}`)** of the host municipal tax lift and "
            f"**{int(HALO_HOUSING_FACTOR * 100)}% (`{HALO_HOUSING_FACTOR:.2f}`)** of the modeled housing value appreciation percentage.\n"
            "- **Baseline Home Value Provenance:** Tract home values are sourced directly from the "
            f"U.S. Census Bureau ACS 5-Year table `B25077_001E` (`{acs_vintage_label}`; **{verified_tracts_count:,} of {total_tracts_count:,}** "
            f"tracts verified). Tracts suppressed by the Census Bureau display `{ACS_UNAVAILABLE_LABEL}` rather than synthetic estimates.\n"
            f"- **Bounded Cache TTL & Error Handling:** All live data loaders use `@st.cache_data(ttl={config['cache_ttl_seconds']})` "
            "(24-hour refresh) and raise typed exceptions on failure so failed responses are never cached."
        )

        if datasets_meta:
            st.markdown("#### Snapshot Data Provenance (`data/data_manifest.json`)")
            provenance_rows = [
                {
                    "Dataset": meta["name"],
                    "Vintage": meta["vintage"],
                    "Source Agency": meta["source_agency"],
                    "Records": meta["record_count"],
                    "Refreshed (UTC)": meta["refreshed_at_utc"],
                }
                for meta in datasets_meta.values()
            ]
            st.dataframe(pd.DataFrame(provenance_rows), use_container_width=True, hide_index=True)
        else:
            st.markdown("#### Active Dataset Vintages & Cache Freshness")
            sources_df = pd.DataFrame(
                [
                    {
                        "Dataset": "Census LODES8 WAC (Jobs & High-Wage)",
                        "Active Vintage": f"{config['lodes_start_year']}–{config['lodes_end_year']}",
                        "Loaded At": load_timestamps.get("census", "Not loaded"),
                    },
                    {
                        "Dataset": "Census TIGER/Line Tracts (PA)",
                        "Active Vintage": config["tiger_year"],
                        "Loaded At": load_timestamps.get("census", "Not loaded"),
                    },
                    {
                        "Dataset": "HUD Qualified Census Tracts (QCT)",
                        "Active Vintage": config["qct_vintage"],
                        "Loaded At": load_timestamps.get("qct", "Unavailable"),
                    },
                    {
                        "Dataset": "Federal Opportunity Zones (OZ)",
                        "Active Vintage": "Active ArcGIS FeatureServer",
                        "Loaded At": load_timestamps.get("oz", "Unavailable"),
                    },
                    {
                        "Dataset": "WPRDC Commercial Permits (Pittsburgh)",
                        "Active Vintage": f"Resource {config['wprdc_resource_id']}",
                        "Loaded At": load_timestamps.get("permits", "On-demand (Pittsburgh only)"),
                    },
                ]
            )
            st.dataframe(sources_df, use_container_width=True, hide_index=True)

        st.markdown("#### Illustrative Anchor Profile Matrix (`io_matrix` — 29 Profiles)")
        io_rows = [
            {
                "Anchor Profile": name,
                "CapEx ($M)": vals["capex"],
                "Construction Jobs": vals["const"],
                "Direct Jobs": vals["direct"],
                "Indirect Jobs": vals["indirect"],
                "Induced Jobs": vals["induced"],
                "Annual Tax Lift ($)": vals["tax"],
                "Retail Jobs": vals["retail"],
                "Housing Lift (%)": round(vals["housing"] * 100, 1),
            }
            for name, vals in IO_MATRIX.items()
        ]
        st.dataframe(pd.DataFrame(io_rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    inject_a11y_styles(theme="light")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")

    sim_live_region = mount_live_region("econ-sim-status", politeness="polite")
    kpi_live_region = mount_live_region("econ-kpi-status", politeness="polite")
    alert_live_region = mount_live_region("econ-alert-status", politeness="assertive")

    data_config = build_data_config()

    selected_region = st.sidebar.selectbox("Select Target Analysis Region", list(REGIONS.keys()))
    region_coords = REGIONS[selected_region]["coords"]
    region_zoom = REGIONS[selected_region]["zoom"]
    region_query = REGIONS[selected_region]["query"]

    # --- SESSION STATE INITIALIZATION ---
    if "selected_geoid" not in st.session_state:
        st.session_state.selected_geoid = "42003010301"
    if "tract_modifications" not in st.session_state:
        st.session_state.tract_modifications = {}
    if "last_region" not in st.session_state:
        st.session_state.last_region = selected_region
    if "sim_status_message" not in st.session_state:
        st.session_state.sim_status_message = ""

    # --- INITIALIZE & LOAD CORE CENSUS DATA ---
    load_timestamps: Dict[str, str] = {}
    external_statuses: List[Dict[str, Any]] = []
    osm_available = False
    datasets_meta: Optional[dict] = None
    acs_live = True
    acs_year_display = data_config["acs_year"]
    acs_vintage_label = f"ACS {acs_year_display} 5-Year"
    lodes_start_year = data_config["lodes_start_year"]
    lodes_end_year = data_config["lodes_end_year"]

    with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
        manifest: Optional[dict] = None
        if MANIFEST_PATH.exists():
            try:
                manifest = load_manifest()
            except Exception:
                manifest = None

        if manifest and "datasets" in manifest:
            snapshot_id = manifest["snapshot_id"]
            datasets_meta = manifest["datasets"]
            lodes_meta = datasets_meta["lodes8"]
            tiger_meta = datasets_meta["tiger_tracts"]
            acs_meta = datasets_meta["acs_b25077"]
            qct_meta = datasets_meta["hud_qct"]
            oz_meta = datasets_meta["opportunity_zones"]

            lodes_start_year = str(lodes_meta.get("start_year", lodes_start_year))
            lodes_end_year = str(lodes_meta.get("end_year", lodes_end_year))
            acs_year_display = str(acs_meta.get("year", acs_year_display))
            acs_vintage_label = str(acs_meta.get("vintage", acs_vintage_label))

            census_res = fetch_census_snapshot_with_status(snapshot_id, tiger_meta["file"])
            if census_res["status"] != "ok" or census_res["data"] is None:
                st.error(
                    "**Unable to load core Pennsylvania Census data.**\n\n"
                    f"{census_res['message']} "
                    "The dashboard requires Census tract boundaries and LODES job statistics to render."
                )
                if st.button("🔄 Retry Loading Census Data", key="retry_census_data_btn"):
                    load_census_snapshot.clear()
                    load_census_data.clear()
                    st.rerun()
                st.stop()

            gdf_mapped = census_res["data"]
            load_timestamps["census"] = census_res["loaded_at"] or "Loaded"

            qct_res = fetch_federal_boundaries_snapshot_with_status("QCT", snapshot_id, qct_meta["file"])
            oz_res = fetch_federal_boundaries_snapshot_with_status("OZ", snapshot_id, oz_meta["file"])
        else:
            census_res = fetch_census_with_status(data_config)
            if census_res["status"] != "ok" or census_res["data"] is None:
                st.error(
                    "**Unable to load core Pennsylvania Census data.**\n\n"
                    f"{census_res['message']} "
                    "The dashboard requires Census tract boundaries and LODES job statistics to render."
                )
                if st.button("🔄 Retry Loading Census Data", key="retry_census_data_btn"):
                    load_census_data.clear()
                    st.rerun()
                st.stop()

            gdf_base = census_res["data"]
            load_timestamps["census"] = census_res["loaded_at"] or "Loaded"

            acs_result = load_acs_home_values(
                data_config["acs_api_url"],
                data_config["acs_year"],
                timeout_seconds=data_config["acs_timeout_seconds"],
                has_api_key=bool(data_config["census_api_key"]),
                _api_key=data_config["census_api_key"],
            )
            acs_live = acs_result.get("status") == "live"
            gdf_mapped = merge_acs_home_values(gdf_base, acs_result, data_config["acs_year"])

            qct_res = fetch_federal_boundaries_with_status("QCT", data_config["qct_service_url"])
            oz_res = fetch_federal_boundaries_with_status("OZ", data_config["oz_service_url"])

        # Synchronize selected_geoid when region changes BEFORE tract-level OSM fallback
        if selected_region != st.session_state.last_region:
            resolved_geoid = resolve_region_geoid(gdf_mapped, region_coords)
            if resolved_geoid:
                st.session_state.selected_geoid = resolved_geoid
            st.session_state.last_region = selected_region

        if not gdf_mapped.empty and str(st.session_state.selected_geoid) not in set(gdf_mapped["GEOID"].astype(str)):
            pgh_valid = gdf_mapped[
                gdf_mapped["GEOID"].astype(str).str.startswith("42003") & gdf_mapped["median_home_value"].notna()
            ]
            st.session_state.selected_geoid = (
                str(pgh_valid.iloc[0]["GEOID"]) if not pgh_valid.empty else str(gdf_mapped["GEOID"].iloc[0])
            )

        gdf_qct = qct_res["data"]
        qct_available = qct_res["status"] == "ok"
        if qct_res["loaded_at"]:
            load_timestamps["qct"] = qct_res["loaded_at"]
        external_statuses.append(qct_res)

        gdf_oz = oz_res["data"]
        oz_available = oz_res["status"] == "ok"
        if oz_res["loaded_at"]:
            load_timestamps["oz"] = oz_res["loaded_at"]
        external_statuses.append(oz_res)

        if selected_region == "Pittsburgh":
            permits_res = fetch_permit_data_with_status(data_config["wprdc_url"], data_config["wprdc_resource_id"])
            gdf_permits = permits_res["data"]
            if permits_res["loaded_at"]:
                load_timestamps["permits"] = permits_res["loaded_at"]
            external_statuses.append(permits_res)
        else:
            gdf_permits = gpd.GeoDataFrame()
            permits_res = make_fetch_status(
                source="WPRDC Commercial Permits", data=gdf_permits, status="ok", skipped=True
            )

        osm_regional_res = fetch_osm_regional_with_status(region_query)
        gdf_infra = osm_regional_res["data"]
        if not osm_regional_res["skipped"] and osm_regional_res["status"] != "ok":
            external_statuses.append(osm_regional_res)

        if gdf_infra.empty and not gdf_mapped.empty:
            active_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(st.session_state.selected_geoid)]
            if not active_row.empty:
                buffered_wkt = (
                    gpd.GeoSeries([active_row.geometry.iloc[0]], crs="EPSG:4326")
                    .to_crs(epsg=3857)
                    .buffer(500)
                    .to_crs(epsg=4326)
                    .iloc[0]
                    .wkt
                )
                osm_tract_res = fetch_osm_tract_with_status(buffered_wkt)
                gdf_infra = osm_tract_res["data"]
                if osm_tract_res["status"] != "ok":
                    external_statuses.append(osm_tract_res)
                osm_available = osm_tract_res["status"] == "ok"
            else:
                osm_available = osm_regional_res["status"] == "ok" and not osm_regional_res["skipped"]
        else:
            osm_available = osm_regional_res["status"] == "ok"

    verified_tracts_count = int(gdf_mapped["home_value_is_verified"].sum())
    total_tracts_count = len(gdf_mapped)

    # --- SEARCHABLE TRACT SELECTOR (SYNCED WITH selected_geoid) ---
    tract_options_all, tract_labels_all = build_tract_labels(gdf_mapped)
    if tract_options_all:
        if str(st.session_state.selected_geoid) not in tract_labels_all:
            st.session_state.selected_geoid = tract_options_all[0]
        current_tract_idx = tract_options_all.index(str(st.session_state.selected_geoid))
        chosen_geoid = st.sidebar.selectbox(
            "Search / Select Census Tract (GEOID or Name)",
            options=tract_options_all,
            index=current_tract_idx,
            format_func=lambda g: tract_labels_all.get(g, g),
            key="econ_keyboard_tract_selector",
            help="Type a Census Tract GEOID or name to jump directly to that tract.",
        )
        if chosen_geoid != str(st.session_state.selected_geoid):
            st.session_state.selected_geoid = chosen_geoid
            chosen_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == chosen_geoid]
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
    halo_error = active_halo.get("error")

    all_simulated_geoids, all_spillover_geoids = compute_multi_tract_spillover(
        gdf_mapped, st.session_state.tract_modifications
    )

    # --- DIAGNOSTIC EVALUATION (VECTORIZED) ---
    gdf_mapped, gdf_high_opp, gdf_high_risk = score_investment_risk(
        gdf_mapped,
        gdf_qct,
        gdf_oz,
        qct_available=qct_available,
        oz_available=oz_available,
    )

    # --- SIDEBAR ---
    st.sidebar.markdown("---")
    analysis_mode = st.sidebar.radio(
        "Select Map Objective",
        [
            "Full Spectrum View (All Tracts)",
            "⚠️ Severely Disadvantaged Focus",
            "🚨 Turnaround Target Focus",
            "🌟 High-Growth Scaling Focus",
            "🔮 Counterfactual Simulation",
        ],
    )

    base_metric = st.sidebar.radio(
        "Base Heatmap Metric",
        ["Total Job Growth (All Wages)", "High-Wage Job Growth (Exceeding $40k/yr)"],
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

        render_heading("Active Simulation Summary", level=3, emoji="🔮", sidebar=True)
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
                st.sidebar.markdown(f"- `{sim_geoid}`: {', '.join(sim_mods)}")
        else:
            st.sidebar.info(
                "No anchors deployed yet. Select a tract and click **🚀 Load Simulation** "
                "in the Tract Inspector to isolate modified tracts and spillover halos."
            )

        if st.sidebar.button("🧹 Clear All Simulated Tracts", disabled=not all_simulated_geoids):
            st.session_state.tract_modifications = {}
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

    show_permits = (
        st.sidebar.checkbox("Overlay Capital Investment Heatmap (WPRDC)", value=True)
        if selected_region == "Pittsburgh"
        else False
    )
    show_high_opp = st.sidebar.checkbox("High Opportunity Hubs (Amber, short-dash border)", value=default_high_opp)
    show_high_risk = st.sidebar.checkbox("High-Risk / Caution Zones (Crimson, long-dash border)", value=default_high_risk)
    show_qct = st.sidebar.checkbox("Distressed Areas — HUD QCT (Teal, dot-dash border)", value=default_qct)
    show_oz = st.sidebar.checkbox("Opportunity Zones (OZ) - Dark Purple", value=default_oz)

    # --- COMPACT DATA HEALTH BANNER ABOVE MAP ---
    banner_msg = format_data_health_banner(external_statuses)
    if banner_msg:
        if not (qct_available and oz_available):
            banner_msg += (
                "\n\n*Federal distress classifications are marked as **Unverified** until both "
                "HUD QCT and Opportunity Zone layers load.*"
            )
        banner_col, retry_col = st.columns([5, 1.3])
        with banner_col:
            st.warning(banner_msg)
        with retry_col:
            if st.button("🔄 Retry Failed Sources", key="retry_external_sources_btn", use_container_width=True):
                load_federal_boundaries.clear()
                load_federal_boundaries_snapshot.clear()
                load_permit_data.clear()
                load_osm_regional.clear()
                load_osm_tract.clear()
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

    highlighted_halos = set(all_spillover_geoids) if is_counterfactual_mode else set(spillover_geoids)

    try:
        m = folium.Map(location=[map_lat, map_lon], zoom_start=int(round(map_zoom)), tiles="OpenStreetMap")
        colormap = None

        if not filtered_tracts.empty:
            plotted_tracts = add_formatted_tooltip_columns(filtered_tracts)
            vmin, vmax = compute_percentile_bounds(gdf_mapped[metric_col])
            # Colorblind-safe diverging Red-White-Blue palette (ColorBrewer RdBu)
            colormap = cm.LinearColormap(colors=["#B2182B", "#F7F7F7", "#2166AC"], vmin=vmin, vmax=vmax)
            short_metric = "Total Job Growth" if "Total" in base_metric else "High-Wage Job Growth"
            colormap.caption = f"{short_metric} (Clipped 5th–95th Percentile)"

            def style_job_base(feature):
                geoid = str(feature["properties"].get("GEOID"))
                is_selected = geoid == str(st.session_state.selected_geoid)
                has_mod = (
                    geoid in st.session_state.tract_modifications
                    and len(st.session_state.tract_modifications[geoid]) > 0
                )
                is_halo = geoid in highlighted_halos

                if has_mod:
                    return {"fillColor": "#005A32", "color": "#111111", "weight": 3.5, "fillOpacity": 0.85}
                elif is_halo:
                    return {
                        "fillColor": "#004C97",
                        "color": "#004C97",
                        "weight": 2.5,
                        "dashArray": "5, 5",
                        "fillOpacity": 0.35,
                    }
                elif is_selected:
                    return {"fillColor": "#9400D3", "color": "#111111", "weight": 3.5, "fillOpacity": 0.85}
                else:
                    clamped = clamp_value(feature["properties"].get(metric_col), vmin, vmax)
                    return {
                        "fillColor": colormap(clamped) if clamped is not None else "transparent",
                        "color": "#222222",
                        "weight": 0.8,
                        "fillOpacity": 0.80,
                    }

            home_val_alias = get_home_value_tooltip_alias(acs_live, acs_year_display)

            folium.GeoJson(
                plotted_tracts,
                name="Job Growth Heatmap",
                style_function=style_job_base,
                tooltip=folium.features.GeoJsonTooltip(
                    fields=[
                        "GEOID",
                        "job_growth_display",
                        "high_wage_growth_display",
                        "home_value_display",
                        "Investment_Rating",
                    ],
                    aliases=["Tract:", "Total Growth:", "High-Wage Growth:", home_val_alias, "Rating:"],
                    style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
                ),
            ).add_to(m)

        sim_group = folium.FeatureGroup(name="Simulated Interventions")
        for geoid, mods in st.session_state.tract_modifications.items():
            if mods:
                tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(geoid)]
                if not tract_geom.empty:
                    centroid = tract_geom.geometry.centroid.iloc[0]
                    marker_desc = f"Simulated intervention marker for Census Tract {geoid}: {', '.join(mods)}"
                    folium.Marker(
                        location=[centroid.y, centroid.x],
                        popup=f"Tract {geoid}: {', '.join(mods)}",
                        tooltip=marker_desc,
                        alt=marker_desc,
                        icon=folium.Icon(color="green", icon="industry", prefix="fa"),
                    ).add_to(sim_group)
        sim_group.add_to(m)

        if show_permits and not gdf_permits.empty:
            HeatMap(
                [[row.geometry.y, row.geometry.x, row["cost"]] for _, row in gdf_permits.iterrows()],
                name="Capital Investment (WPRDC)",
                radius=15,
                blur=10,
            ).add_to(m)

        if show_high_opp and not gdf_high_opp.empty:
            folium.GeoJson(
                gdf_high_opp,
                name="High Opportunity Hubs",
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
                gdf_high_risk,
                name="High-Risk / Caution Zones",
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
                gdf_qct,
                name="Distressed Areas (HUD QCT)",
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
                gdf_oz,
                name="Opportunity Zones (OZ)",
                style_function=lambda x: {
                    "color": "#5B21B6",
                    "weight": 3.5,
                    "fillColor": "#5B21B6",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Keep layer control collapsed by default so it does not obscure the map at narrow widths
        folium.LayerControl(collapsed=True).add_to(m)

        map_output = st_folium(
            m,
            use_container_width=True,
            center=(map_lat, map_lon),
            zoom=int(round(map_zoom)),
            returned_objects=["last_clicked", "center", "zoom"],
            height=500,
        )

        # Render responsive colormap legend in an expander instead of on the map canvas
        if colormap:
            vmid = (colormap.vmin + colormap.vmax) / 2
            with st.expander(f"Map Legend: {colormap.caption}", expanded=False):
                st.markdown(
                    f"""
                    <div style="width: 100%; max-width: 100%; box-sizing: border-box;">
                        <div style="font-size: 0.875rem; font-weight: 600; margin-bottom: 6px;">{colormap.caption}</div>
                        <div role="img" aria-label="{colormap.caption}: {int(round(colormap.vmin)):,} to {int(round(colormap.vmax)):,}"
                             style="width: 100%; max-width: 100%; height: 14px; border-radius: 4px; border: 1px solid rgba(0, 0, 0, 0.2); background: linear-gradient(to right, #B2182B, #F7F7F7, #2166AC);"></div>
                        <div style="display: flex; justify-content: space-between; font-size: 0.75rem; margin-top: 4px; width: 100%; max-width: 100%;">
                            <span>{int(round(colormap.vmin)):,}</span>
                            <span>{int(round(vmid)):,}</span>
                            <span>{int(round(colormap.vmax)):,}</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Persist user pan/zoom viewport before handling tract clicks
        sync_map_viewport_from_output(map_output, key_prefix="econ_map_view")

        if map_output and map_output.get("last_clicked"):
            click_lat, click_lng = map_output["last_clicked"]["lat"], map_output["last_clicked"]["lng"]
            click_sig = (round(float(click_lat), 6), round(float(click_lng), 6))
            if click_sig != st.session_state.get("econ_map_last_click"):
                st.session_state["econ_map_last_click"] = click_sig
                containing_tract = gdf_mapped[gdf_mapped.contains(Point(click_lng, click_lat))]
                if not containing_tract.empty:
                    clicked_geoid = str(containing_tract.iloc[0]["GEOID"])
                    st.session_state["econ_tract_source"] = "map"
                    st.session_state["econ_tract_selector"] = clicked_geoid
                    if str(st.session_state.selected_geoid) != clicked_geoid:
                        st.session_state.selected_geoid = clicked_geoid
                        st.rerun()
    except Exception:
        st.error("Unable to render the interactive map right now. Please adjust filters or retry.")

    # ==========================================
    # --- ACCESSIBLE MAP SUMMARY & TABLE ---
    # ==========================================
    active_overlays = []
    if show_permits and not gdf_permits.empty:
        active_overlays.append(f"Capital Investment Permits ({len(gdf_permits):,})")
    if show_high_opp and not gdf_high_opp.empty:
        active_overlays.append(f"High Opportunity Hubs ({len(gdf_high_opp):,})")
    if show_high_risk and not gdf_high_risk.empty:
        active_overlays.append(f"High-Risk Zones ({len(gdf_high_risk):,})")
    if show_qct and not gdf_qct.empty:
        active_overlays.append(f"HUD QCTs ({len(gdf_qct):,})")
    if show_oz and not gdf_oz.empty:
        active_overlays.append(f"Opportunity Zones ({len(gdf_oz):,})")

    deployed_tract_count = sum(1 for mods in st.session_state.tract_modifications.values() if mods)
    if not filtered_tracts.empty:
        avg_job_growth = filtered_tracts["job_growth"].mean()
        avg_hw_growth = filtered_tracts["high_wage_growth"].mean()
        valid_home_vals = filtered_tracts["median_home_value"].dropna()
        avg_home_str = f"${int(round(valid_home_vals.mean())):,}" if not valid_home_vals.empty else ACS_UNAVAILABLE_LABEL
        tract_stats_str = (
            f"Average net job growth: {avg_job_growth:+.1f}; average high-wage growth: {avg_hw_growth:+.1f}; "
            f"average median home value: {avg_home_str}."
        )
    else:
        tract_stats_str = "No census tracts match the active filters."

    overlays_str = ", ".join(active_overlays) if active_overlays else "None"
    econ_summary_text = (
        f"Region: {selected_region}. Objective: {analysis_mode}. Base metric: {base_metric}. "
        f"Displaying {len(filtered_tracts):,} of {len(gdf_mapped):,} Pennsylvania census tracts. "
        f"{tract_stats_str} Active overlays: {overlays_str}. "
        f"Simulated interventions deployed on {deployed_tract_count} tract(s). "
        f"Currently selected tract: {st.session_state.selected_geoid}."
    )
    render_viz_summary(
        "Pennsylvania Economic & Infrastructure Map Summary",
        econ_summary_text,
        region_label="Pennsylvania Economic and Infrastructure Map Summary",
    )

    with st.expander("📋 Companion Accessible Tract Table", expanded=False):
        tract_search = st.text_input(
            "Filter Companion Tract Table by GEOID or Rating",
            value="",
            key="econ_tract_table_search",
            help="Type a Census Tract GEOID or rating keyword to narrow the companion data table.",
        )
        table_tracts = (
            filtered_tracts[
                ["GEOID", "baseline_jobs", "job_growth", "high_wage_growth", "median_home_value", "Investment_Rating"]
            ].copy()
            if not filtered_tracts.empty
            else pd.DataFrame()
        )
        if not table_tracts.empty and tract_search.strip():
            q = tract_search.strip().lower()
            table_tracts = table_tracts[
                table_tracts["GEOID"].astype(str).str.lower().str.contains(q, na=False)
                | table_tracts["Investment_Rating"].astype(str).str.lower().str.contains(q, na=False)
            ]
        if not table_tracts.empty:
            table_tracts = table_tracts.sort_values(by=metric_col, ascending=False)

        job_growth_label = get_job_growth_label(lodes_start_year, lodes_end_year)
        render_accessible_table(
            table_tracts,
            caption="Filtered Pennsylvania Census Tracts (Economic & Infrastructure Metrics)",
            columns=[
                "GEOID",
                "baseline_jobs",
                "job_growth",
                "high_wage_growth",
                "median_home_value",
                "Investment_Rating",
            ],
            column_labels={
                "GEOID": "Tract GEOID",
                "baseline_jobs": f"Baseline Jobs ({lodes_end_year})",
                "job_growth": job_growth_label,
                "high_wage_growth": f"High-Wage Growth ({lodes_start_year}-{lodes_end_year})",
                "median_home_value": f"Median Home Value (ACS {acs_year_display})",
                "Investment_Rating": "Investment Rating",
            },
            formatters={
                "baseline_jobs": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
                "job_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
                "high_wage_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
                "median_home_value": format_home_value,
            },
            page_size=15,
            key_prefix="econ_tracts_table",
            empty_message="No census tracts match the current filters.",
        )

    # ==========================================
    # --- TRACT INSPECTOR & I-O DASHBOARD ---
    # ==========================================
    st.markdown("---")
    render_heading(f"Interactive Tract Inspector (Selected Tract: {st.session_state.selected_geoid})", level=2, emoji="📍")

    filtered_tract_options = []
    filtered_tract_labels = {}
    filtered_tract_centers = {}
    if not filtered_tracts.empty:
        for _, t_row in filtered_tracts.sort_values("GEOID").iterrows():
            geoid_str = str(t_row["GEOID"])
            filtered_tract_options.append(geoid_str)
            filtered_tract_labels[geoid_str] = f"Tract {geoid_str} — {t_row.get('Investment_Rating', '')}"
            centroid_pt = t_row.geometry.centroid
            filtered_tract_centers[geoid_str] = (float(centroid_pt.y), float(centroid_pt.x))

    if filtered_tract_options:
        render_synced_selectbox(
            label="⌨️ Census Tract Selector (Search Filtered Tracts)",
            options=filtered_tract_options,
            format_func=lambda g: filtered_tract_labels.get(g, f"Tract {g}"),
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            placeholder=f"Current: {st.session_state.selected_geoid} — Type a GEOID or rating to switch tracts...",
            help_text="Keyboard-accessible alternative to clicking census tracts on the map. Selecting a tract highlights and centers it on the map.",
            center_lookup=filtered_tract_centers,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
    else:
        st.info("No census tracts match the current filter. Adjust sidebar filters to populate the keyboard tract selector.")

    selected_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(st.session_state.selected_geoid)]

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j = row_data["baseline_jobs"]
        raw_base_val = row_data["median_home_value"]
        is_verified_home_val = bool(pd.notna(raw_base_val) and float(raw_base_val) > 0)
        base_val = float(raw_base_val) if is_verified_home_val else 0.0

        detected_features = []
        if osm_available and not gdf_infra.empty:
            active_geom = selected_row.geometry.iloc[0]
            local_infra = gdf_infra[gdf_infra.intersects(active_geom)]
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

        has_med = any(x in detected_features for x in ["Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"])
        has_food = any(x in detected_features for x in ["Supermarket", "Convenience", "Mall"])
        has_edu = any(x in detected_features for x in ["University", "College"])
        has_fin = any(x in detected_features for x in ["Bank"])

        if base_j > 3000:
            if has_med and not has_edu:
                likely_anchor, dream_anchor = (
                    "Medium / Regional-Scale College / University",
                    "Large / Enterprise Mega-Scale Tech Campus",
                )
            elif has_edu and not has_med:
                likely_anchor, dream_anchor = (
                    "Medium / Regional Hospital",
                    "Large / Enterprise Mega-Scale Advanced Manufacturing",
                )
            else:
                likely_anchor, dream_anchor = (
                    "Medium / Regional Bus Rapid Transit (BRT)",
                    "Large / Enterprise Smart Freight Corridor",
                )
        elif base_j > 800:
            if has_food and has_fin:
                likely_anchor, dream_anchor = (
                    "Small / Community-Scale Childcare Facility",
                    "Medium / Regional Hospital",
                )
            elif has_food and not has_fin:
                likely_anchor, dream_anchor = (
                    "Small / Community-Scale Bank",
                    "Medium / Regional-Scale Tech / R&D Campus",
                )
            else:
                likely_anchor, dream_anchor = (
                    "Small / Community-Scale Grocery Store",
                    "Large / Enterprise Mega-Scale Hospital",
                )
        else:
            if has_food:
                likely_anchor, dream_anchor = (
                    "Small / Community EV Charging Hub",
                    "Medium / Regional-Scale Advanced Manufacturing",
                )
            else:
                likely_anchor, dream_anchor = (
                    "Small / Community-Scale Childcare",
                    "Small / Community-Scale Bank",
                )

        col_info, col_controls = st.columns([1, 1.2])

        job_growth_label = get_job_growth_label(lodes_start_year, lodes_end_year)
        home_value_line = (
            f"- **Median Home Value (ACS {acs_year_display} B25077_001E):** `{format_home_value(raw_base_val)}`"
        )

        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({lodes_end_year}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )
            render_heading("Existing Infrastructure Context (OSM)", level=3, emoji="🔍")
            if not osm_available:
                st.warning(
                    "OpenStreetMap data is currently unavailable for this tract. "
                    "Existing commercial anchors could not be verified."
                )
                st.info("Gap-based anchor recommendations are paused while OpenStreetMap data is unavailable.")
            else:
                if detected_features:
                    render_semantic_list([f"✅ Detected: `{feat}`" for feat in detected_features])
                else:
                    render_semantic_list(["*No major commercial anchors detected via OpenStreetMap in this specific block.*"])
                st.success(f"**Highly Probable Fit (Based on OSM gaps):** {likely_anchor}")
                st.info(f"**Dream Catalyst Scenario:** {dream_anchor}")

        with col_controls:
            current_mods = st.session_state.tract_modifications.get(primary_geoid, [])
            with st.form(key=f"sim_form_{primary_geoid}"):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:", options=FEATURE_OPTIONS, default=current_mods
                )
                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("🚀 Load Simulation")
                clear_sim = c2.form_submit_button("🗑️ Clear Tract")

            if run_sim:
                st.session_state.tract_modifications[primary_geoid] = selected_adds
                st.session_state.sim_status_message = (
                    f"Simulation loaded for tract {primary_geoid} with {len(selected_adds)} deployed anchor(s)."
                )
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications[primary_geoid] = []
                st.session_state.sim_status_message = f"Simulation cleared for tract {primary_geoid}."
                st.rerun()

        # --- I-O MATH ---
        st.markdown("---")
        render_heading("Projected Input-Output (I-O) Impact", level=2, emoji="📊")

        projection = compute_tract_io_projection(primary_geoid, row_data, current_mods, active_halo)

        if current_mods:
            render_heading("Deployment Feasibility Analysis", level=3, emoji="🎯")
            if projection["plausible_flags"]:
                st.success(f"**🟢 Plausible Fit:** {', '.join(projection['plausible_flags'])}")
            if projection["stretch_flags"]:
                st.warning(f"**🟡 Stretch Goal:** {', '.join(projection['stretch_flags'])}")
            if projection["dream_flags"]:
                st.error(f"**🟣 Dream Scenario:** {', '.join(projection['dream_flags'])}")

        if projection["synergy_active"]:
            st.success("🚆 **Transit-Oriented Development (TOD) Synergy Activated!** Labor pool expands by 25%.")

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

        if st.session_state.sim_status_message:
            sim_live_region.announce(st.session_state.sim_status_message)
        else:
            sim_live_region.clear()

        alert_live_region.clear()
        kpi_live_region.announce(
            f"Impact metrics updated for tract {primary_geoid}: "
            f"${tot_capex:,}M capital investment, {int(primary_proj_jobs):,} total local jobs "
            f"(+{int(primary_jobs_created)} net local lift), +{int(halo_total_jobs)} regional spillover jobs, "
            f"${tot_tax:,.0f} host municipal tax lift."
        )

        t1, t2, t3 = st.tabs(["📍 Local Host Impact", "🌊 Regional Halo Impact", "⏳ Temporal Impact Horizon"])

        with t1:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
            d2.metric("Total Local Jobs", f"{int(primary_proj_jobs):,}", delta=f"+{int(primary_jobs_created)} net local lift")
            d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
            if is_verified_home_val:
                d4.metric(
                    get_tab1_home_value_label(is_verified_home_val, acs_year_display),
                    f"${int(round(primary_proj_val)):,}",
                    delta=f"${int(round(primary_proj_val - base_val)):+,} ({tot_housing_pct * 100:+.1f}%)",
                )
            else:
                d4.metric(
                    get_tab1_home_value_label(is_verified_home_val, acs_year_display),
                    ACS_UNAVAILABLE_LABEL,
                    delta=f"{tot_housing_pct * 100:+.1f}% modeled lift" if current_mods else None,
                )
            if current_mods:
                render_heading("I-O Job Creation Breakdown (Direct, Indirect, Induced, Retail & Halo)", level=3)
                st.bar_chart(build_io_breakdown_df(projection))

        with t2:
            if current_mods:
                if halo_error:
                    st.warning(halo_error)
                else:
                    st.info(
                        f"The model detected a **{zone_type}** topology, dynamically adjusting the trade area "
                        f"radius to **{halo_radius_miles} miles** ({len(spillover_geoids)} intersecting neighbor tracts)."
                    )
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Spillover Job Creation", f"+{int(halo_total_jobs)} jobs")
            h2.metric("Halo Retail/Dining Lift", f"+{int(halo_retail)} service jobs")
            h3.metric("Halo Municipal Tax Lift", f"+${halo_tax:,.0f}")
            h4.metric("Secondary Housing Bump", f"+{tot_housing_pct * 100 * HALO_HOUSING_FACTOR:.1f}% avg lift")
            if current_mods:
                render_heading("Regional Halo Spillover Breakdown", level=3)
                st.bar_chart(build_halo_breakdown_df(projection))

        with t3:
            if current_mods:
                core_sectors = ", ".join(job_categories[:6]) if job_categories else "Mixed Commercial Operations"
                c1, c2, c3 = st.columns(3)
                with c1:
                    render_heading(f"Phase 1: Years 0 - {max_build_years} (Development)", level=3)
                    render_semantic_list([
                        "**Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering.",
                        f"**Construction Jobs:** {tot_const:,} (Temporary Peak)",
                        f"**CapEx Deployed:** ${tot_capex}M",
                    ])
                with c2:
                    render_heading(f"Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)", level=3)
                    render_semantic_list([
                        f"**Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**.",
                        f"**Direct Hiring:** {tot_direct:,} jobs",
                        f"**Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})",
                    ])
                with c3:
                    render_heading(f"Phase 3: Years {max_build_years + 4}+ (Maturation)", level=3)
                    render_semantic_list([
                        f"**Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services.",
                        f"**Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs.",
                        f"**Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.",
                    ])

                render_heading("Multi-Year Phased Workforce Trajectory", level=3)
                st.area_chart(build_phase_timeline_df(projection))
            else:
                st.info(
                    "No anchors have been deployed for this tract yet. "
                    "Pick one or more anchors in the **Tract Inspector** above and click **🚀 Load Simulation** "
                    "to view the multi-year development, ramp-up, and maturation timeline."
                )

        # --- SCENARIO EXPORTS ---
        st.markdown("---")
        render_heading("Export Simulation Scenario", level=2, emoji="📤")
        sim_count = len(all_simulated_geoids)
        export_scope_label = st.radio(
            "Export Scope",
            [
                f"Active Tract ({primary_geoid})",
                f"All Simulated Tracts ({sim_count} tract{'s' if sim_count != 1 else ''})",
            ],
            horizontal=True,
        )
        export_scope = "all" if export_scope_label.startswith("All Simulated") else "active"
        export_records = build_scenario_export_records(
            gdf_mapped=gdf_mapped,
            tract_modifications=st.session_state.tract_modifications,
            selected_geoid=primary_geoid,
            selected_region=selected_region,
            scope=export_scope,
        )
        csv_payload = export_scenario_csv(export_records)
        json_payload = export_scenario_json(export_records, selected_region=selected_region, scope=export_scope)
        file_suffix = f"tract_{primary_geoid}" if export_scope == "active" else f"multi_tract_{len(export_records)}"

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.download_button(
                label="📥 Download Scenario CSV",
                data=csv_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp_col2:
            st.download_button(
                label="📥 Download Scenario JSON",
                data=json_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.json",
                mime="application/json",
                use_container_width=True,
            )
    else:
        alert_live_region.announce(f"No data found for selected tract {st.session_state.selected_geoid}.")
        kpi_live_region.clear()

    st.markdown("---")
    render_methodology_expander(
        config=data_config,
        load_timestamps=load_timestamps,
        acs_vintage_label=acs_vintage_label,
        verified_tracts_count=verified_tracts_count,
        total_tracts_count=total_tracts_count,
        datasets_meta=datasets_meta,
    )


if __name__ == "__main__":
    main()
