import logging
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import branca.colormap as cm
import folium
import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import requests
import streamlit as st
from folium.plugins import HeatMap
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
    build_tract_labels,
    clamp_value,
    compute_multi_tract_spillover,
    compute_percentile_bounds,
    compute_spillover_halo,
    compute_tract_io_projection,
    resolve_region_geoid,
)

logger = logging.getLogger(__name__)

# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

# Cache TTL (24 hours) for all live dataset loaders
CACHE_TTL_SECONDS = 86400

# Fixed Input-Output (I-O) simulation model factors (disclosed in Data Sources & Methodology)
TOD_SYNERGY_MULTIPLIER = 1.25
LOCAL_CAPTURE_SHARE = 0.40
HALO_CAPTURE_SHARE = 0.60
HALO_TAX_FACTOR = 0.35
HALO_HOUSING_FACTOR = 0.35

# Canonical anchor catalog shared by recommendations, selector, and I-O model
ANCHOR_OPTIONS: List[str] = list(IO_MATRIX.keys())

# Complete mapping of Pennsylvania 3-digit county FIPS codes (COUNTYFP) to county names
PA_COUNTY_NAMES: Dict[str, str] = {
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


def extract_county_fp(geoid: str, county_fp_attr: Optional[str] = None) -> str:
    """Return a 3-digit county FIPS code from TIGER COUNTYFP or an 11-digit GEOID."""
    if county_fp_attr is not None and pd.notna(county_fp_attr) and str(county_fp_attr).strip():
        return str(county_fp_attr).strip().zfill(3)
    geoid_str = str(geoid or "").strip()
    if len(geoid_str) >= 5:
        return geoid_str[2:5]
    return ""


def format_tract_display_name(
    geoid: str,
    namelsad: Optional[str] = None,
    name: Optional[str] = None,
    county_fp: Optional[str] = None,
) -> Tuple[str, str]:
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
        c_name, d_name = format_tract_display_name(geoid_str, namelsad=namelsad, name=name, county_fp=cfp)
        county_names.append(c_name)
        display_names.append(d_name)
        tooltip_labels.append(f"{d_name} (GEOID: {geoid_str})")

    result["county_name"] = county_names
    result["tract_display_name"] = display_names
    result["tract_tooltip_label"] = tooltip_labels
    return result


def resolve_geoid_for_region(gdf_mapped: gpd.GeoDataFrame, region_cfg: dict) -> Optional[str]:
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


def fetch_tract_osm_features(tract_geom) -> gpd.GeoDataFrame:
    """Buffer a tract polygon by 500 meters and fetch tract-level OpenStreetMap amenities."""
    buffered_wkt = (
        gpd.GeoSeries([tract_geom], crs="EPSG:4326")
        .to_crs(epsg=3857)
        .buffer(500)
        .to_crs(epsg=4326)
        .iloc[0]
        .wkt
    )
    return load_osm_tract(buffered_wkt)


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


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
    lodes_start_year = get_config_value("LODES_START_YEAR", "2018")
    lodes_end_year = get_config_value("LODES_END_YEAR", "2023")
    tiger_year = get_config_value("TIGER_YEAR", "2024")
    acs_year = get_config_value("ACS_YEAR", "2023")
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
            f"https://services6.arcgis.com/zDzo4EZXf1AjkPjO/ArcGIS/rest/services/Qualified_Census_Tracts_{qct_vintage}/FeatureServer/0/query",
        ),
        "oz_service_url": get_config_value(
            "OZ_SERVICE_URL",
            "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Opportunity_Zones/FeatureServer/0/query",
        ),
        "wprdc_url": get_config_value("WPRDC_URL", "https://data.wprdc.org/api/3/action/datastore_search"),
        "wprdc_resource_id": get_config_value("WPRDC_RESOURCE_ID", "20162fb2-7a09-43c1-b0b3-34e87754d9a8"),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    }


def compute_modeled_home_value(high_wage_growth: pd.Series, baseline_jobs: pd.Series) -> pd.Series:
    """Fallback linear home value estimate used only when Census ACS B25077_001E is unavailable."""
    estimate = 180000 + (high_wage_growth * 1200) + (baseline_jobs * 45)
    return estimate.clip(lower=95000, upper=650000)


def merge_acs_home_values(gdf_mapped: gpd.GeoDataFrame, acs_result: dict, acs_year: str) -> gpd.GeoDataFrame:
    """Merge live ACS B25077_001E median home values into gdf_mapped with explicit fallback labeling."""
    result = gdf_mapped.copy()
    result["GEOID"] = result["GEOID"].astype(str)
    modeled_values = compute_modeled_home_value(result["high_wage_growth"], result["baseline_jobs"])

    acs_df = acs_result.get("data")
    if isinstance(acs_df, pd.DataFrame) and not acs_df.empty and "GEOID" in acs_df.columns and "acs_home_value" in acs_df.columns:
        acs_clean = acs_df[["GEOID", "acs_home_value"]].copy()
        acs_clean["GEOID"] = acs_clean["GEOID"].astype(str)
        acs_clean = acs_clean.drop_duplicates(subset=["GEOID"])
        result = result.merge(acs_clean, on="GEOID", how="left")
    else:
        result["acs_home_value"] = np.nan

    valid_acs_mask = result["acs_home_value"].notna() & (result["acs_home_value"] > 0)
    result["baseline_home_value"] = np.where(valid_acs_mask, result["acs_home_value"], modeled_values)
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Modeled Home Value Estimate",
    )
    result["home_value_display"] = [
        f"${int(round(val)):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${int(round(val)):,} (Modeled Home Value Estimate)"
        for val, verified in zip(result["baseline_home_value"], result["home_value_is_verified"])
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
    return "Modeled Home Value Estimate"


def recommend_anchors(base_j: float, detected_features: List[str]) -> Tuple[str, str]:
    """Return canonical (likely_anchor, dream_anchor) labels from IO_MATRIX based on tract jobs & OSM gaps."""
    has_med = any(x in detected_features for x in ["Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"])
    has_food = any(x in detected_features for x in ["Supermarket", "Convenience", "Mall"])
    has_edu = any(x in detected_features for x in ["University", "College"])
    has_fin = any(x in detected_features for x in ["Bank"])

    if base_j > 3000:
        if has_med and not has_edu:
            return (
                "Medium / Regional-Scale College / University",
                "Large / Enterprise Mega-Scale Tech / R&D Campus",
            )
        elif has_edu and not has_med:
            return (
                "Medium / Regional-Scale Hospital / Medical Center",
                "Large / Enterprise Mega-Scale Advanced Manufacturing",
            )
        else:
            return (
                "Medium / Regional Bus Rapid Transit (BRT) Corridor",
                "Large / Enterprise Smart Freight Corridor",
            )
    elif base_j > 800:
        if has_food and has_fin:
            return (
                "Small / Community-Scale Childcare Facility",
                "Medium / Regional-Scale Hospital / Medical Center",
            )
        elif has_food and not has_fin:
            return (
                "Small / Community-Scale Bank / Financial Institution",
                "Medium / Regional-Scale Tech / R&D Campus",
            )
        else:
            return (
                "Small / Community-Scale Grocery Store / Supermarket",
                "Large / Enterprise Mega-Scale Hospital / Medical Center",
            )
    else:
        if has_food:
            return (
                "Small / Community EV Charging & Micro-Grid Hub",
                "Medium / Regional-Scale Advanced Manufacturing",
            )
        else:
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
    simulated_geoids: List[str],
    spillover_geoids: List[str],
    selected_geoid: str,
) -> Tuple[gpd.GeoDataFrame, bool]:
    """Focus map tracts in Counterfactual Simulation mode.

    When at least one tract has modifications, returns only modified tracts, their spillover
    halos, and the currently selected tract. When no tracts have modifications yet, returns
    all tracts so they remain clickable and sets needs_initial_prompt=True.
    """
    if not simulated_geoids:
        return gdf_mapped, True

    target_ids = set(str(g) for g in simulated_geoids) | set(str(g) for g in spillover_geoids)
    if selected_geoid:
        target_ids.add(str(selected_geoid))
    geoid_series = gdf_mapped["GEOID"].astype(str)
    return gdf_mapped[geoid_series.isin(target_ids)], False


# 1. Federal Data (Chunked Memory Optimization)
@st.cache_data(ttl=86400)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
    xwalk = pd.read_csv(xwalk_url, usecols=["tabblk2020", "trct"], dtype=str)
    xwalk_map = build_xwalk_map(xwalk)
    del xwalk

    tract_end = aggregate_wac_chunks(
        pd.read_csv(end_wac_url, usecols=["w_geocode", "C000", "CE03"], dtype={"w_geocode": str}, chunksize=50000),
        xwalk_map,
    )
    tract_start = aggregate_wac_chunks(
        pd.read_csv(start_wac_url, usecols=["w_geocode", "C000", "CE03"], dtype={"w_geocode": str}, chunksize=50000),
        xwalk_map,
    )

    del xwalk_map
    df_jobs = pd.merge(tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer").fillna(0)
    df_jobs["baseline_jobs"] = df_jobs["C000_end"]
    df_jobs["C000_21"] = df_jobs["C000_end"]
    df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

    gdf_tracts = gpd.read_file(tiger_tract_url)
    gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(tolerance=0.001, preserve_topology=True)

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "baseline_jobs", "C000_21"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

    gdf_mapped = add_tract_display_columns(gdf_mapped)
    return gdf_mapped, _utc_now_str()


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


# 2. Capital Velocity Data
@st.cache_data(ttl=86400)
def load_permit_data(wprdc_url: str, resource_id: str):
    loaded_at = _utc_now_str()
    params = {"resource_id": resource_id, "q": "COMMERCIAL", "limit": 1000}
    try:
        response = requests.get(wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame(), loaded_at
        df_permits["cost"] = pd.to_numeric(df_permits.get("estimated_cost", 0), errors="coerce").fillna(0)
        lat_col = "latitude" if "latitude" in df_permits.columns else "y"
        lon_col = "longitude" if "longitude" in df_permits.columns else "x"
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        gdf = gpd.GeoDataFrame(
            df_permits,
            geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
            crs="EPSG:4326",
        )[lambda x: x["cost"] > 0]
        return gdf, loaded_at
    except Exception:
        return gpd.GeoDataFrame(), loaded_at


# 3. True Polygon OSM Loaders
@st.cache_data(ttl=86400)
def load_osm_regional(query_str: str):
    if not query_str:
        return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=OSM_TAGS)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except Exception:
        pass
    return gpd.GeoDataFrame()


@st.cache_data(ttl=86400)
def load_osm_tract(wkt_polygon: str):
    from shapely import wkt

    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=OSM_TAGS)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except Exception:
        pass
    return gpd.GeoDataFrame()


# 4. Federal Boundaries
@st.cache_data(ttl=86400)
def load_federal_boundaries(layer_type: str, service_url: str):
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
            response = requests.get(service_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if response.ok:
                features = response.json().get("features", [])
                if not features:
                    break
                all_features.extend(features)
                if len(features) < 1000:
                    break
                offset += 1000
            else:
                break
        except Exception:
            break
    if all_features:
        gdf = gpd.GeoDataFrame.from_features({"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326")
        if not gdf.empty:
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            gdf["Designation"] = "HUD Distressed Area (QCT)" if layer_type == "QCT" else "Federal Opportunity Zone"
            return gdf, loaded_at
    return gpd.GeoDataFrame(), loaded_at


def score_investment_risk(gdf_mapped, gdf_qct, gdf_oz):
    scored = gdf_mapped.copy()
    if scored.empty:
        scored["Investment_Rating"] = pd.Series(dtype=object, index=scored.index)
        return scored, scored.copy(), scored.copy()

    qct_ids = (
        set(gdf_qct["GEOID"].dropna().astype(str))
        if gdf_qct is not None and not gdf_qct.empty and "GEOID" in gdf_qct.columns
        else set()
    )
    oz_ids = (
        {t for t in gdf_oz["TRACT"].dropna().astype(str) if t}
        if gdf_oz is not None and not gdf_oz.empty and "TRACT" in gdf_oz.columns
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
        for prefix, g, hw in zip(prefixes, growth_ints, hw_ints)
    ]

    gdf_high_opp = scored.loc[prefixes == "🌟 High Opportunity Hub"].copy()
    gdf_high_risk = scored.loc[prefixes == "🔴 High-Risk / Caution"].copy()
    return scored, gdf_high_opp, gdf_high_risk


@st.cache_data(ttl=86400)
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
    gdf_base, census_loaded_at = load_census_data(
        xwalk_url,
        start_wac_url,
        end_wac_url,
        tiger_tract_url,
    )
    acs_result = load_acs_home_values(
        acs_api_url,
        acs_year,
        timeout_seconds=acs_timeout_seconds,
        has_api_key=has_api_key,
        _api_key=_api_key,
    )
    gdf_merged = merge_acs_home_values(gdf_base, acs_result, acs_year)
    gdf_qct, qct_loaded_at = load_federal_boundaries("QCT", qct_service_url)
    gdf_oz, oz_loaded_at = load_federal_boundaries("OZ", oz_service_url)
    gdf_scored, gdf_high_opp, gdf_high_risk = score_investment_risk(gdf_merged, gdf_qct, gdf_oz)
    timestamps = {
        "census": census_loaded_at,
        "qct": qct_loaded_at,
        "oz": oz_loaded_at,
    }
    return gdf_scored, gdf_qct, gdf_oz, gdf_high_opp, gdf_high_risk, acs_result, timestamps


def render_data_load_error_banner(
    title: str,
    summary: str,
    setup_hints: List[str],
    retry_key: str,
) -> None:
    """Render a plain-language error banner with setup hints and a retry button."""
    hints_md = "\n".join(f"- {hint}" for hint in setup_hints)
    st.error(f"**{title}**\n\n{summary}\n\n**Next steps:**\n{hints_md}")
    if st.button("Retry Data Load", key=retry_key):
        st.cache_data.clear()
        st.rerun()


def render_methodology_expander(
    config: dict,
    load_timestamps: dict,
    acs_result: dict,
    verified_tracts_count: int,
    total_tracts_count: int,
) -> None:
    """Render the collapsible Data Sources and Assumptions expander with full provenance and I-O disclosures."""
    with st.expander("📚 Data Sources and Assumptions (Methodology)", expanded=False):
        st.markdown("#### 1. Active Dataset Vintages, Endpoints & Cache Freshness")
        st.markdown(
            f"All remote data loaders use `@st.cache_data(ttl={config['cache_ttl_seconds']})` "
            "(24-hour automatic refresh) and can be overridden via environment variables or Streamlit secrets."
        )

        sources_df = pd.DataFrame(
            [
                {
                    "Dataset": "Census LODES8 WAC (Jobs & High-Wage)",
                    "Active Vintage": f"{config['lodes_start_year']}–{config['lodes_end_year']}",
                    "Endpoint / Source": config["lodes_end_wac_url"],
                    "Loaded At": load_timestamps.get("census", "Not loaded"),
                },
                {
                    "Dataset": "Census TIGER/Line Tracts (PA)",
                    "Active Vintage": config["tiger_year"],
                    "Endpoint / Source": config["tiger_tract_url"],
                    "Loaded At": load_timestamps.get("census", "Not loaded"),
                },
                {
                    "Dataset": "Census ACS 5-Year (B25077_001E Median Home Value)",
                    "Active Vintage": config["acs_year"],
                    "Endpoint / Source": config["acs_api_url"],
                    "Loaded At": acs_result.get("loaded_at", "Not loaded"),
                },
                {
                    "Dataset": "HUD Qualified Census Tracts (QCT)",
                    "Active Vintage": config["qct_vintage"],
                    "Endpoint / Source": config["qct_service_url"],
                    "Loaded At": load_timestamps.get("qct", "Not loaded"),
                },
                {
                    "Dataset": "Federal Opportunity Zones",
                    "Active Vintage": "Active ArcGIS FeatureServer",
                    "Endpoint / Source": config["oz_service_url"],
                    "Loaded At": load_timestamps.get("oz", "Not loaded"),
                },
                {
                    "Dataset": "WPRDC Commercial Permits (Pittsburgh)",
                    "Active Vintage": f"Resource {config['wprdc_resource_id']}",
                    "Endpoint / Source": config["wprdc_url"],
                    "Loaded At": load_timestamps.get("permits", "Pittsburgh (Allegheny County) only"),
                },
            ]
        )
        st.dataframe(sources_df, width="stretch", hide_index=True)

        st.markdown("#### 2. Median Home Value Provenance & Fallback Disclosure")
        acs_status = acs_result.get("status", "fallback")
        if acs_status == "live":
            st.markdown(
                f"- **Primary Source (Active):** U.S. Census Bureau ACS {config['acs_year']} 5-Year Estimates, "
                f"variable `B25077_001E` (Median Value of Owner-Occupied Housing Units). "
                f"Verified live ACS values are loaded for **{verified_tracts_count:,} of {total_tracts_count:,}** Pennsylvania tracts."
            )
        else:
            err_detail = (acs_result.get("error") or "API unreachable").rstrip(".")
            st.markdown(
                f"- **Primary Source (Unavailable — Fallback Active):** Live Census ACS {config['acs_year']} `B25077_001E` "
                f"could not be retrieved ({err_detail}). "
                f"All **{total_tracts_count:,}** tracts are currently using the labeled **Modeled Home Value Estimate**."
            )
        st.markdown(
            "- **Fallback Formula (Labeled `Modeled Home Value Estimate`):** When the ACS API is unavailable or reports "
            "suppressed/missing values (`<= 0` or null) for a tract, the app substitutes a synthetic linear proxy: "
            "`clip(180,000 + 1,200 × high_wage_growth + 45 × baseline_jobs, 95,000, 650,000)`. "
            "Fallback values are explicitly labeled as `Modeled Home Value Estimate` across map tooltips, the Tract Inspector, and Tab 1."
        )

        st.markdown("#### 3. Input-Output (I-O) Simulation Assumptions & Disclosures")
        st.markdown(
            "The projected impact tabs use **29 illustrative heuristic anchor profiles (`io_matrix`)** rather than live "
            "BEA RIMS II, IMPLAN, or REMI econometric outputs. Figures should be treated as directional scenario planning assumptions:"
        )
        st.markdown(
            f"- **Transit-Oriented Development (TOD) Synergy Multiplier (`{TOD_SYNERGY_MULTIPLIER:.2f}x`):** "
            "Applied to direct, indirect, induced, retail, municipal tax, and housing appreciation outputs whenever both a "
            "commercial/institutional anchor (Campus, Hospital, or Hub) and a transit/corridor anchor (Transit, BRT, Complete Streets, or Freight) are deployed together.\n"
            f"- **Local Host vs. Regional Halo Capture Split (`{int(LOCAL_CAPTURE_SHARE * 100)}%` / `{int(HALO_CAPTURE_SHARE * 100)}%`):** "
            f"`{LOCAL_CAPTURE_SHARE:.2f}` of indirect, induced, and retail spillover jobs are attributed to the host tract; "
            f"`{HALO_CAPTURE_SHARE:.2f}` are attributed to surrounding halo tracts.\n"
            f"- **Regional Halo Tax & Secondary Housing Factors (`{HALO_TAX_FACTOR:.2f}` / `{HALO_HOUSING_FACTOR:.2f}`):** "
            f"Surrounding halo tracts are assumed to realize `{HALO_TAX_FACTOR:.2f}` (35%) of the host municipal tax lift "
            f"and `{HALO_HOUSING_FACTOR:.2f}` (35%) of the host housing appreciation percentage.\n"
            "- **Dynamic Spatial Halo Radii:** Base radii (Small: 1 mi / 1,609 m; Medium: 2 mi / 3,218 m; Large: 5 mi / 8,046 m) "
            "are scaled by host tract area topology: Dense Urban (`< 2 km²`, `0.70x`), Suburban (`< 10 km²`, `1.0x`), "
            "Exurban/Rural (`< 50 km²`, `2.0x`), and Deep Rural (`>= 50 km²`, `4.0x`)."
        )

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
                "Housing Lift (%)": round(vals["housing"] * 100, 2),
            }
            for name, vals in IO_MATRIX.items()
        ]
        st.markdown("**Active `io_matrix` Anchor Profiles (29 profiles):**")
        st.dataframe(pd.DataFrame(io_rows), width="stretch", hide_index=True)


def _jump_to_tract(gdf_mapped: gpd.GeoDataFrame, geoid: str, region_zoom: int) -> None:
    """Select a tract by GEOID and center the map viewport on it."""
    target = str(geoid)
    st.session_state.selected_geoid = target
    st.session_state["econ_tract_selector"] = target
    chosen_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == target]
    if not chosen_row.empty:
        chosen_centroid = chosen_row.geometry.centroid.iloc[0]
        focus_map_on(
            key_prefix="econ_map_view",
            lat=float(chosen_centroid.y),
            lon=float(chosen_centroid.x),
            min_zoom=max(float(region_zoom), 12.0),
        )


def main() -> None:
    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    inject_a11y_styles(theme="light")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")
    sim_live_region = mount_live_region("econ-sim-status", politeness="polite")
    kpi_live_region = mount_live_region("econ-kpi-status", politeness="polite")
    alert_live_region = mount_live_region("econ-alert-status", politeness="assertive")

    data_config = build_data_config()

    selected_region = st.sidebar.selectbox(
        "Select Target Analysis Region",
        list(REGIONS.keys()),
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
    if "last_region" not in st.session_state:
        st.session_state.last_region = selected_region
    if "sim_status_message" not in st.session_state:
        st.session_state.sim_status_message = ""

    # --- INITIALIZE & LOAD DATA ---
    load_timestamps = {}
    with st.spinner(
        f"Loading Pennsylvania job counts, tract boundaries, and local amenities for {selected_region}..."
    ):
        try:
            (
                gdf_mapped,
                gdf_qct,
                gdf_oz,
                gdf_high_opp,
                gdf_high_risk,
                acs_result,
                core_timestamps,
            ) = load_scored_core_data(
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
            load_timestamps.update(core_timestamps)

            valid_geoids = set(gdf_mapped["GEOID"].astype(str)) if not gdf_mapped.empty else set()
            region_changed = selected_region != st.session_state.last_region
            if region_changed or (valid_geoids and str(st.session_state.selected_geoid) not in valid_geoids):
                resolved_geoid = resolve_geoid_for_region(gdf_mapped, region_cfg)
                if resolved_geoid:
                    st.session_state.selected_geoid = resolved_geoid
                    st.session_state["econ_tract_selector"] = resolved_geoid
                st.session_state.last_region = selected_region

            if selected_region == "Pittsburgh":
                gdf_permits, load_timestamps["permits"] = load_permit_data(
                    data_config["wprdc_url"], data_config["wprdc_resource_id"]
                )
            else:
                gdf_permits = gpd.GeoDataFrame()

            gdf_infra = load_osm_regional(region_query)
            if (
                not gdf_mapped.empty
                and (gdf_infra.empty or not tract_matches_region(str(st.session_state.selected_geoid), region_cfg))
            ):
                active_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(st.session_state.selected_geoid)]
                if not active_row.empty:
                    gdf_infra = fetch_tract_osm_features(active_row.geometry.iloc[0])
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

    acs_live = acs_result.get("status") == "live"
    verified_tracts_count = int(gdf_mapped["home_value_is_verified"].sum())
    total_tracts_count = len(gdf_mapped)

    if not acs_live:
        err_detail = (acs_result.get("error") or "API unavailable").rstrip(".")
        st.warning(
            f"**Live Census ACS {data_config['acs_year']} (`B25077_001E`) data could not be reached** "
            f"({err_detail}). "
            "Displaying fallback **Modeled Home Value Estimate** values across map tooltips, Tract Inspector, and Tab 1. "
            "See **Data Sources and Assumptions** below for details."
        )

    # --- SIDEBAR SEARCHABLE TRACT SELECTOR (KEYBOARD & SCREEN READER) ---
    sidebar_tract_options, sidebar_tract_labels = build_tract_labels(gdf_mapped)
    if sidebar_tract_options:
        if str(st.session_state.selected_geoid) not in sidebar_tract_labels:
            st.session_state.selected_geoid = sidebar_tract_options[0]
        current_sidebar_idx = sidebar_tract_options.index(str(st.session_state.selected_geoid))
        chosen_sidebar_geoid = st.sidebar.selectbox(
            "Search / Select Census Tract (GEOID or Name)",
            options=sidebar_tract_options,
            index=current_sidebar_idx,
            format_func=lambda g: sidebar_tract_labels.get(g, g),
            key="econ_keyboard_tract_selector",
            help="Use keyboard arrows and Enter or type a Census Tract GEOID/name to jump directly to that tract.",
        )
        if chosen_sidebar_geoid != str(st.session_state.selected_geoid):
            _jump_to_tract(gdf_mapped, chosen_sidebar_geoid, region_zoom)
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
    needs_sim_prompt = False
    default_high_opp, default_high_risk, default_qct, default_oz = get_objective_overlay_defaults(analysis_mode)

    if "Severely Disadvantaged" in analysis_mode:
        filtered_tracts = gdf_mapped[gdf_mapped["job_growth"] <= -30]
    elif "Turnaround" in analysis_mode:
        filtered_tracts = gdf_mapped[
            (gdf_mapped[metric_col] < 20)
            & (gdf_mapped["Investment_Rating"].str.contains("High-Risk|Distressed", na=False))
        ]
    elif "High-Growth" in analysis_mode:
        filtered_tracts = gdf_mapped[
            gdf_mapped["Investment_Rating"].str.contains("High Opportunity|High-Growth", na=False)
        ]
    elif is_counterfactual_mode:
        filtered_tracts, needs_sim_prompt = filter_simulation_map_tracts(
            gdf_mapped, all_simulated_geoids, all_spillover_geoids, primary_geoid
        )
    else:
        min_growth = st.sidebar.slider(
            "Minimum Job Growth Threshold",
            min_value=int(gdf_mapped[metric_col].min()),
            max_value=int(gdf_mapped[metric_col].max()),
            value=int(gdf_mapped[metric_col].min()),
            step=50,
        )
        filtered_tracts = gdf_mapped[gdf_mapped[metric_col] >= min_growth]

    # Persist overlay toggles across reruns; only apply mode defaults when analysis_mode changes
    if st.session_state.get("last_analysis_mode") != analysis_mode:
        st.session_state["overlay_high_opp"] = default_high_opp
        st.session_state["overlay_high_risk"] = default_high_risk
        st.session_state["overlay_qct"] = default_qct
        st.session_state["overlay_oz"] = default_oz
        st.session_state["overlay_permits"] = not is_counterfactual_mode
        st.session_state["last_analysis_mode"] = analysis_mode

    if "overlay_permits" not in st.session_state:
        st.session_state["overlay_permits"] = not is_counterfactual_mode

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### Map Overlays")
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
        "Federal Opportunity Zones (Indigo, solid border)",
        key="overlay_oz",
        help="Federally designated economically distressed communities eligible for capital-gains tax deferment incentives.",
    )

    if is_counterfactual_mode and needs_sim_prompt:
        st.info(
            "**Counterfactual Simulation Ready:** Click any tract on the map below (or use the Tract Selector) "
            "and click **Apply Probable Fit**, **Apply Dream Catalyst**, or **🚀 Load Simulation** in the "
            "Tract Inspector to focus the map on simulated tracts and spillover halos."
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

    highlighted_halos = set(all_spillover_geoids) if is_counterfactual_mode else set(spillover_geoids)

    try:
        m = folium.Map(location=[map_lat, map_lon], zoom_start=int(round(map_zoom)), tiles="OpenStreetMap")
        colormap = None

        if not filtered_tracts.empty:
            vmin, vmax = compute_percentile_bounds(gdf_mapped[metric_col])
            colormap = cm.LinearColormap(colors=["#B2182B", "#F7F7F7", "#2166AC"], vmin=vmin, vmax=vmax)
            short_metric = "Total Job Growth" if "Total" in base_metric else "High-Wage Job Growth"
            colormap.caption = f"{short_metric} (Clipped 5th–95th Percentile)"

            def style_job_base(feature):
                geoid = str(feature["properties"].get("GEOID"))
                is_selected = geoid == primary_geoid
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

            home_val_alias = get_home_value_tooltip_alias(acs_live, data_config["acs_year"])

            folium.GeoJson(
                filtered_tracts,
                name="Job Growth Heatmap",
                style_function=style_job_base,
                tooltip=folium.features.GeoJsonTooltip(
                    fields=["GEOID", "job_growth", "high_wage_growth", "home_value_display", "Investment_Rating"],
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
                name="Commercial Building Permits",
                radius=15,
                blur=10,
            ).add_to(m)

        if show_high_opp and not gdf_high_opp.empty:
            folium.GeoJson(
                gdf_high_opp,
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
                gdf_high_risk,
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
                gdf_qct,
                name="Low-Income Tracts (HUD QCT)",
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
                name="Federal Opportunity Zones",
                style_function=lambda x: {
                    "color": "#3D2C8D",
                    "weight": 3.5,
                    "fillColor": "#3D2C8D",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Single persistent overlay controls live in the sidebar; no duplicate Folium LayerControl box
        map_output = st_folium(m, width=None, returned_objects=["last_clicked"], height=500)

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
        active_overlays.append(f"Capital Investment Permits ({len(gdf_permits):,})")
    if show_high_opp and not gdf_high_opp.empty:
        active_overlays.append(f"High Opportunity Hubs ({len(gdf_high_opp):,})")
    if show_high_risk and not gdf_high_risk.empty:
        active_overlays.append(f"High-Risk Zones ({len(gdf_high_risk):,})")
    if show_qct and not gdf_qct.empty:
        active_overlays.append(f"HUD QCTs ({len(gdf_qct):,})")
    if show_oz and not gdf_oz.empty:
        active_overlays.append(f"Opportunity Zones ({len(gdf_oz):,})")

    if not filtered_tracts.empty:
        avg_job_growth = filtered_tracts["job_growth"].mean()
        avg_hw_growth = filtered_tracts["high_wage_growth"].mean()
        avg_home_val = filtered_tracts["baseline_home_value"].mean()
        tract_stats_str = (
            f"Average net job growth: {avg_job_growth:+.1f}; average high-wage growth: {avg_hw_growth:+.1f}; "
            f"average estimated home value: ${int(avg_home_val):,}."
        )
    else:
        tract_stats_str = "No census tracts match the active filters."

    overlays_str = ", ".join(active_overlays) if active_overlays else "None"
    econ_summary_text = (
        f"Region: {selected_region}. Objective: {analysis_mode}. Base metric: {base_metric}. "
        f"Displaying {len(filtered_tracts):,} of {len(gdf_mapped):,} Pennsylvania census tracts. "
        f"{tract_stats_str} Active overlays: {overlays_str}. "
        f"Simulated interventions deployed on {len(all_simulated_geoids)} tract(s). "
        f"Currently selected tract: {primary_geoid}."
    )
    render_viz_summary(
        "Pennsylvania Economic & Infrastructure Map Summary",
        econ_summary_text,
        region_label="Pennsylvania Economic and Infrastructure Map Summary",
    )

    with st.expander("📋 Accessible Companion Tract Table", expanded=False):
        tract_search = st.text_input(
            "Filter Companion Tract Table by GEOID or Rating",
            value="",
            key="econ_tract_table_search",
            help="Type a Census Tract GEOID or rating keyword to narrow the companion data table.",
        )
        table_tracts = (
            filtered_tracts[
                ["GEOID", "baseline_jobs", "job_growth", "high_wage_growth", "baseline_home_value", "Investment_Rating"]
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

        render_accessible_table(
            table_tracts,
            caption="Filtered Pennsylvania Census Tracts (Economic & Infrastructure Metrics)",
            columns=["GEOID", "baseline_jobs", "job_growth", "high_wage_growth", "baseline_home_value", "Investment_Rating"],
            column_labels={
                "GEOID": "Tract GEOID",
                "baseline_jobs": f"Baseline Jobs ({data_config['lodes_end_year']})",
                "job_growth": f"Total Job Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
                "high_wage_growth": f"High-Wage Growth ({data_config['lodes_start_year']}-{data_config['lodes_end_year']})",
                "baseline_home_value": "Median Home Value",
                "Investment_Rating": "Investment Rating",
            },
            formatters={
                "baseline_jobs": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
                "job_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
                "high_wage_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
                "baseline_home_value": lambda v: f"${int(v):,}" if pd.notna(v) else "N/A",
            },
            page_size=15,
            key_prefix="econ_tracts_table",
            empty_message="No census tracts match the current filters.",
        )

    # ==========================================
    # --- TRACT INSPECTOR & I-O DASHBOARD ---
    # ==========================================
    st.markdown("---")
    render_heading(f"Interactive Tract Inspector (Selected Tract: {primary_geoid})", level=2, emoji="📍")

    tract_options = []
    tract_labels = {}
    tract_centers = {}
    if not filtered_tracts.empty:
        for _, t_row in filtered_tracts.sort_values("GEOID").iterrows():
            geoid_str = str(t_row["GEOID"])
            tract_options.append(geoid_str)
            tract_labels[geoid_str] = f"Tract {geoid_str} — {t_row.get('Investment_Rating', '')}"
            centroid_pt = t_row.geometry.centroid
            tract_centers[geoid_str] = (float(centroid_pt.y), float(centroid_pt.x))

    if tract_options:
        render_synced_selectbox(
            label="⌨️ Census Tract Selector (Search Filtered Tracts)",
            options=tract_options,
            format_func=lambda g: tract_labels.get(g, f"Tract {g}"),
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            placeholder=f"Current: {primary_geoid} — Type a GEOID or rating to switch tracts...",
            help_text="Keyboard-accessible alternative to clicking census tracts on the map. Selecting a tract highlights and centers it on the map.",
            center_lookup=tract_centers,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
    else:
        st.info("No census tracts match the current filter. Adjust sidebar filters to populate the keyboard tract selector.")

    # --- COMPACT ACTIVE SIMULATION BAR (MULTI-TRACT QUICK ACCESS & CLEAR ALL) ---
    if all_simulated_geoids:
        total_deployed_anchors = sum(
            len(mods) for mods in st.session_state.tract_modifications.values() if mods
        )
        with st.container(border=True):
            bar_col1, bar_col2, bar_col3 = st.columns([2.2, 1.8, 0.9])
            with bar_col1:
                st.markdown(
                    f"**🔮 Active Simulation:** `{len(all_simulated_geoids)}` modified tract(s) · "
                    f"`{total_deployed_anchors}` anchor(s) · `{len(all_spillover_geoids)}` spillover halo tract(s)"
                )
                summary_chips = " | ".join(
                    f"`{g}` ({len(st.session_state.tract_modifications.get(g, []))})"
                    for g in all_simulated_geoids
                )
                st.caption(summary_chips)
            with bar_col2:
                jump_labels = {
                    g: f"Tract {g} ({', '.join(st.session_state.tract_modifications.get(g, []))})"
                    for g in all_simulated_geoids
                }
                jump_idx = all_simulated_geoids.index(primary_geoid) if primary_geoid in all_simulated_geoids else 0
                jump_target = st.selectbox(
                    "Jump to Modified Tract",
                    options=all_simulated_geoids,
                    index=jump_idx,
                    format_func=lambda g: jump_labels.get(g, g),
                    key="sim_bar_jump_select",
                    label_visibility="collapsed",
                )
                if jump_target != primary_geoid:
                    _jump_to_tract(gdf_mapped, jump_target, region_zoom)
                    st.rerun()
            with bar_col3:
                if st.button("🧹 Clear All", key="sim_bar_clear_all", width="stretch"):
                    st.session_state.tract_modifications = {}
                    st.session_state.pop(f"sim_anchors_{primary_geoid}", None)
                    st.session_state.sim_status_message = "Cleared all simulated interventions across all tracts."
                    st.rerun()

    selected_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == primary_geoid]

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j = row_data["baseline_jobs"]
        base_val = row_data["baseline_home_value"]
        is_verified_home_val = bool(row_data["home_value_is_verified"])

        detected_features = []
        active_geom = selected_row.geometry.iloc[0]
        if gdf_infra.empty or not tract_matches_region(primary_geoid, region_cfg):
            tract_infra = fetch_tract_osm_features(active_geom)
        else:
            tract_infra = gdf_infra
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

        likely_anchor, dream_anchor = recommend_anchors(base_j, detected_features)

        col_info, col_controls = st.columns([1, 1.2])

        job_growth_label = get_job_growth_label(data_config["lodes_start_year"], data_config["lodes_end_year"])
        if is_verified_home_val:
            home_value_line = (
                f"- **Median Home Value (ACS {data_config['acs_year']} B25077_001E):** "
                f"`${int(round(base_val)):,}`"
            )
        else:
            home_value_line = (
                f"- **Modeled Home Value Estimate:** `${int(round(base_val)):,}` "
                f"*(fallback — live ACS {data_config['acs_year']} B25077_001E unavailable for this tract)*"
            )

        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({data_config['lodes_end_year']}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )
            render_heading("Existing Infrastructure Context (OSM)", level=3, emoji="🔍")
            if detected_features:
                render_semantic_list([f"✅ Detected: `{feat}`" for feat in detected_features])
            else:
                render_semantic_list(["*No major commercial anchors detected via OpenStreetMap in this specific block.*"])
            st.success(f"**Highly Probable Fit (Based on OSM gaps):** {likely_anchor}")
            st.info(f"**Dream Catalyst Scenario:** {dream_anchor}")

        with col_controls:
            current_mods = list(st.session_state.tract_modifications.get(primary_geoid, []))
            feature_options = list(FEATURE_OPTIONS)
            multiselect_key = f"sim_anchors_{primary_geoid}"
            if multiselect_key not in st.session_state:
                st.session_state[multiselect_key] = current_mods

            st.markdown("**⚡ Quick-Apply Recommended Anchor:**")
            qa_col1, qa_col2 = st.columns(2)
            if qa_col1.button(
                "Apply Probable Fit",
                key=f"apply_likely_{primary_geoid}",
                width="stretch",
                help=f"Deploy '{likely_anchor}' to Tract {primary_geoid}",
            ):
                updated = apply_anchor_to_tract(st.session_state.tract_modifications, primary_geoid, likely_anchor)
                st.session_state[multiselect_key] = updated
                st.session_state.sim_status_message = (
                    f"Simulation loaded for tract {primary_geoid} with {len(updated)} deployed anchor(s)."
                )
                st.rerun()

            if qa_col2.button(
                "Apply Dream Catalyst",
                key=f"apply_dream_{primary_geoid}",
                width="stretch",
                help=f"Deploy '{dream_anchor}' to Tract {primary_geoid}",
            ):
                updated = apply_anchor_to_tract(st.session_state.tract_modifications, primary_geoid, dream_anchor)
                st.session_state[multiselect_key] = updated
                st.session_state.sim_status_message = (
                    f"Simulation loaded for tract {primary_geoid} with {len(updated)} deployed anchor(s)."
                )
                st.rerun()

            with st.form(key=f"sim_form_{primary_geoid}"):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:",
                    options=feature_options,
                    key=multiselect_key,
                )
                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("🚀 Load Simulation", width="stretch")
                clear_sim = c2.form_submit_button("🗑️ Clear Tract", width="stretch")

            if run_sim:
                if selected_adds:
                    st.session_state.tract_modifications[primary_geoid] = list(selected_adds)
                else:
                    st.session_state.tract_modifications.pop(primary_geoid, None)
                st.session_state.sim_status_message = (
                    f"Simulation loaded for tract {primary_geoid} with {len(selected_adds)} deployed anchor(s)."
                )
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications.pop(primary_geoid, None)
                st.session_state[multiselect_key] = []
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

        t1, t2, t3 = st.tabs(["📍 Local Host Impact", "🌊 Regional Halo Impact", "⏳ Temporal Impact Horizon"])

        with t1:
            if not current_mods:
                st.info(
                    f"No anchors are deployed on Tract `{primary_geoid}` yet. "
                    "Click **Apply Probable Fit**, **Apply Dream Catalyst**, or select one or more anchors in the "
                    "**Tract Inspector** above and click **🚀 Load Simulation** to project local capital investment, "
                    "job creation, municipal tax lift, and median home value impact."
                )
            else:
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
                d2.metric(
                    "Total Local Jobs",
                    f"{int(primary_proj_jobs):,}",
                    delta=f"+{int(primary_jobs_created)} net local lift",
                )
                d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
                d4.metric(
                    get_tab1_home_value_label(is_verified_home_val, data_config["acs_year"]),
                    f"${int(round(primary_proj_val)):,}",
                    delta=f"${int(round(primary_proj_val - base_val)):+,} ({tot_housing_pct * 100:+.1f}%)",
                )
                st.markdown("#### I-O Job Creation Breakdown (Direct, Indirect, Induced, Retail & Halo)")
                st.bar_chart(build_io_breakdown_df(projection))

        with t2:
            if not current_mods:
                st.info(
                    f"No regional spillover halo is active for Tract `{primary_geoid}` yet. "
                    "Deploy a recommended or custom anchor in the **Tract Inspector** above to estimate "
                    "neighboring-tract spillover jobs, retail/dining lift, municipal tax revenue, and trade-area radius."
                )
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
                st.markdown("#### Regional Halo Spillover Breakdown")
                st.bar_chart(build_halo_breakdown_df(projection))

        with t3:
            if not current_mods:
                st.info(
                    f"No phased timeline is available for Tract `{primary_geoid}` yet. "
                    "Click **Apply Probable Fit**, **Apply Dream Catalyst**, or choose anchors in the "
                    "**Tract Inspector** above and click **🚀 Load Simulation** to view the multi-year "
                    "development, ramp-up, and maturation horizon."
                )
            else:
                core_sectors = ", ".join(job_categories[:6]) if job_categories else "Mixed Commercial Operations"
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
                    render_heading(f"Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)", level=3)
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

                st.markdown("#### Multi-Year Phased Workforce Trajectory")
                st.area_chart(build_phase_timeline_df(projection))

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
    )


if __name__ == "__main__":
    main()
