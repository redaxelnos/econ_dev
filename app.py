import hashlib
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
from shapely import wkt
from shapely.geometry import Point
from streamlit_folium import st_folium

from a11y_controls import (
    focus_map_on,
    render_map_navigation_controls,
    render_synced_selectbox,
)
from a11y_helpers import (
    inject_a11y_styles,
    mount_live_region,
    render_accessible_table,
    render_heading,
    render_semantic_list,
    render_viz_summary,
)
from lodes_aggregation import aggregate_wac_chunks, build_xwalk_map
from scenario_snapshots import (
    build_scenario_comparison,
    delete_scenario_snapshot,
    export_comparison_csv,
    export_scenarios_json,
    import_scenarios_json,
    load_scenario_snapshot,
    save_scenario_snapshot,
)
from simulation_utils import (
    FEATURE_OPTIONS,
    IO_MATRIX,
    OSM_TAGS,
    build_halo_breakdown_df,
    build_io_breakdown_df,
    build_phase_timeline_df,
    clamp_value,
    compute_multi_tract_spillover,
    compute_percentile_bounds,
    compute_spillover_halo,
    compute_tract_io_projection,
    filter_counterfactual_tracts,
    get_memoized_scenario_exports,
    resolve_region_geoid,
)

logger = logging.getLogger(__name__)

# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

# Cache TTL (24 hours) for all live dataset loaders
CACHE_TTL_SECONDS = 86400

# Fixed Input-Output (I-O) simulation model factors (disclosed in Data Sources and Assumptions)
TOD_SYNERGY_MULTIPLIER = 1.25
LOCAL_CAPTURE_SHARE = 0.40
HALO_CAPTURE_SHARE = 0.60
HALO_TAX_FACTOR = 0.35
HALO_HOUSING_FACTOR = 0.35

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
    lodes_base_url = get_config_value(
        "LODES_BASE_URL", "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
    ).rstrip("/")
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
        "acs_timeout_seconds": _parse_positive_int(
            get_config_value("ACS_TIMEOUT_SECONDS", "15"), 15
        ),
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
        "wprdc_url": get_config_value(
            "WPRDC_URL", "https://data.wprdc.org/api/3/action/datastore_search"
        ),
        "wprdc_resource_id": get_config_value(
            "WPRDC_RESOURCE_ID", "20162fb2-7a09-43c1-b0b3-34e87754d9a8"
        ),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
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
    result["baseline_home_value"] = np.where(
        valid_acs_mask, result["acs_home_value"], modeled_values
    )
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Job-Based Modeled Proxy (Modeled Home Value Estimate)",
    )
    result["home_value_display"] = [
        f"${int(round(val)):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${int(round(val)):,} (Job-Based Proxy — Modeled Home Value Estimate)"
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
    return "Modeled Home Value Estimate (Job-Based Proxy)"


# 1. Federal Data (Pre-indexed Crosswalk & Chunked Aggregation)
@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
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

    df_jobs = pd.merge(
        tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer"
    ).fillna(0)
    df_jobs["baseline_jobs"] = df_jobs["C000_end"]
    df_jobs["C000_21"] = df_jobs["C000_end"]
    df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

    gdf_tracts = gpd.read_file(tiger_tract_url)
    gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(
        tolerance=0.001, preserve_topology=True
    )

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "baseline_jobs", "C000_21"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

    gdf_mapped = add_tract_display_columns(gdf_mapped)
    return gdf_mapped, _utc_now_str()


# 1b. Live Census ACS 5-Year Median Home Value Loader (B25077_001E)
@st.cache_data(ttl=CACHE_TTL_SECONDS)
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
            "acs_year":tr(geoid or "").strip()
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
    result["baseline_home_value"] = np.where(
        valid_acs_mask, result["acs_home_value"], modeled_values
    )
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Job-Based Modeled Proxy (Modeled Home Value Estimate)",
    )
    result["home_value_display"] = [
        f"${int(round(val)):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${int(round(val)):,} (Job-Based Proxy — Modeled Home Value Estimate)"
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
    return "Modeled Home Value Estimate (Job-Based Proxy)"


# 1. Federal Data (Pre-indexed Crosswalk & Chunked Aggregation)
@st.cache_data(ttl=CACHE_TTL_SECONDS)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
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

    df_jobs = pd.merge(
        tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer"
    ).fillna(0)
    df_jobs["baseline_jobs"] = df_jobs["C000_end"]
    df_jobs["C000_21"] = df_jobs["C000_end"]
    df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

    gdf_tracts = gpd.read_file(tiger_tract_url)
    gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(
        tolerance=0.001, preserve_topology=True
    )

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "baseline_jobs", "C000_21"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

    gdf_mapped = add_tract_display_columns(gdf_mapped)
    return gdf_mapped, _utc_now_str()


# 1b. Live Census ACS 5-Year Median Home Value Loader (B25077_001E)
@st.cache_data(ttl=CACHE_TTL_SECONDS)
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
            "acs_year":r, ValueError):
        return default
osm_tags = {
    "amenity": ["bank", "hospital", "childcare", "university", "college", "clinic", "dentist", "pharmacy"],
    "shop": ["supermarket", "mall", "wholesale"],
    "healthcare": ["hospital", "clinic", "center"],
}


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def format_home_value(value) -> str:
    """Format ACS B25077_001E median home value or return an explicit unavailable label."""
    if pd.isna(value) or value <= 0:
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


# --- PURE TRACT SEARCH, FLY-TO & I-O OVERRIDE HELPERS ---
def build_tract_lookup(gdf_mapped):
    """Build a sorted list of GEOID strings and display labels using NAMELSAD, NAME, or GEOID."""
    if gdf_mapped is None or len(gdf_mapped) == 0 or "GEOID" not in gdf_mapped.columns:
        return [], {}

    has_namelsad = "NAMELSAD" in gdf_mapped.columns
    has_name = "NAME" in gdf_mapped.columns

    labels = {}
    for _, row in gdf_mapped.iterrows():
        geoid = str(row["GEOID"]).strip()
        if not geoid:
            continue
        namelsad = row["NAMELSAD"] if has_namelsad else None
        name = row["NAME"] if has_name else None

        if namelsad is not None and pd.notna(namelsad) and str(namelsad).strip():
            labels[geoid] = f"{geoid} — {str(namelsad).strip()}"
        elif name is not None and pd.notna(name) and str(name).strip():
            labels[geoid] = f"{geoid} — Tract {str(name).strip()}"
        else:
            labels[geoid] = geoid

    sorted_geoids = sorted(labels.keys())
    return sorted_geoids, labels


def resolve_tract_fly_to(gdf_mapped, geoid, zoom=14):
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


def compute_baseline_io_totals(selected_anchors, io_matrix):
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
                job_categories.update(["Transit Operations", "Fleet Maintenance", "Civil Engineering"])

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


def compute_modeled_home_value(high_wage_growth: pd.Series, baseline_jobs: pd.Series) -> pd.Series:
    """Job-based modeled home value proxy used when Census ACS B25077_001E is unavailable."""
    estimate = 180000 + (high_wage_growth * 1200) + (baseline_jobs * 45)
    return estimate.clip(lower=95000, upper=650000)


def merge_acs_home_values(gdf_mapped: gpd.GeoDataFrame, acs_result: dict, acs_year: str) -> gpd.GeoDataFrame:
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
    result["baseline_home_value"] = np.where(valid_acs_mask, result["acs_home_value"], modeled_values)
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Job-Based Modeled Proxy (Modeled Home Value Estimate)",
    )
    result["home_value_display"] = [
        f"${int(round(val)):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${int(round(val)):,} (Job-Based Proxy — Modeled Home Value Estimate)"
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
    return "Modeled Home Value Estimate (Job-Based Proxy)"


# 1. Federal Data (Pre-indexed Crosswalk & Chunked Aggregation)
@st.cache_data(ttl=86400)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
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


# 2. Commercial Permit Data (Pittsburgh / Allegheny County)
@st.cache_data(ttl=86400)
def load_permit_data(wprdc_url: str, resource_id: str):
    loaded_at = _utc_now_str()
    params = {"resource_id": resource_id, "q": "COMMERCIAL", "limit": 1000}
    try:
        response = requests.get(wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        response.raise_for_status()
        df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame(), loaded_at
        df_permits["cost"] = pd.to_numeric(df_permits.get("estimated_cost", 0), errors="coerce").fillna(0)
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
    except Exception:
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
                payload = response.json()
                if isinstance(payload, dict) and "error" in payload:
                    break
                features = payload.get("features", []) if isinstance(payload, dict) else []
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
            gdf["Designation"] = (
                "Low-Income Qualified Census Tract (HUD)" if layer_type == "QCT" else "Federal Opportunity Zone"
            )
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


def render_methodology_expander(
    config: dict,
    load_timestamps: dict,
    acs_result: dict,
    verified_tracts_count: int,
    total_tracts_count: int,
) -> None:
    """Render the collapsible Data Sources and Assumptions expander with proxy and I-O disclosures."""
    with st.expander("📚 Data Sources and Assumptions (Methodology)", expanded=False):
        st.markdown("#### 1. Active Dataset Vintages, Endpoints & Cache Freshness")
        st.markdown(
            f"All remote data loaders use `@st.cache_data(ttl={config['cache_ttl_seconds']})` "
            "(24-hour automatic refresh) so switching cities never re-downloads Census job or tract files. "
            "Endpoints can be overridden via environment variables or Streamlit secrets."
        )

        sources_df = pd.DataFrame(
            [
                {
                    "Dataset": "U.S. Census LODES8 Workplace Area Characteristics (Jobs & High-Wage)",
                    "Active Vintage": f"{config['lodes_start_year']}–{config['lodes_end_year']}",
                    "Endpoint / Source": config["lodes_end_wac_url"],
                    "Loaded At": load_timestamps.get("census", "Not loaded"),
                },
                {
                    "Dataset": "U.S. Census TIGER/Line Census Tracts (Pennsylvania)",
                    "Active Vintage": config["tiger_year"],
                    "Endpoint / Source": config["tiger_tract_url"],
                    "Loaded At": load_timestamps.get("census", "Not loaded"),
                },
                {
                    "Dataset": "U.S. Census ACS 5-Year (B25077_001E Median Home Value)",
                    "Active Vintage": config["acs_year"],
                    "Endpoint / Source": config["acs_api_url"],
                    "Loaded At": acs_result.get("loaded_at", "Not loaded"),
                },
                {
                    "Dataset": "HUD Low-Income Qualified Census Tracts",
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
                    "Dataset": "Western PA Regional Data Center Commercial Building Permits (Pittsburgh)",
                    "Active Vintage": f"Resource {config['wprdc_resource_id']}",
                    "Endpoint / Source": config["wprdc_url"],
                    "Loaded At": load_timestamps.get("permits", "Pittsburgh (Allegheny County) only"),
                },
            ]
        )
        st.dataframe(sources_df, width="stretch", hide_index=True)

        st.markdown("#### 2. Home Value Proxy Formula & Provenance Disclosure")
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
            "  `baseline_home_value = clip(180,000 + 1,200 × high_wage_growth + 45 × baseline_jobs, 95,000, 650,000)`.\n"
            "  All modeled values are explicitly labeled as job-based modeled proxies across map tooltips, the Tract Inspector, "
            "and the Local Host Impact tab."
        )

        st.markdown("#### 3. Stylized Input-Output (I-O) Simulation Multipliers & Assumptions")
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
        st.markdown("**Active Stylized Anchor Profiles (29 profiles):**")
        st.dataframe(pd.DataFrame(io_rows), width="stretch", hide_index=True)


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
        with st.expander("🔍 Per-Tract Portfolio Breakdown by Scenario", expanded=False):
            for scen_name in comparison["scenario_names"]:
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
    if "scenario_snapshots" not in st.session_state:
        st.session_state.scenario_snapshots = {}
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

            # Synchronize selected_geoid when region changes BEFORE running spatial intersections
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
            f"**Live Census ACS {data_config['acs_year']} (`B25077_001E`) home value data could not be reached** "
            f"({err_detail}). Displaying the **Job-Based Modeled Home Value Proxy** across map tooltips, "
            "the Tract Inspector, and the Local Host Impact tab. "
            "See **Data Sources and Assumptions** below for the proxy formula."
        )

    # --- SEARCHABLE SIDEBAR TRACT SELECTOR (SYNCED WITH selected_geoid) ---
    sidebar_tract_options = sorted(gdf_mapped["GEOID"].astype(str).tolist()) if not gdf_mapped.empty else []
    sidebar_tract_labels = (
        dict(zip(gdf_mapped["GEOID"].astype(str), gdf_mapped["tract_tooltip_label"].astype(str)))
        if not gdf_mapped.empty
        else {}
    )
    if sidebar_tract_options:
        if str(st.session_state.selected_geoid) not in sidebar_tract_labels:
            st.session_state.selected_geoid = sidebar_tract_options[0]
        if str(st.session_state.selected_geoid) != st.session_state.get("econ_sidebar_tract_synced_geoid"):
            st.session_state["econ_keyboard_tract_selector"] = str(st.session_state.selected_geoid)
            st.session_state["econ_sidebar_tract_synced_geoid"] = str(st.session_state.selected_geoid)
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
        [
            "Full Spectrum View (All Tracts)",
            "Severely Disadvantaged Focus",
            "Turnaround Target Focus",
            "High-Growth Scaling Focus",
            "Counterfactual Simulation",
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

        st.sidebar.markdown("#### Active Simulation Summary")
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
                    style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
                ),
            ).add_to(m)

        sim_group = folium.FeatureGroup(name="Simulated Interventions")
        for geoid, mods in st.session_state.tract_modifications.items():
            if mods:
                tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(geoid)]
                if not tract_geom.empty:
                    centroid = tract_geom.geometry.centroid.iloc[0]
                    t_label = str(tract_geom.iloc[0].get("tract_tooltip_label", f"Tract {geoid}"))
                    marker_desc = f"Simulated intervention marker for {t_label}: {', '.join(mods)}"
                    folium.Marker(
                        location=[centroid.y, centroid.x],
                        popup=f"{t_label}: {', '.join(mods)}",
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
                gdf_oz,
                name="Federal Opportunity Zones",
                style_function=lambda x: {
                    "color": "#3D2C8D",
                    "weight": 3.5,
                    "fillColor": "#3D2C8D",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Single persistent overlay controls live in the sidebar; no duplicate map-canvas layer control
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
        str(selected_row.iloc[0]["tract_display_name"]) if not selected_row.empty else f"Census Tract {primary_geoid}"
    )

    deployed_tract_count = sum(1 for mods in st.session_state.tract_modifications.values() if mods)
    if not filtered_tracts.empty:
        avg_job_growth = filtered_tracts["job_growth"].mean()
        avg_hw_growth = filtered_tracts["high_wage_growth"].mean()
        avg_home_val = filtered_tracts["baseline_home_value"].mean()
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
        table_tracts = filtered_tracts[table_cols].copy() if not filtered_tracts.empty else pd.DataFrame()
        if not table_tracts.empty and tract_search.strip():
            q = tract_search.strip().lower()
            table_tracts = table_tracts[
                table_tracts["tract_display_name"].astype(str).str.lower().str.contains(q, na=False)
                | table_tracts["GEOID"].astype(str).str.lower().str.contains(q, na=False)
                | table_tracts["Investment_Rating"].astype(str).str.lower().str.contains(q, na=False)
            ]
        if not table_tracts.empty:
            table_tracts = table_tracts.sort_values(by=metric_col, ascending=False)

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

    filtered_tract_options = []
    filtered_tract_labels = {}
    filtered_tract_centers = {}
    if not filtered_tracts.empty:
        for _, t_row in filtered_tracts.sort_values("GEOID").iterrows():
            geoid_str = str(t_row["GEOID"])
            t_disp = str(t_row.get("tract_display_name", f"Tract {geoid_str}"))
            filtered_tract_options.append(geoid_str)
            filtered_tract_labels[geoid_str] = (
                f"{t_disp} (GEOID: {geoid_str}) — {t_row.get('Investment_Rating', '')}"
            )
            centroid_pt = t_row.geometry.centroid
            filtered_tract_centers[geoid_str] = (float(centroid_pt.y), float(centroid_pt.x))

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
            center_lookup=filtered_tract_centers,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
    else:
        st.info("No census tracts match the current filter. Adjust sidebar filters to populate the keyboard tract selector.")

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j = row_data["baseline_jobs"]
        base_val = row_data["baseline_home_value"]
        is_verified_home_val = bool(row_data["home_value_is_verified"])

        # Verify loaded OSM regional cache matches the selected tract's county before intersecting
        active_geom = selected_row.geometry.iloc[0]
        if gdf_infra.empty or not tract_matches_region(primary_geoid, region_cfg):
            tract_infra = fetch_tract_osm_features(active_geom)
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

        job_growth_label = get_job_growth_label(data_config["lodes_start_year"], data_config["lodes_end_year"])
        if is_verified_home_val:
            home_value_line = (
                f"- **Median Home Value (ACS {data_config['acs_year']} B25077_001E):** "
                f"`${int(round(base_val)):,}` "
                "*(see Data Sources and Assumptions below)*"
            )
        else:
            home_value_line = (
                f"- **Modeled Home Value Estimate (Job-Based Proxy):** `${int(round(base_val)):,}` "
                "*(synthetic job-based proxy — see Data Sources and Assumptions below)*"
            )

        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({data_config['lodes_end_year']}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )
            render_heading("Existing Community Amenities & Anchors (OpenStreetMap)", level=3, emoji="🔍")
            if detected_features:
                render_semantic_list([f"✅ Detected: `{feat}`" for feat in detected_features])
            else:
                render_semantic_list(["*No major commercial anchors detected via OpenStreetMap in this census tract.*"])
            st.success(f"**Suggested Next Anchor (Based on Local Amenity Gaps):** {likely_anchor}")
            st.info(f"**Long-Term Catalyst Scenario:** {dream_anchor}")

        with col_controls:
            current_mods = st.session_state.tract_modifications.get(primary_geoid, [])
            with st.form(key=f"sim_form_{primary_geoid}"):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:",
                    options=FEATURE_OPTIONS,
                    default=current_mods,
                    help="Pick one or more civic, commercial, or transit investments to simulate in this tract.",
                )
                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("Load Simulation")
                clear_sim = c2.form_submit_button("Clear Tract")

            if run_sim:
                st.session_state.tract_modifications[primary_geoid] = list(selected_adds)
                st.session_state.sim_status_message = (
                    f"Simulation loaded for {selected_display_name} (GEOID {primary_geoid}) "
                    f"with {len(selected_adds)} deployed anchor(s)."
                )
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications[primary_geoid] = []
                st.session_state.sim_status_message = (
                    f"Simulation cleared for {selected_display_name} (GEOID {primary_geoid})."
                )
                st.rerun()

            # --- IN-SESSION SCENARIO SNAPSHOT CONTROLS ---
            render_heading("Scenario Snapshots", level=3, emoji="💾")
            snap_in_col, snap_btn_col = st.columns([2, 1])
            with snap_in_col:
                new_scenario_name = st.text_input(
                    "Scenario Name",
                    placeholder="e.g., Transit Hospital Package",
                    key="new_scenario_name_input",
                    label_visibility="collapsed",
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
                        label_visibility="collapsed",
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
        render_heading("Projected Economic Impact (Stylized Input-Output Model)", level=2, emoji="📊")
        st.caption(
            "Input-Output (I-O) estimates model direct facility jobs, supplier (indirect) jobs, and "
            "worker-spending (induced) jobs using stylized planning multipliers. See **Data Sources and Assumptions** below."
        )

        projection = compute_tract_io_projection(primary_geoid, row_data, current_mods, active_halo)

        if current_mods:
            render_heading("Deployment Feasibility Analysis", level=3, emoji="🎯")
            if projection["plausible_flags"]:
                st.success(f"**Plausible Fit:** {', '.join(projection['plausible_flags'])}")
            if projection["stretch_flags"]:
                st.warning(f"**Stretch Goal:** {', '.join(projection['stretch_flags'])}")
            if projection["dream_flags"]:
                st.error(f"**Dream Scenario:** {', '.join(projection['dream_flags'])}")

        if projection["synergy_active"]:
            st.success("**Transit-Oriented Development Synergy Activated!** Labor pool expands by 25%.")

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
                    "(clip(180,000 + 1,200 × high_wage_growth + 45 × baseline_jobs, 95,000, 650,000)) "
                    "adjusted by stylized housing lift multipliers. See Data Sources and Assumptions below."
                )
            )
            d4.metric(
                get_tab1_home_value_label(is_verified_home_val, data_config["acs_year"]),
                f"${int(round(primary_proj_val)):,}",
                delta=f"${int(round(primary_proj_val - base_val)):+,} ({tot_housing_pct * 100:+.1f}%)",
                help=hv_metric_help,
            )
            if not is_verified_home_val:
                st.caption(
                    "Note: Home values shown above are derived from a job-based modeled proxy, not live sales data. "
                    "Open **Data Sources and Assumptions** below to review the formula and stylized I-O multipliers."
                )
            if current_mods:
                st.markdown("#### Job Creation Breakdown (Direct, Supplier, Worker-Spending, Retail & Halo)")
                st.bar_chart(build_io_breakdown_df(projection))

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
            h4.metric("Secondary Housing Bump", f"+{tot_housing_pct * 100 * HALO_HOUSING_FACTOR:.1f}% avg lift")
            if current_mods:
                st.markdown("#### Regional Halo Spillover Breakdown")
                st.bar_chart(build_halo_breakdown_df(projection))

        with t3:
            if current_mods:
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
            else:
                st.info(
                    "No anchors have been deployed for this tract yet. "
                    "Pick one or more anchors in the **Tract Inspector** above and click **Load Simulation** "
                    "to view the multi-year development, ramp-up, and maturation timeline."
                )

        with t4:
            render_scenario_comparison_tab(gdf_mapped)

        if st.session_state.sim_status_message:
            sim_live_region.announce(st.session_state.sim_status_message)
        else:
            sim_live_region.clear()

        alert_live_region.clear()
        kpi_live_region.announce(
            f"Impact metrics updated for {selected_display_name} (GEOID {primary_geoid}): "
            f"${tot_capex:,}M capital investment, {int(primary_proj_jobs):,} total local jobs "
            f"(+{int(primary_jobs_created)} net local lift), +{int(halo_total_jobs)} regional spillover jobs, "
            f"${tot_tax:,.0f} host municipal tax lift."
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
        export_records, csv_payload, json_payload = get_memoized_scenario_exports(
            session_state=st.session_state,
            gdf_mapped=gdf_mapped,
            tract_modifications=st.session_state.tract_modifications,
            selected_geoid=primary_geoid,
            selected_region=selected_region,
            scope=export_scope,
            precomputed_halos={primary_geoid: active_halo},
            precomputed_projections={primary_geoid: projection},
        )
        file_suffix = f"tract_{primary_geoid}" if export_scope == "active" else f"multi_tract_{len(export_records)}"

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.download_button(
                label="Download Scenario CSV",
                data=csv_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp_col2:
            st.download_button(
                label="Download Scenario JSON",
                data=json_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.json",
                mime="application/json",
                width="stretch",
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
import logging
import os
from datetime import datetime, timezone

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
    render_map_navigation_controls,
    render_synced_selectbox,
)
from a11y_helpers import (
    decorative_icon,
    inject_a11y_styles,
    render_accessible_table,
    render_heading,
    render_viz_summary,
)

logger = logging.getLogger(__name__)

# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
inject_a11y_styles(theme="light")
st.title("Pennsylvania Economic & Infrastructure Gap Analysis")

# --- SESSION STATE INITIALIZATION ---
if "selected_geoid" not in st.session_state:
    st.session_state.selected_geoid = "42003010300"
if "tract_modifications" not in st.session_state:
    st.session_state.tract_modifications = {}

REGIONS = {
    "Statewide View": {"coords": [40.9, -77.6], "zoom": 7, "query": None},
    "Pittsburgh": {
        "coords": [40.4406, -79.9959],
        "zoom": 12,
        "query": "Allegheny County, Pennsylvania, USA",
    },
    "Philadelphia": {
        "coords": [39.9526, -75.1652],
        "zoom": 12,
        "query": "Philadelphia County, Pennsylvania, USA",
    },
    "Harrisburg": {
        "coords": [40.2732, -76.8867],
        "zoom": 13,
        "query": "Dauphin County, Pennsylvania, USA",
    },
    "Allentown": {
        "coords": [40.6023, -75.4714],
        "zoom": 13,
        "query": "Lehigh County, Pennsylvania, USA",
    },
    "Erie": {"coords": [42.1292, -80.0851], "zoom": 13, "query": "Erie County, Pennsylvania, USA"},
    "Scranton": {
        "coords": [41.4090, -75.6624],
        "zoom": 13,
        "query": "Lackawanna County, Pennsylvania, USA",
    },
    "Lancaster": {
        "coords": [40.0379, -76.3055],
        "zoom": 13,
        "query": "Lancaster County, Pennsylvania, USA",
    },
}

selected_region = st.sidebar.selectbox("Select Target Analysis Region", list(REGIONS.keys()))
region_coords = REGIONS[selected_region]["coords"]
region_zoom = REGIONS[selected_region]["zoom"]
region_query = REGIONS[selected_region]["query"]


# 1. Federal Data (Chunked Memory Optimization)
@st.cache_data
def load_census_data():
    base_url = "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
    xwalk = pd.read_csv(f"{base_url}/pa_xwalk.csv.gz", usecols=["tabblk2020", "trct"], dtype=str)

    tract_21, tract_16 = pd.DataFrame(), pd.DataFrame()
    for chunk in pd.read_csv(
        f"{base_url}/wac/pa_wac_S000_JT00_2021.csv.gz",
        usecols=["w_geocode", "C000", "CE03"],
        dtype={"w_geocode": str},
        chunksize=50000,
    ):
        tract_21 = (
            pd.concat(
                [
                    tract_21,
                    chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
                    .groupby("trct")[["C000", "CE03"]]
                    .sum()
                    .reset_index(),
                ]
            )
            .groupby("trct")
            .sum()
            .reset_index()
        )

    for chunk in pd.read_csv(
        f"{base_url}/wac/pa_wac_S000_JT00_2016.csv.gz",
        usecols=["w_geocode", "C000", "CE03"],
        dtype={"w_geocode": str},
        chunksize=50000,
    ):
        tract_16 = (
            pd.concat(
                [
                    tract_16,
                    chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
                    .groupby("trct")[["C000", "CE03"]]
                    .sum()
                    .reset_index(),
                ]
            )
            .groupby("trct")
            .sum()
            .reset_index()
        )

    del xwalk
    df_jobs = pd.merge(tract_21, tract_16, on="trct", suffixes=("_21", "_16"), how="outer").fillna(
        0
    )
    df_jobs["job_growth"] = df_jobs["C000_21"] - df_jobs["C000_16"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_21"] - df_jobs["CE03_16"]

    tiger_url = "https://www2.census.gov/geo/tiger/TIGER2021/TRACT/tl_2021_42_tract.zip"
    gdf_tracts = gpd.read_file(tiger_url)
    gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(
        tolerance=0.001, preserve_topology=True
    )

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "C000_21"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

    np.random.seed(42)
    gdf_mapped["baseline_home_value"] = (
        180000 + (gdf_mapped["high_wage_growth"] * 1200) + (gdf_mapped["C000_21"] * 45)
    )
    gdf_mapped["baseline_home_value"] = gdf_mapped["baseline_home_value"].clip(
        lower=95000, upper=650000
    )
    return gdf_mapped


# 2. Capital Velocity Data
@st.cache_data
def load_permit_data():
    wprdc_url = "https://data.wprdc.org/api/3/action/datastore_search"
    params = {
        "resource_id": "20162fb2-7a09-43c1-b0b3-34e87754d9a8",
        "q": "COMMERCIAL",
        "limit": 1000,
    }
    try:
        response = requests.get(
            wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
        )
        df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame()
        df_permits["cost"] = pd.to_numeric(
            df_permits.get("estimated_cost", 0), errors="coerce"
        ).fillna(0)
        lat_col = "latitude" if "latitude" in df_permits.columns else "y"
        lon_col = "longitude" if "longitude" in df_permits.columns else "x"
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        return gpd.GeoDataFrame(
            df_permits,
            geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
            crs="EPSG:4326",
        )[lambda x: x["cost"] > 0]
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as exc:
        logger.warning("Failed to load permit data: %s", exc)
        return gpd.GeoDataFrame()


# 3. True Polygon OSM Loaders
osm_tags = {
    "amenity": [
        "bank",
        "hospital",
        "childcare",
        "university",
        "college",
        "clinic",
        "dentist",
        "pharmacy",
    ],
    "shop": ["supermarket", "mall", "wholesale"],
    "healthcare": ["hospital", "clinic", "center"],
}


@st.cache_data
def load_osm_regional(query_str):
    if not query_str:
        return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=osm_tags)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as exc:
        logger.warning("Failed to load regional OSM data for %s: %s", query_str, exc)
    return gpd.GeoDataFrame()


@st.cache_data
def load_osm_tract(wkt_polygon):
    from shapely import wkt

    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=osm_tags)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as exc:
        logger.warning("Failed to load tract OSM data: %s", exc)
    return gpd.GeoDataFrame()


# 4. Federal Boundaries
@st.cache_data
def load_federal_boundaries(layer_type):
    url = (
        "https://services6.arcgis.com/zDzo4EZXf1AjkPjO/ArcGIS/rest/services/Qualified_Census_Tracts_2025/FeatureServer/0/query"
        if layer_type == "QCT"
        else "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Opportunity_Zones/FeatureServer/0/query"
    )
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
            response = requests.get(
                url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15
            )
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
        except (KeyError, OSError, TypeError, ValueError, requests.RequestException) as exc:
            logger.warning("Failed to load federal boundaries (%s): %s", layer_type, exc)
            break
    if all_features:
        gdf = gpd.GeoDataFrame.from_features(
            {"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326"
        )
        if not gdf.empty:
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            gdf["Designation"] = (
                "HUD Distressed Area (QCT)" if layer_type == "QCT" else "Federal Opportunity Zone"
            )
            return gdf
    return gpd.GeoDataFrame()


# --- INITIALIZE & LOAD DATA ---
with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
    try:
        gdf_mapped = load_census_data()
        gdf_qct = load_federal_boundaries("QCT")
        gdf_oz = load_federal_boundaries("OZ")
        gdf_permits = load_permit_data() if selected_region == "Pittsburgh" else gpd.GeoDataFrame()

        gdf_infra = load_osm_regional(region_query)
        if gdf_infra.empty and not gdf_mapped.empty:
            active_row = gdf_mapped[gdf_mapped["GEOID"] == st.session_state.selected_geoid]
            if not active_row.empty:
                buffered_wkt = (
                    gpd.GeoSeries([active_row.geometry.iloc[0]], crs="EPSG:4326")
                    .to_crs(epsg=3857)
                    .buffer(500)
                    .to_crs(epsg=4326)
                    .iloc[0]
                    .wkt
                )
                gdf_infra = load_osm_tract(buffered_wkt)
    except (
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as e:
        st.error(f"Failed to load core data: {e}")
        st.stop()

# --- DYNAMIC SPATIAL SPILLOVER HALO CALCULATION ---
halo_radius_m, base_radius_m, spillover_geoids, zone_type, halo_radius_miles = (
    0,
    0,
    [],
    "Unknown",
    0,
)
primary_geoid = st.session_state.selected_geoid
active_mods = st.session_state.tract_modifications.get(primary_geoid, [])

if active_mods:
    for anchor in active_mods:
        if "Large" in anchor:
            base_radius_m = max(base_radius_m, 8046)
        elif "Medium" in anchor:
            base_radius_m = max(base_radius_m, 3218)
        elif "Small" in anchor:
            base_radius_m = max(base_radius_m, 1609)

    if base_radius_m > 0 and not gdf_mapped.empty:
        try:
            active_tract_geom = gdf_mapped[gdf_mapped["GEOID"] == primary_geoid]
            if not active_tract_geom.empty:
                target_geom_3857 = active_tract_geom.to_crs(epsg=3857).geometry.iloc[0]
                tract_area_sqkm = target_geom_3857.area / 1e6
                if tract_area_sqkm < 2.0:
                    zone_type, multiplier = "Dense Urban", 0.70
                elif tract_area_sqkm < 10.0:
                    zone_type, multiplier = "Suburban", 1.0
                elif tract_area_sqkm < 50.0:
                    zone_type, multiplier = "Exurban / Rural", 2.0
                else:
                    zone_type, multiplier = "Deep Rural", 4.0

                halo_radius_m = base_radius_m * multiplier
                halo_radius_miles = round(halo_radius_m / 1609.34, 1)
                buffer_4326 = (
                    gpd.GeoSeries([target_geom_3857], crs="EPSG:3857")
                    .buffer(halo_radius_m)
                    .to_crs(epsg=4326)
                    .iloc[0]
                )
                spillover_geoids = (
                    gdf_mapped[
                        (gdf_mapped.intersects(buffer_4326))
                        & (gdf_mapped["GEOID"] != primary_geoid)
                    ]["GEOID"]
                    .astype(str)
                    .tolist()
                )
        except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            logger.warning(
                "Failed to compute spatial spillover halo for %s: %s", primary_geoid, exc
            )

# --- DIAGNOSTIC EVALUATION ---
qct_ids = (
    set(gdf_qct["GEOID"].astype(str)) if not gdf_qct.empty and "GEOID" in gdf_qct.columns else set()
)
oz_ids = (
    set(gdf_oz["TRACT"].astype(str)) if not gdf_oz.empty and "TRACT" in gdf_oz.columns else set()
)
high_wage_threshold = np.percentile(gdf_mapped["high_wage_growth"].dropna(), 75)


def evaluate_investment_risk(row):
    geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
    is_distressed = (
        (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
    )
    job_str, hw_str = f"Net job change: {int(growth):+d}", f"High-Wage change: {int(high_wage):+d}"
    if growth <= -30:
        return f"Severely Disadvantaged | {job_str} | {hw_str}."
    elif is_distressed:
        return (
            f"High-Risk / Caution | {job_str} | {hw_str}."
            if growth < -10
            else f"Distressed / Stagnant | {job_str} | {hw_str}."
            if growth < 20
            else f"Distressed / High-Growth | {job_str} | {hw_str}."
        )
    else:
        return (
            f"High Opportunity Hub | {job_str} | {hw_str}."
            if (high_wage >= high_wage_threshold and growth > 10)
            else f"Declining Standard Tract | {job_str} | {hw_str}."
            if growth < -10
            else f"Stable | {job_str} | {hw_str}."
        )


gdf_mapped["Investment_Rating"] = gdf_mapped.apply(evaluate_investment_risk, axis=1)

gdf_high_opp = gdf_mapped[
    gdf_mapped["Investment_Rating"].str.contains("High Opportunity", na=False)
].copy()
gdf_high_risk = gdf_mapped[
    gdf_mapped["Investment_Rating"].str.contains("High-Risk", na=False)
].copy()

# --- SIDEBAR ---
st.sidebar.markdown("---")
analysis_mode = st.sidebar.radio(
    "Select Map Objective",
    [
        "Full Spectrum View (All Tracts)",
        "Severely Disadvantaged Focus",
        "Turnaround Target Focus",
        "High-Growth Scaling Focus",
        "Counterfactual Simulation",
    ],
)

base_metric = st.sidebar.radio(
    "Base Heatmap Metric",
    ["Total Job Growth (All Wages)", "High-Wage Job Growth (Exceeding $40k/yr)"],
)
metric_col = "job_growth" if "Total" in base_metric else "high_wage_growth"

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
show_high_opp = st.sidebar.checkbox("High Opportunity Hubs - Neon Yellow", value=default_high_opp)
show_high_risk = st.sidebar.checkbox(
    "High-Risk / Caution Zones - Neon Red", value=default_high_risk
)
show_qct = st.sidebar.checkbox("Distressed Areas (HUD QCT) - Neon Blue", value=default_qct)
show_oz = st.sidebar.checkbox("Opportunity Zones (OZ) - Neon White", value=default_oz)

# --- MAP RENDERING ---
try:
    m = folium.Map(location=region_coords, zoom_start=region_zoom, tiles="OpenStreetMap")
    colormap = None

    if not filtered_tracts.empty:
        global_p5, global_p95 = np.percentile(gdf_mapped[metric_col].dropna(), [5, 95])
        vmin, vmax = (
            min(global_p5, gdf_mapped[metric_col].min()),
            max(global_p95, gdf_mapped[metric_col].max()),
        )
        if vmin == vmax:
            vmax += 1
        colormap = cm.LinearColormap(colors=["#d73027", "#fee08b", "#1a9850"], vmin=vmin, vmax=vmax)
        colormap.caption = f"Net Growth: {base_metric} (Absolute Statewide Scale)"

        def style_job_base(feature):
            geoid = str(feature["properties"].get("GEOID"))
            is_selected = geoid == st.session_state.selected_geoid
            has_mod = (
                geoid in st.session_state.tract_modifications
                and len(st.session_state.tract_modifications[geoid]) > 0
            )
            is_halo = geoid in spillover_geoids

            if has_mod:
                return {
                    "fillColor": "#00FF00",
                    "color": "#000000",
                    "weight": 3.5,
                    "fillOpacity": 0.85,
                }
            elif is_halo:
                return {
                    "fillColor": "#00BFFF",
                    "color": "#00BFFF",
                    "weight": 2.5,
                    "dashArray": "5, 5",
                    "fillOpacity": 0.45,
                }
            elif is_selected:
                return {
                    "fillColor": "#9400D3",
                    "color": "#000000",
                    "weight": 3.5,
                    "fillOpacity": 0.85,
                }
            else:
                return {
                    "fillColor": colormap(feature["properties"][metric_col])
                    if feature["properties"][metric_col] is not None
                    else "transparent",
                    "color": "#333333",
                    "weight": 0.4,
                    "fillOpacity": 0.75,
                }

        # User-Friendly Layer Name 1
        folium.GeoJson(
            filtered_tracts,
            name="Job Creation Heatmap (Census LEHD Net Job Growth)",
            style_function=style_job_base,
            tooltip=folium.features.GeoJsonTooltip(
                fields=[
                    "GEOID",
                    "job_growth",
                    "high_wage_growth",
                    "baseline_home_value",
                    "Investment_Rating",
                ],
                aliases=[
                    "Tract:",
                    "Total Growth:",
                    "High-Wage Growth:",
                    "Est. Home Value:",
                    "Rating:",
                ],
                style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
            ),
        ).add_to(m)

    # User-Friendly Layer Name 2
    sim_group = folium.FeatureGroup(name="Simulated Interventions (Your Deployed Anchors)")
    for geoid, mods in st.session_state.tract_modifications.items():
        if mods:
            tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == geoid]
            if not tract_geom.empty:
                centroid = tract_geom.geometry.centroid.iloc[0]
                marker_desc = (
                    f"Simulated intervention marker for Census Tract {geoid}: {', '.join(mods)}"
                )
                folium.Marker(
                    location=[centroid.y, centroid.x],
                    popup=f"Tract {geoid}: {', '.join(mods)}",
                    tooltip=marker_desc,
                    alt=marker_desc,
                    icon=folium.Icon(color="green", icon="industry", prefix="fa"),
                ).add_to(sim_group)
    sim_group.add_to(m)

    # User-Friendly Layer Name 3
    if show_permits and not gdf_permits.empty:
        HeatMap(
            [[row.geometry.y, row.geometry.x, row["cost"]] for idx, row in gdf_permits.iterrows()],
            name="Capital Investment Density (Recent Commercial Permits)",
            radius=15,
            blur=10,
        ).add_to(m)

    # User-Friendly Layer Names 4 - 7
    if show_high_opp and not gdf_high_opp.empty:
        folium.GeoJson(
            gdf_high_opp,
            name="High Opportunity Hubs (Top 25% Wage Growth Areas)",
            style_function=lambda x: {
                "color": "#FFFF00",
                "weight": 3.0,
                "fillColor": "#FFFF00",
                "fillOpacity": 0.3,
                "dashArray": "2, 2",
            },
        ).add_to(m)
    if show_high_risk and not gdf_high_risk.empty:
        folium.GeoJson(
            gdf_high_risk,
            name="High-Risk / Caution Zones (Declining Distressed Areas)",
            style_function=lambda x: {
                "color": "#FF0055",
                "weight": 3.5,
                "fillColor": "#FF0055",
                "fillOpacity": 0.3,
                "dashArray": "5, 3",
            },
        ).add_to(m)
    if show_qct and not gdf_qct.empty:
        folium.GeoJson(
            gdf_qct,
            name="HUD Qualified Census Tracts (Federal Low-Income Zones)",
            style_function=lambda x: {
                "color": "#00FFFF",
                "weight": 3.5,
                "fillColor": "#00FFFF",
                "fillOpacity": 0.25,
                "dashArray": "4, 4",
            },
        ).add_to(m)
    if show_oz and not gdf_oz.empty:
        folium.GeoJson(
            gdf_oz,
            name="Federal Opportunity Zones (Tax Deferment Eligible)",
            style_function=lambda x: {
                "color": "#FFFFFF",
                "weight": 3.5,
                "fillColor": "#FFFFFF",
                "fillOpacity": 0.25,
            },
        ).add_to(m)

    # Generate the Layer Control Checkbox FIRST...
    folium.LayerControl(collapsed=False).add_to(m)

    # ...And inject the Colormap Legend LAST so it doesn't show up as 'macro_element_div_4'
    if colormap:
        colormap.add_to(m)

    map_output = st_folium(
        m, use_container_width=True, returned_objects=["last_clicked"], height=500
    )

    if map_output and map_output.get("last_clicked"):
        click_lat, click_lng = map_output["last_clicked"]["lat"], map_output["last_clicked"]["lng"]
        containing_tract = gdf_mapped[gdf_mapped.contains(Point(click_lng, click_lat))]
        if not containing_tract.empty:
            clicked_geoid = str(containing_tract.iloc[0]["GEOID"])
            if st.session_state.selected_geoid != clicked_geoid:
                st.session_state.selected_geoid = clicked_geoid
                st.rerun()
except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as e:
    st.error(f"Map Rendering Error: {e!s}")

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
    f"Simulated interventions deployed on {deployed_tract_count} tract(s). "
    f"Currently selected tract: {st.session_state.selected_geoid}."
)
render_viz_summary(
    "Pennsylvania Economic & Infrastructure Map Summary",
    econ_summary_text,
    region_label="Pennsylvania Economic and Infrastructure Map Summary",
)

tract_search = st.text_input(
    "Filter Companion Tract Table by GEOID or Rating",
    value="",
    key="econ_tract_table_search",
    help="Type a Census Tract GEOID or rating keyword to narrow the companion data table.",
)
table_tracts = (
    filtered_tracts[
        [
            "GEOID",
            "C000_21",
            "job_growth",
            "high_wage_growth",
            "baseline_home_value",
            "Investment_Rating",
        ]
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
    columns=[
        "GEOID",
        "C000_21",
        "job_growth",
        "high_wage_growth",
        "baseline_home_value",
        "Investment_Rating",
    ],
    column_labels={
        "GEOID": "Tract GEOID",
        "C000_21": "Baseline Jobs (2021)",
        "job_growth": "Total Job Growth (16-21)",
        "high_wage_growth": "High-Wage Growth (16-21)",
        "baseline_home_value": "Est. Home Value",
        "Investment_Rating": "Investment Rating",
    },
    formatters={
        "C000_21": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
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
render_heading(
    f"Interactive Tract Inspector (Selected Tract: {st.session_state.selected_geoid})",
    level=3,
    emoji="📍",
)

selector_source = filtered_tracts if not filtered_tracts.empty else gdf_mapped
tract_geoids = selector_source["GEOID"].astype(str).tolist()
if str(st.session_state.selected_geoid) not in tract_geoids and str(
    st.session_state.selected_geoid
) in set(gdf_mapped["GEOID"].astype(str)):
    tract_geoids.insert(0, str(st.session_state.selected_geoid))

tract_label_map = {}
for _, trow in gdf_mapped[gdf_mapped["GEOID"].astype(str).isin(tract_geoids)].iterrows():
    gid = str(trow["GEOID"])
    rating_short = str(trow["Investment_Rating"]).split("|")[0].strip()
    tract_label_map[gid] = (
        f"Tract {gid} — {rating_short} (Job Growth: {int(trow['job_growth']):+d})"
    )

if tract_geoids:
    current_idx = (
        tract_geoids.index(str(st.session_state.selected_geoid))
        if str(st.session_state.selected_geoid) in tract_geoids
        else 0
    )
    chosen_geoid = st.selectbox(
        "Select Census Tract to Inspect (Keyboard & Screen Reader Selector)",
        options=tract_geoids,
        index=current_idx,
        format_func=lambda gid: tract_label_map.get(gid, f"Tract {gid}"),
        key="econ_keyboard_tract_selector",
        help="Use keyboard arrows and Enter to select any filtered census tract without clicking on the map.",
    )
    if chosen_geoid != st.session_state.selected_geoid:
        st.session_state.selected_geoid = chosen_geoid
        st.rerun()

selected_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == st.session_state.selected_geoid]

if not selected_row.empty:
    row_data = selected_row.iloc[0]
    base_j, base_val = row_data["C000_21"], row_data["baseline_home_value"]

    detected_features = []
    if not gdf_infra.empty:
        active_geom = selected_row.geometry.iloc[0]
        local_infra = gdf_infra[gdf_infra.intersects(active_geom)]
        for _, row in local_infra.iterrows():
            val = row.get("amenity") or row.get("healthcare") or row.get("shop")
            if pd.notna(val):
                detected_features.append(str(val).replace("_", " ").title())
    detected_features = list(set(detected_features))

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

    has_med = any(
        x in detected_features for x in ["Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"]
    )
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

    with col_info:
        st.markdown(
            f"- **Baseline Jobs:** `{int(base_j):,}`\n- **Job Growth (16-21):** `{jg:+d}` (:{trend_color}[{trend_word}])\n- **Est. Home Value:** `${int(base_val):,}`"
        )
        st.markdown(
            f"{decorative_icon('🔍')} **Existing Infrastructure Context (OSM):**",
            unsafe_allow_html=True,
        )
        if detected_features:
            for feat in detected_features:
                st.markdown(f"- {decorative_icon('✅')} Detected: `{feat}`", unsafe_allow_html=True)
        else:
            st.markdown(
                "- *No major commercial anchors detected via OpenStreetMap in this specific block.*"
            )
        st.success(f"**Highly Probable Fit (Based on OSM gaps):** {likely_anchor}")
        st.info(f"**Dream Catalyst Scenario:** {dream_anchor}")

    with col_controls:
        current_mods = st.session_state.tract_modifications.get(st.session_state.selected_geoid, [])
        feature_options = [
            "Small / Community-Scale Hospital / Medical Center",
            "Medium / Regional-Scale Hospital / Medical Center",
            "Large / Enterprise Mega-Scale Hospital / Medical Center",
            "Small / Community-Scale Grocery Store / Supermarket",
            "Medium / Regional-Scale Grocery Store / Supermarket",
            "Large / Enterprise Mega-Scale Grocery Store / Supermarket",
            "Small / Community-Scale College / University",
            "Medium / Regional-Scale College / University",
            "Large / Enterprise Mega-Scale College / University",
            "Small / Community-Scale Fulfillment / Logistics Hub",
            "Medium / Regional-Scale Fulfillment / Logistics Hub",
            "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub",
            "Small / Community-Scale Bank / Financial Institution",
            "Medium / Regional-Scale Bank / Financial Institution",
            "Large / Enterprise Mega-Scale Bank / Financial Institution",
            "Small / Community-Scale Childcare Facility",
            "Medium / Regional-Scale Childcare Facility",
            "Large / Enterprise Mega-Scale Childcare Facility",
            "Small / Community-Scale Advanced Manufacturing",
            "Medium / Regional-Scale Advanced Manufacturing",
            "Large / Enterprise Mega-Scale Advanced Manufacturing",
            "Small / Community-Scale Tech / R&D Campus",
            "Medium / Regional-Scale Tech / R&D Campus",
            "Large / Enterprise Mega-Scale Tech / R&D Campus",
            "Small / Community EV Charging & Micro-Grid Hub",
            "Medium / Regional Complete Streets & Pedestrianization",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
            "Large / Enterprise Smart Freight Corridor",
            "Large / Enterprise High-Speed Rail & Transit Hub",
        ]

        with st.form(key=f"sim_form_{st.session_state.selected_geoid}"):
            selected_adds = st.multiselect(
                "Select Anchors to Deploy:", options=feature_options, default=current_mods
            )
            c1, c2 = st.columns([1, 1])
            run_sim = c1.form_submit_button("Load Simulation")
            clear_sim = c2.form_submit_button("Clear Tract")

        if run_sim:
            st.session_state.tract_modifications[st.session_state.selected_geoid] = selected_adds
            st.rerun()
        if clear_sim:
            st.session_state.tract_modifications[st.session_state.selected_geoid] = []
            st.rerun()

    # --- I-O MATH ---
    st.markdown("---")
    render_heading("Projected Input-Output (I-O) Impact", level=3, emoji="📊")

    io_matrix = {
        "Small / Community-Scale Hospital / Medical Center": {
            "capex": 15,
            "const": 45,
            "direct": 50,
            "indirect": 15,
            "induced": 20,
            "tax": 450000,
            "retail": 12,
            "housing": 0.025,
        },
        "Medium / Regional-Scale Hospital / Medical Center": {
            "capex": 150,
            "const": 400,
            "direct": 300,
            "indirect": 120,
            "induced": 150,
            "tax": 3500000,
            "retail": 75,
            "housing": 0.080,
        },
        "Large / Enterprise Mega-Scale Hospital / Medical Center": {
            "capex": 500,
            "const": 1400,
            "direct": 700,
            "indirect": 350,
            "induced": 420,
            "tax": 12000000,
            "retail": 190,
            "housing": 0.160,
        },
        "Small / Community-Scale Grocery Store / Supermarket": {
            "capex": 2,
            "const": 10,
            "direct": 25,
            "indirect": 6,
            "induced": 10,
            "tax": 60000,
            "retail": 5,
            "housing": 0.015,
        },
        "Medium / Regional-Scale Grocery Store / Supermarket": {
            "capex": 18,
            "const": 50,
            "direct": 90,
            "indirect": 28,
            "induced": 35,
            "tax": 280000,
            "retail": 22,
            "housing": 0.045,
        },
        "Large / Enterprise Mega-Scale Grocery Store / Supermarket": {
            "capex": 45,
            "const": 120,
            "direct": 210,
            "indirect": 75,
            "induced": 85,
            "tax": 750000,
            "retail": 55,
            "housing": 0.075,
        },
        "Small / Community-Scale College / University": {
            "capex": 40,
            "const": 110,
            "direct": 120,
            "indirect": 45,
            "induced": 70,
            "tax": 150000,
            "retail": 40,
            "housing": 0.050,
        },
        "Medium / Regional-Scale College / University": {
            "capex": 180,
            "const": 500,
            "direct": 350,
            "indirect": 160,
            "induced": 240,
            "tax": 600000,
            "retail": 120,
            "housing": 0.100,
        },
        "Large / Enterprise Mega-Scale College / University": {
            "capex": 600,
            "const": 1800,
            "direct": 800,
            "indirect": 420,
            "induced": 650,
            "tax": 2200000,
            "retail": 320,
            "housing": 0.180,
        },
        "Small / Community-Scale Fulfillment / Logistics Hub": {
            "capex": 25,
            "const": 70,
            "direct": 75,
            "indirect": 30,
            "induced": 25,
            "tax": 400000,
            "retail": 14,
            "housing": 0.020,
        },
        "Medium / Regional-Scale Fulfillment / Logistics Hub": {
            "capex": 120,
            "const": 350,
            "direct": 250,
            "indirect": 115,
            "induced": 90,
            "tax": 1800000,
            "retail": 50,
            "housing": 0.060,
        },
        "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub": {
            "capex": 350,
            "const": 1000,
            "direct": 500,
            "indirect": 260,
            "induced": 190,
            "tax": 4500000,
            "retail": 110,
            "housing": 0.110,
        },
        "Small / Community-Scale Bank / Financial Institution": {
            "capex": 2,
            "const": 8,
            "direct": 6,
            "indirect": 2,
            "induced": 3,
            "tax": 25000,
            "retail": 1,
            "housing": 0.005,
        },
        "Medium / Regional-Scale Bank / Financial Institution": {
            "capex": 10,
            "const": 30,
            "direct": 22,
            "indirect": 8,
            "induced": 10,
            "tax": 150000,
            "retail": 4,
            "housing": 0.020,
        },
        "Large / Enterprise Mega-Scale Bank / Financial Institution": {
            "capex": 75,
            "const": 250,
            "direct": 180,
            "indirect": 75,
            "induced": 90,
            "tax": 1200000,
            "retail": 25,
            "housing": 0.055,
        },
        "Small / Community-Scale Childcare Facility": {
            "capex": 0.3,
            "const": 3,
            "direct": 8,
            "indirect": 2,
            "induced": 3,
            "tax": 8000,
            "retail": 2,
            "housing": 0.010,
        },
        "Medium / Regional-Scale Childcare Facility": {
            "capex": 2,
            "const": 15,
            "direct": 28,
            "indirect": 8,
            "induced": 12,
            "tax": 45000,
            "retail": 6,
            "housing": 0.025,
        },
        "Large / Enterprise Mega-Scale Childcare Facility": {
            "capex": 8,
            "const": 40,
            "direct": 85,
            "indirect": 25,
            "induced": 35,
            "tax": 180000,
            "retail": 18,
            "housing": 0.050,
        },
        "Small / Community-Scale Advanced Manufacturing": {
            "capex": 20,
            "const": 60,
            "direct": 40,
            "indirect": 35,
            "induced": 20,
            "tax": 200000,
            "retail": 8,
            "housing": 0.030,
        },
        "Medium / Regional-Scale Advanced Manufacturing": {
            "capex": 85,
            "const": 250,
            "direct": 180,
            "indirect": 160,
            "induced": 85,
            "tax": 900000,
            "retail": 35,
            "housing": 0.075,
        },
        "Large / Enterprise Mega-Scale Advanced Manufacturing": {
            "capex": 400,
            "const": 1100,
            "direct": 600,
            "indirect": 550,
            "induced": 320,
            "tax": 3800000,
            "retail": 140,
            "housing": 0.140,
        },
        "Small / Community-Scale Tech / R&D Campus": {
            "capex": 12,
            "const": 35,
            "direct": 60,
            "indirect": 15,
            "induced": 45,
            "tax": 350000,
            "retail": 18,
            "housing": 0.040,
        },
        "Medium / Regional-Scale Tech / R&D Campus": {
            "capex": 80,
            "const": 220,
            "direct": 300,
            "indirect": 80,
            "induced": 240,
            "tax": 1600000,
            "retail": 90,
            "housing": 0.110,
        },
        "Large / Enterprise Mega-Scale Tech / R&D Campus": {
            "capex": 300,
            "const": 850,
            "direct": 950,
            "indirect": 260,
            "induced": 750,
            "tax": 5500000,
            "retail": 280,
            "housing": 0.210,
        },
        "Small / Community EV Charging & Micro-Grid Hub": {
            "capex": 5,
            "const": 15,
            "direct": 5,
            "indirect": 5,
            "induced": 5,
            "tax": 40000,
            "retail": 10,
            "housing": 0.015,
        },
        "Medium / Regional Complete Streets & Pedestrianization": {
            "capex": 45,
            "const": 150,
            "direct": 20,
            "indirect": 15,
            "induced": 50,
            "tax": 800000,
            "retail": 350,
            "housing": 0.060,
        },
        "Medium / Regional Bus Rapid Transit (BRT) Corridor": {
            "capex": 120,
            "const": 400,
            "direct": 150,
            "indirect": 60,
            "induced": 90,
            "tax": 1500000,
            "retail": 200,
            "housing": 0.080,
        },
        "Large / Enterprise Smart Freight Corridor": {
            "capex": 600,
            "const": 1800,
            "direct": 150,
            "indirect": 800,
            "induced": 200,
            "tax": 5000000,
            "retail": 100,
            "housing": 0.050,
        },
        "Large / Enterprise High-Speed Rail & Transit Hub": {
            "capex": 800,
            "const": 2500,
            "direct": 400,
            "indirect": 200,
            "induced": 300,
            "tax": 8000000,
            "retail": 500,
            "housing": 0.250,
        },
    }

    (
        tot_capex,
        tot_const,
        tot_direct,
        tot_indirect,
        tot_induced,
        tot_tax,
        tot_retail,
        tot_housing_pct,
    ) = 0, 0, 0, 0, 0, 0, 0, 0.0
    has_commercial, has_transit, max_build_years = False, False, 1
    job_categories = set()

    if current_mods:
        dream_flags, stretch_flags, plausible_flags = [], [], []

        for anchor_name in current_mods:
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
                    job_categories.update(
                        ["Clinical Healthcare", "Medical Admin", "Facilities Ops"]
                    )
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
                tot_capex += d["capex"]
                tot_const += d["const"]
                tot_direct += d["direct"]
                tot_indirect += d["indirect"]
                tot_induced += d["induced"]
                tot_tax += d["tax"]
                tot_retail += d["retail"]
                tot_housing_pct += d["housing"]

        render_heading("Deployment Feasibility Analysis", level=4, emoji="🎯")
        if plausible_flags:
            st.success(f"**Plausible Fit:** {', '.join(plausible_flags)}")
        if stretch_flags:
            st.warning(f"**Stretch Goal:** {', '.join(stretch_flags)}")
        if dream_flags:
            st.error(f"**Dream Scenario:** {', '.join(dream_flags)}")

    synergy_active = has_commercial and has_transit
    synergy_multiplier = 1.25 if synergy_active else 1.0

    if synergy_active:
        st.success(
            "**Transit-Oriented Development (TOD) Synergy Activated!** Labor pool expands by 25%."
        )

    tot_direct = int(tot_direct * synergy_multiplier)
    tot_indirect = int(tot_indirect * synergy_multiplier)
    tot_induced = int(tot_induced * synergy_multiplier)
    tot_retail = int(tot_retail * synergy_multiplier)
    tot_tax = int(tot_tax * synergy_multiplier)
    tot_housing_pct = tot_housing_pct * synergy_multiplier

    local_capture, halo_capture = 0.40, 0.60
    primary_indirect, primary_induced, primary_retail = (
        tot_indirect * local_capture,
        tot_induced * local_capture,
        tot_retail * local_capture,
    )
    primary_jobs_created = tot_direct + primary_indirect + primary_induced + primary_retail
    primary_proj_jobs = base_j + primary_jobs_created
    primary_proj_val = base_val * (1 + tot_housing_pct)

    halo_indirect, halo_induced, halo_retail = (
        tot_indirect * halo_capture,
        tot_induced * halo_capture,
        tot_retail * halo_capture,
    )
    halo_total_jobs = halo_indirect + halo_induced + halo_retail
    halo_tax = tot_tax * 0.35

    t1, t2, t3 = st.tabs(["Local Host Impact", "Regional Halo Impact", "Temporal Impact Horizon"])

    with t1:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
        d2.metric(
            "Total Local Jobs",
            f"{int(primary_proj_jobs):,}",
            delta=f"+{int(primary_jobs_created)} net local lift",
        )
        d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
        d4.metric(
            "Est. Host Median Home Value",
            f"${int(primary_proj_val):,}",
            delta=f"${int(primary_proj_val - base_val):+,} ({tot_housing_pct * 100:+.1f}%)",
        )

    with t2:
        if current_mods:
            st.info(
                f"The model detected a **{zone_type}** topology, dynamically adjusting the trade area radius to **{halo_radius_miles} miles**."
            )
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Spillover Job Creation", f"+{int(halo_total_jobs)} jobs")
        h2.metric("Halo Retail/Dining Lift", f"+{int(halo_retail)} service jobs")
        h3.metric("Halo Municipal Tax Lift", f"+${halo_tax:,.0f}")
        h4.metric("Secondary Housing Bump", f"+{tot_housing_pct * 100 * 0.35:.1f}% avg lift")

    with t3:
        if current_mods:
            core_sectors = (
                ", ".join(list(job_categories)[:6])
                if job_categories
                else "Mixed Commercial Operations"
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"#### Phase 1: Years 0 - {max_build_years} (Development)")
                st.markdown(
                    "- **Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering."
                )
                st.markdown(f"- **Construction Jobs:** {tot_const:,} (Temporary Peak)")
                st.markdown(f"- **CapEx Deployed:** ${tot_capex}M")
            with c2:
                st.markdown(
                    f"#### Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)"
                )
                st.markdown(
                    f"- **Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**."
                )
                st.markdown(f"- **Direct Hiring:** {tot_direct:,} jobs")
                st.markdown(f"- **Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})")
            with c3:
                st.markdown(f"#### Phase 3: Years {max_build_years + 4}+ (Maturation)")
                st.markdown(
                    f"- **Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services."
                )
                st.markdown(
                    f"- **Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs."
                )
                st.markdown(f"- **Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.")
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

REGIONS = {
    "Statewide View": {"coords": [40.9, -77.6], "zoom": 7, "query": None},
    "Pittsburgh": {
        "coords": [40.4406, -79.9959],
        "zoom": 12,
        "query": "Allegheny County, Pennsylvania, USA",
    },
    "Philadelphia": {
        "coords": [39.9526, -75.1652],
        "zoom": 12,
        "query": "Philadelphia County, Pennsylvania, USA",
    },
    "Harrisburg": {
        "coords": [40.2732, -76.8867],
        "zoom": 13,
        "query": "Dauphin County, Pennsylvania, USA",
    },
    "Allentown": {
        "coords": [40.6023, -75.4714],
        "zoom": 13,
        "query": "Lehigh County, Pennsylvania, USA",
    },
    "Erie": {"coords": [42.1292, -80.0851], "zoom": 13, "query": "Erie County, Pennsylvania, USA"},
    "Scranton": {
        "coords": [41.4090, -75.6624],
        "zoom": 13,
        "query": "Lackawanna County, Pennsylvania, USA",
    },
    "Lancaster": {
        "coords": [40.0379, -76.3055],
        "zoom": 13,
        "query": "Lancaster County, Pennsylvania, USA",
    },
}

# 29 illustrative anchor profiles used by the I-O scenario simulator
IO_MATRIX = {
    "Small / Community-Scale Hospital / Medical Center": {
        "capex": 15,
        "const": 45,
        "direct": 50,
        "indirect": 15,
        "induced": 20,
        "tax": 450000,
        "retail": 12,
        "housing": 0.025,
    },
    "Medium / Regional-Scale Hospital / Medical Center": {
        "capex": 150,
        "const": 400,
        "direct": 300,
        "indirect": 120,
        "induced": 150,
        "tax": 3500000,
        "retail": 75,
        "housing": 0.080,
    },
    "Large / Enterprise Mega-Scale Hospital / Medical Center": {
        "capex": 500,
        "const": 1400,
        "direct": 700,
        "indirect": 350,
        "induced": 420,
        "tax": 12000000,
        "retail": 190,
        "housing": 0.160,
    },
    "Small / Community-Scale Grocery Store / Supermarket": {
        "capex": 2,
        "const": 10,
        "direct": 25,
        "indirect": 6,
        "induced": 10,
        "tax": 60000,
        "retail": 5,
        "housing": 0.015,
    },
    "Medium / Regional-Scale Grocery Store / Supermarket": {
        "capex": 18,
        "const": 50,
        "direct": 90,
        "indirect": 28,
        "induced": 35,
        "tax": 280000,
        "retail": 22,
        "housing": 0.045,
    },
    "Large / Enterprise Mega-Scale Grocery Store / Supermarket": {
        "capex": 45,
        "const": 120,
        "direct": 210,
        "indirect": 75,
        "induced": 85,
        "tax": 750000,
        "retail": 55,
        "housing": 0.075,
    },
    "Small / Community-Scale College / University": {
        "capex": 40,
        "const": 110,
        "direct": 120,
        "indirect": 45,
        "induced": 70,
        "tax": 150000,
        "retail": 40,
        "housing": 0.050,
    },
    "Medium / Regional-Scale College / University": {
        "capex": 180,
        "const": 500,
        "direct": 350,
        "indirect": 160,
        "induced": 240,
        "tax": 600000,
        "retail": 120,
        "housing": 0.100,
    },
    "Large / Enterprise Mega-Scale College / University": {
        "capex": 600,
        "const": 1800,
        "direct": 800,
        "indirect": 420,
        "induced": 650,
        "tax": 2200000,
        "retail": 320,
        "housing": 0.180,
    },
    "Small / Community-Scale Fulfillment / Logistics Hub": {
        "capex": 25,
        "const": 70,
        "direct": 75,
        "indirect": 30,
        "induced": 25,
        "tax": 400000,
        "retail": 14,
        "housing": 0.020,
    },
    "Medium / Regional-Scale Fulfillment / Logistics Hub": {
        "capex": 120,
        "const": 350,
        "direct": 250,
        "indirect": 115,
        "induced": 90,
        "tax": 1800000,
        "retail": 50,
        "housing": 0.060,
    },
    "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub": {
        "capex": 350,
        "const": 1000,
        "direct": 500,
        "indirect": 260,
        "induced": 190,
        "tax": 4500000,
        "retail": 110,
        "housing": 0.110,
    },
    "Small / Community-Scale Bank / Financial Institution": {
        "capex": 2,
        "const": 8,
        "direct": 6,
        "indirect": 2,
        "induced": 3,
        "tax": 25000,
        "retail": 1,
        "housing": 0.005,
    },
    "Medium / Regional-Scale Bank / Financial Institution": {
        "capex": 10,
        "const": 30,
        "direct": 22,
        "indirect": 8,
        "induced": 10,
        "tax": 150000,
        "retail": 4,
        "housing": 0.020,
    },
    "Large / Enterprise Mega-Scale Bank / Financial Institution": {
        "capex": 75,
        "const": 250,
        "direct": 180,
        "indirect": 75,
        "induced": 90,
        "tax": 1200000,
        "retail": 25,
        "housing": 0.055,
    },
    "Small / Community-Scale Childcare Facility": {
        "capex": 0.3,
        "const": 3,
        "direct": 8,
        "indirect": 2,
        "induced": 3,
        "tax": 8000,
        "retail": 2,
        "housing": 0.010,
    },
    "Medium / Regional-Scale Childcare Facility": {
        "capex": 2,
        "const": 15,
        "direct": 28,
        "indirect": 8,
        "induced": 12,
        "tax": 45000,
        "retail": 6,
        "housing": 0.025,
    },
    "Large / Enterprise Mega-Scale Childcare Facility": {
        "capex": 8,
        "const": 40,
        "direct": 85,
        "indirect": 25,
        "induced": 35,
        "tax": 180000,
        "retail": 18,
        "housing": 0.050,
    },
    "Small / Community-Scale Advanced Manufacturing": {
        "capex": 20,
        "const": 60,
        "direct": 40,
        "indirect": 35,
        "induced": 20,
        "tax": 200000,
        "retail": 8,
        "housing": 0.030,
    },
    "Medium / Regional-Scale Advanced Manufacturing": {
        "capex": 85,
        "const": 250,
        "direct": 180,
        "indirect": 160,
        "induced": 85,
        "tax": 900000,
        "retail": 35,
        "housing": 0.075,
    },
    "Large / Enterprise Mega-Scale Advanced Manufacturing": {
        "capex": 400,
        "const": 1100,
        "direct": 600,
        "indirect": 550,
        "induced": 320,
        "tax": 3800000,
        "retail": 140,
        "housing": 0.140,
    },
    "Small / Community-Scale Tech / R&D Campus": {
        "capex": 12,
        "const": 35,
        "direct": 60,
        "indirect": 15,
        "induced": 45,
        "tax": 350000,
        "retail": 18,
        "housing": 0.040,
    },
    "Medium / Regional-Scale Tech / R&D Campus": {
        "capex": 80,
        "const": 220,
        "direct": 300,
        "indirect": 80,
        "induced": 240,
        "tax": 1600000,
        "retail": 90,
        "housing": 0.110,
    },
    "Large / Enterprise Mega-Scale Tech / R&D Campus": {
        "capex": 300,
        "const": 850,
        "direct": 950,
        "indirect": 260,
        "induced": 750,
        "tax": 5500000,
        "retail": 280,
        "housing": 0.210,
    },
    "Small / Community EV Charging & Micro-Grid Hub": {
        "capex": 5,
        "const": 15,
        "direct": 5,
        "indirect": 5,
        "induced": 5,
        "tax": 40000,
        "retail": 10,
        "housing": 0.015,
    },
    "Medium / Regional Complete Streets & Pedestrianization": {
        "capex": 45,
        "const": 150,
        "direct": 20,
        "indirect": 15,
        "induced": 50,
        "tax": 800000,
        "retail": 350,
        "housing": 0.060,
    },
    "Medium / Regional Bus Rapid Transit (BRT) Corridor": {
        "capex": 120,
        "const": 400,
        "direct": 150,
        "indirect": 60,
        "induced": 90,
        "tax": 1500000,
        "retail": 200,
        "housing": 0.080,
    },
    "Large / Enterprise Smart Freight Corridor": {
        "capex": 600,
        "const": 1800,
        "direct": 150,
        "indirect": 800,
        "induced": 200,
        "tax": 5000000,
        "retail": 100,
        "housing": 0.050,
    },
    "Large / Enterprise High-Speed Rail & Transit Hub": {
        "capex": 800,
        "const": 2500,
        "direct": 400,
        "indirect": 200,
        "induced": 300,
        "tax": 8000000,
        "retail": 500,
        "housing": 0.250,
    },
}

OSM_TAGS = {
    "amenity": [
        "bank",
        "hospital",
        "childcare",
        "university",
        "college",
        "clinic",
        "dentist",
        "pharmacy",
    ],
    "shop": ["supermarket", "mall", "wholesale"],
    "healthcare": ["hospital", "clinic", "center"],
}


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
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Streamlit secret lookup skipped for %s: %s", key, exc)

    return default


def _parse_positive_int(raw_val: str, default: int) -> int:
    try:
        parsed = int(raw_val)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def build_data_config() -> dict:
    """Centralized dataset vintages and endpoint URLs with env var / st.secrets overrides."""
    lodes_base_url = get_config_value(
        "LODES_BASE_URL", "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
    ).rstrip("/")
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
        "acs_timeout_seconds": _parse_positive_int(
            get_config_value("ACS_TIMEOUT_SECONDS", "15"), 15
        ),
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
        "wprdc_url": get_config_value(
            "WPRDC_URL", "https://data.wprdc.org/api/3/action/datastore_search"
        ),
        "wprdc_resource_id": get_config_value(
            "WPRDC_RESOURCE_ID", "20162fb2-7a09-43c1-b0b3-34e87754d9a8"
        ),
        "cache_ttl_seconds": CACHE_TTL_SECONDS,
    }


def compute_modeled_home_value(high_wage_growth: pd.Series, baseline_jobs: pd.Series) -> pd.Series:
    """Fallback linear home value estimate used only when Census ACS B25077_001E is unavailable."""
    estimate = 180000 + (high_wage_growth * 1200) + (baseline_jobs * 45)
    return estimate.clip(lower=95000, upper=650000)


def merge_acs_home_values(
    gdf_mapped: gpd.GeoDataFrame, acs_result: dict, acs_year: str
) -> gpd.GeoDataFrame:
    """Merge live ACS B25077_001E median home values into gdf_mapped with explicit fallback labeling."""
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
    result["baseline_home_value"] = np.where(
        valid_acs_mask, result["acs_home_value"], modeled_values
    )
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Modeled Home Value Estimate",
    )
    result["home_value_display"] = [
        f"${round(val):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${round(val):,} (Modeled Home Value Estimate)"
        for val, verified in zip(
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
    return "Modeled Home Value Estimate"


# 1. Federal Data (Chunked Memory Optimization)
@st.cache_data(ttl=86400)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
    xwalk = pd.read_csv(xwalk_url, usecols=["tabblk2020", "trct"], dtype=str)

    tract_end, tract_start = pd.DataFrame(), pd.DataFrame()
    for chunk in pd.read_csv(
        end_wac_url,
        usecols=["w_geocode", "C000", "CE03"],
        dtype={"w_geocode": str},
        chunksize=50000,
    ):
        tract_end = (
            pd.concat(
                [
                    tract_end,
                    chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
                    .groupby("trct")[["C000", "CE03"]]
                    .sum()
                    .reset_index(),
                ]
            )
            .groupby("trct")
            .sum()
            .reset_index()
        )

    for chunk in pd.read_csv(
        start_wac_url,
        usecols=["w_geocode", "C000", "CE03"],
        dtype={"w_geocode": str},
        chunksize=50000,
    ):
        tract_start = (
            pd.concat(
                [
                    tract_start,
                    chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
                    .groupby("trct")[["C000", "CE03"]]
                    .sum()
                    .reset_index(),
                ]
            )
            .groupby("trct")
            .sum()
            .reset_index()
        )

    del xwalk
    df_jobs = pd.merge(
        tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer"
    ).fillna(0)
    df_jobs["baseline_jobs"] = df_jobs["C000_end"]
    df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

    gdf_tracts = gpd.read_file(tiger_tract_url)
    gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(
        tolerance=0.001, preserve_topology=True
    )

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "baseline_jobs"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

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
        response = requests.get(
            wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10
        )
        df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame(), loaded_at
        df_permits["cost"] = pd.to_numeric(
            df_permits.get("estimated_cost", 0), errors="coerce"
        ).fillna(0)
        lat_col = "latitude" if "latitude" in df_permits.columns else "y"
        lon_col = "longitude" if "longitude" in df_permits.columns else "x"
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        gdf = gpd.GeoDataFrame(
            df_permits,
            geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
            crs="EPSG:4326",
        )[lambda x: x["cost"] > 0]
        return gdf, loaded_at
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as exc:
        logger.warning("Failed to load permit data: %s", exc)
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
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as exc:
        logger.warning("Failed to load regional OSM data for %s: %s", query_str, exc)
    return gpd.GeoDataFrame()


@st.cache_data(ttl=86400)
def load_osm_tract(wkt_polygon: str):
    from shapely import wkt

    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=OSM_TAGS)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        requests.RequestException,
    ) as exc:
        logger.warning("Failed to load tract OSM data: %s", exc)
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
            response = requests.get(
                service_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15
            )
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
        except (KeyError, OSError, TypeError, ValueError, requests.RequestException) as exc:
            logger.warning("Failed to load federal boundaries (%s): %s", layer_type, exc)
            break
    if all_features:
        gdf = gpd.GeoDataFrame.from_features(
            {"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326"
        )
        if not gdf.empty:
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            gdf["Designation"] = (
                "HUD Distressed Area (QCT)" if layer_type == "QCT" else "Federal Opportunity Zone"
            )
            return gdf, loaded_at
    return gpd.GeoDataFrame(), loaded_at


def render_methodology_expander(
    config: dict,
    load_timestamps: dict,
    acs_result: dict,
    verified_tracts_count: int,
    total_tracts_count: int,
) -> None:
    """Render the in-app Data Sources & Methodology expander with full provenance and I-O disclosures."""
    with st.expander("📚 Data Sources & Methodology", expanded=False):
        st.markdown("#### 1. Active Dataset Vintages, Endpoints & Cache Freshness")
        st.markdown(
            f"All remote data loaders use `@st.cache_data(ttl={config['cache_ttl_seconds']})` "
            "(24-hour automatic refresh) and can be overridden via environment variables or Streamlit secrets."
        )

        sources_df = pd.DataFrame(
            [
                {
                    "Dataset": "Census LODES8 WAC (Jobs & High-Wage)",
                    "Active Vintage": f"{config['lodes_start_year']}\u2013{config['lodes_end_year']}",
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
                    "Dataset": "Federal Opportunity Zones (OZ)",
                    "Active Vintage": "Active ArcGIS FeatureServer",
                    "Endpoint / Source": config["oz_service_url"],
                    "Loaded At": load_timestamps.get("oz", "Not loaded"),
                },
                {
                    "Dataset": "WPRDC Commercial Permits (Pittsburgh)",
                    "Active Vintage": f"Resource {config['wprdc_resource_id']}",
                    "Endpoint / Source": config["wprdc_url"],
                    "Loaded At": load_timestamps.get("permits", "On-demand (Pittsburgh only)"),
                },
            ]
        )
        st.dataframe(sources_df, use_container_width=True, hide_index=True)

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
            "`clip(180,000 + 1,200 \u00d7 high_wage_growth + 45 \u00d7 baseline_jobs, 95,000, 650,000)`. "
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
        st.dataframe(pd.DataFrame(io_rows), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")

    data_config = build_data_config()

    # --- SESSION STATE INITIALIZATION ---
    if "selected_geoid" not in st.session_state:
        st.session_state.selected_geoid = "42003010301"
    if "tract_modifications" not in st.session_state:
        st.session_state.tract_modifications = {}

    selected_region = st.sidebar.selectbox("Select Target Analysis Region", list(REGIONS.keys()))
    region_coords = REGIONS[selected_region]["coords"]
    region_zoom = REGIONS[selected_region]["zoom"]
    region_query = REGIONS[selected_region]["query"]

    # --- INITIALIZE & LOAD DATA ---
    load_timestamps = {}
    with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
        try:
            gdf_base, load_timestamps["census"] = load_census_data(
                data_config["lodes_xwalk_url"],
                data_config["lodes_start_wac_url"],
                data_config["lodes_end_wac_url"],
                data_config["tiger_tract_url"],
            )
            acs_result = load_acs_home_values(
                data_config["acs_api_url"],
                data_config["acs_year"],
                timeout_seconds=data_config["acs_timeout_seconds"],
                has_api_key=bool(data_config["census_api_key"]),
                _api_key=data_config["census_api_key"],
            )
            gdf_mapped = merge_acs_home_values(gdf_base, acs_result, data_config["acs_year"])
            if not gdf_mapped.empty and st.session_state.selected_geoid not in set(
                gdf_mapped["GEOID"].astype(str)
            ):
                st.session_state.selected_geoid = str(gdf_mapped["GEOID"].iloc[0])

            gdf_qct, load_timestamps["qct"] = load_federal_boundaries(
                "QCT", data_config["qct_service_url"]
            )
            gdf_oz, load_timestamps["oz"] = load_federal_boundaries(
                "OZ", data_config["oz_service_url"]
            )
            if selected_region == "Pittsburgh":
                gdf_permits, load_timestamps["permits"] = load_permit_data(
                    data_config["wprdc_url"], data_config["wprdc_resource_id"]
                )
            else:
                gdf_permits = gpd.GeoDataFrame()

            gdf_infra = load_osm_regional(region_query)
            if gdf_infra.empty and not gdf_mapped.empty:
                active_row = gdf_mapped[gdf_mapped["GEOID"] == st.session_state.selected_geoid]
                if not active_row.empty:
                    buffered_wkt = (
                        gpd.GeoSeries([active_row.geometry.iloc[0]], crs="EPSG:4326")
                        .to_crs(epsg=3857)
                        .buffer(500)
                        .to_crs(epsg=4326)
                        .iloc[0]
                        .wkt
                    )
                    gdf_infra = load_osm_tract(buffered_wkt)
        except (
            AttributeError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
            requests.RequestException,
        ) as exc:
            st.error(f"Failed to load core data: {exc}")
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
            "See **Data Sources & Methodology** below for details."
        )

    # --- DYNAMIC SPATIAL SPILLOVER HALO CALCULATION ---
    halo_radius_m, base_radius_m, spillover_geoids, zone_type, halo_radius_miles = (
        0,
        0,
        [],
        "Unknown",
        0,
    )
    primary_geoid = st.session_state.selected_geoid
    active_mods = st.session_state.tract_modifications.get(primary_geoid, [])

    if active_mods:
        for anchor in active_mods:
            if "Large" in anchor:
                base_radius_m = max(base_radius_m, 8046)
            elif "Medium" in anchor:
                base_radius_m = max(base_radius_m, 3218)
            elif "Small" in anchor:
                base_radius_m = max(base_radius_m, 1609)

        if base_radius_m > 0 and not gdf_mapped.empty:
            try:
                active_tract_geom = gdf_mapped[gdf_mapped["GEOID"] == primary_geoid]
                if not active_tract_geom.empty:
                    target_geom_3857 = active_tract_geom.to_crs(epsg=3857).geometry.iloc[0]
                    tract_area_sqkm = target_geom_3857.area / 1e6
                    if tract_area_sqkm < 2.0:
                        zone_type, multiplier = "Dense Urban", 0.70
                    elif tract_area_sqkm < 10.0:
                        zone_type, multiplier = "Suburban", 1.0
                    elif tract_area_sqkm < 50.0:
                        zone_type, multiplier = "Exurban / Rural", 2.0
                    else:
                        zone_type, multiplier = "Deep Rural", 4.0

                    halo_radius_m = base_radius_m * multiplier
                    halo_radius_miles = round(halo_radius_m / 1609.34, 1)
                    buffer_4326 = (
                        gpd.GeoSeries([target_geom_3857], crs="EPSG:3857")
                        .buffer(halo_radius_m)
                        .to_crs(epsg=4326)
                        .iloc[0]
                    )
                    spillover_geoids = (
                        gdf_mapped[
                            (gdf_mapped.intersects(buffer_4326))
                            & (gdf_mapped["GEOID"] != primary_geoid)
                        ]["GEOID"]
                        .astype(str)
                        .tolist()
                    )
            except (
                AttributeError,
                IndexError,
                KeyError,
                RuntimeError,
                TypeError,
                ValueError,
            ) as exc:
                logger.warning(
                    "Failed to compute spatial spillover halo for %s: %s", primary_geoid, exc
                )

    # --- DIAGNOSTIC EVALUATION ---
    qct_ids = (
        set(gdf_qct["GEOID"].astype(str))
        if not gdf_qct.empty and "GEOID" in gdf_qct.columns
        else set()
    )
    oz_ids = (
        set(gdf_oz["TRACT"].astype(str))
        if not gdf_oz.empty and "TRACT" in gdf_oz.columns
        else set()
    )
    high_wage_threshold = np.percentile(gdf_mapped["high_wage_growth"].dropna(), 75)

    def evaluate_investment_risk(row):
        geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
        is_distressed = (
            (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
        )
        job_str, hw_str = (
            f"Net job change: {int(growth):+d}",
            f"High-Wage change: {int(high_wage):+d}",
        )
        if growth <= -30:
            return f"⚠️ Severely Disadvantaged | {job_str} | {hw_str}."
        elif is_distressed:
            return (
                f"🔴 High-Risk / Caution | {job_str} | {hw_str}."
                if growth < -10
                else f"🟡 Distressed / Stagnant | {job_str} | {hw_str}."
                if growth < 20
                else f"🟢 Distressed / High-Growth | {job_str} | {hw_str}."
            )
        else:
            return (
                f"🌟 High Opportunity Hub | {job_str} | {hw_str}."
                if (high_wage >= high_wage_threshold and growth > 10)
                else f"⚠️ Declining Standard Tract | {job_str} | {hw_str}."
                if growth < -10
                else f"⚪ Stable | {job_str} | {hw_str}."
            )

    gdf_mapped["Investment_Rating"] = gdf_mapped.apply(evaluate_investment_risk, axis=1)

    gdf_high_opp = gdf_mapped[
        gdf_mapped["Investment_Rating"].str.contains("High Opportunity", na=False)
    ].copy()
    gdf_high_risk = gdf_mapped[
        gdf_mapped["Investment_Rating"].str.contains("High-Risk", na=False)
    ].copy()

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
    show_high_opp = st.sidebar.checkbox(
        "High Opportunity Hubs - Neon Yellow", value=default_high_opp
    )
    show_high_risk = st.sidebar.checkbox(
        "High-Risk / Caution Zones - Neon Red", value=default_high_risk
    )
    show_qct = st.sidebar.checkbox("Distressed Areas (HUD QCT) - Neon Blue", value=default_qct)
    show_oz = st.sidebar.checkbox("Opportunity Zones (OZ) - Neon White", value=default_oz)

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

    try:
        m = folium.Map(
            location=[map_lat, map_lon], zoom_start=round(map_zoom), tiles="OpenStreetMap"
        )
        colormap = None

        if not filtered_tracts.empty:
            global_p5, global_p95 = np.percentile(gdf_mapped[metric_col].dropna(), [5, 95])
            vmin, vmax = (
                min(global_p5, gdf_mapped[metric_col].min()),
                max(global_p95, gdf_mapped[metric_col].max()),
            )
            if vmin == vmax:
                vmax += 1
            colormap = cm.LinearColormap(
                colors=["#d73027", "#fee08b", "#1a9850"], vmin=vmin, vmax=vmax
            )
            colormap.caption = f"Net Growth: {base_metric} (Absolute Statewide Scale)"

            def style_job_base(feature):
                geoid = str(feature["properties"].get("GEOID"))
                is_selected = geoid == st.session_state.selected_geoid
                has_mod = (
                    geoid in st.session_state.tract_modifications
                    and len(st.session_state.tract_modifications[geoid]) > 0
                )
                is_halo = geoid in spillover_geoids

                if has_mod:
                    return {
                        "fillColor": "#00FF00",
                        "color": "#000000",
                        "weight": 3.5,
                        "fillOpacity": 0.85,
                    }
                elif is_halo:
                    return {
                        "fillColor": "#00BFFF",
                        "color": "#00BFFF",
                        "weight": 2.5,
                        "dashArray": "5, 5",
                        "fillOpacity": 0.45,
                    }
                elif is_selected:
                    return {
                        "fillColor": "#9400D3",
                        "color": "#000000",
                        "weight": 3.5,
                        "fillOpacity": 0.85,
                    }
                else:
                    return {
                        "fillColor": colormap(feature["properties"][metric_col])
                        if feature["properties"][metric_col] is not None
                        else "transparent",
                        "color": "#333333",
                        "weight": 0.4,
                        "fillOpacity": 0.75,
                    }

            home_val_alias = get_home_value_tooltip_alias(acs_live, data_config["acs_year"])

            # User-Friendly Layer Name 1
            folium.GeoJson(
                filtered_tracts,
                name="Job Creation Heatmap (Census LEHD Net Job Growth)",
                style_function=style_job_base,
                tooltip=folium.features.GeoJsonTooltip(
                    fields=[
                        "GEOID",
                        "job_growth",
                        "high_wage_growth",
                        "home_value_display",
                        "Investment_Rating",
                    ],
                    aliases=[
                        "Tract:",
                        "Total Growth:",
                        "High-Wage Growth:",
                        home_val_alias,
                        "Rating:",
                    ],
                    style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
                ),
            ).add_to(m)

        # User-Friendly Layer Name 2
        sim_group = folium.FeatureGroup(name="Simulated Interventions (Your Deployed Anchors)")
        for geoid, mods in st.session_state.tract_modifications.items():
            if mods:
                tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == geoid]
                if not tract_geom.empty:
                    centroid = tract_geom.geometry.centroid.iloc[0]
                    folium.Marker(
                        location=[centroid.y, centroid.x],
                        popup=f"Tract {geoid}: {', '.join(mods)}",
                        icon=folium.Icon(color="green", icon="industry", prefix="fa"),
                    ).add_to(sim_group)
        sim_group.add_to(m)

        # User-Friendly Layer Name 3
        if show_permits and not gdf_permits.empty:
            HeatMap(
                [
                    [row.geometry.y, row.geometry.x, row["cost"]]
                    for _, row in gdf_permits.iterrows()
                ],
                name="Capital Investment Density (Recent Commercial Permits)",
                radius=15,
                blur=10,
            ).add_to(m)

        # User-Friendly Layer Names 4 - 7
        if show_high_opp and not gdf_high_opp.empty:
            folium.GeoJson(
                gdf_high_opp,
                name="High Opportunity Hubs (Top 25% Wage Growth Areas)",
                style_function=lambda x: {
                    "color": "#FFFF00",
                    "weight": 3.0,
                    "fillColor": "#FFFF00",
                    "fillOpacity": 0.3,
                    "dashArray": "2, 2",
                },
            ).add_to(m)
        if show_high_risk and not gdf_high_risk.empty:
            folium.GeoJson(
                gdf_high_risk,
                name="High-Risk / Caution Zones (Declining Distressed Areas)",
                style_function=lambda x: {
                    "color": "#FF0055",
                    "weight": 3.5,
                    "fillColor": "#FF0055",
                    "fillOpacity": 0.3,
                    "dashArray": "5, 3",
                },
            ).add_to(m)
        if show_qct and not gdf_qct.empty:
            folium.GeoJson(
                gdf_qct,
                name="HUD Qualified Census Tracts (Federal Low-Income Zones)",
                style_function=lambda x: {
                    "color": "#00FFFF",
                    "weight": 3.5,
                    "fillColor": "#00FFFF",
                    "fillOpacity": 0.25,
                    "dashArray": "4, 4",
                },
            ).add_to(m)
        if show_oz and not gdf_oz.empty:
            folium.GeoJson(
                gdf_oz,
                name="Federal Opportunity Zones (Tax Deferment Eligible)",
                style_function=lambda x: {
                    "color": "#FFFFFF",
                    "weight": 3.5,
                    "fillColor": "#FFFFFF",
                    "fillOpacity": 0.25,
                },
            ).add_to(m)

        # Generate the Layer Control Checkbox FIRST...
        folium.LayerControl(collapsed=False).add_to(m)

        # ...And inject the Colormap Legend LAST so it doesn't show up as 'macro_element_div_4'
        if colormap:
            colormap.add_to(m)

        map_output = st_folium(
            m, use_container_width=True, returned_objects=["last_clicked"], height=500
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
                    if st.session_state.selected_geoid != clicked_geoid:
                        st.session_state.selected_geoid = clicked_geoid
                        st.rerun()
    except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        st.error(f"Map Rendering Error: {exc!s}")

    # ==========================================
    # --- TRACT INSPECTOR & I-O DASHBOARD ---
    # ==========================================
    st.markdown("---")
    st.markdown(
        f"### 📍 Interactive Tract Inspector (Selected Tract: `{st.session_state.selected_geoid}`)"
    )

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
            placeholder=f"Current: {st.session_state.selected_geoid} — Type a GEOID or rating to switch tracts...",
            help_text="Keyboard-accessible alternative to clicking census tracts on the map. Selecting a tract highlights and centers it on the map.",
            center_lookup=tract_centers,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
    else:
        st.info(
            "No census tracts match the current filter. Adjust sidebar filters to populate the keyboard tract selector."
        )

    selected_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == st.session_state.selected_geoid]

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j = row_data["baseline_jobs"]
        base_val = row_data["baseline_home_value"]
        is_verified_home_val = bool(row_data["home_value_is_verified"])

        detected_features = []
        if not gdf_infra.empty:
            active_geom = selected_row.geometry.iloc[0]
            local_infra = gdf_infra[gdf_infra.intersects(active_geom)]
            for _, row in local_infra.iterrows():
                val = row.get("amenity") or row.get("healthcare") or row.get("shop")
                if pd.notna(val):
                    detected_features.append(str(val).replace("_", " ").title())
        detected_features = list(set(detected_features))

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

        has_med = any(
            x in detected_features for x in ["Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"]
        )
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

        job_growth_label = get_job_growth_label(
            data_config["lodes_start_year"], data_config["lodes_end_year"]
        )
        if is_verified_home_val:
            home_value_line = (
                f"- **Median Home Value (ACS {data_config['acs_year']} B25077_001E):** "
                f"`${round(base_val):,}`"
            )
        else:
            home_value_line = (
                f"- **Modeled Home Value Estimate:** `${round(base_val):,}` "
                f"*(fallback — live ACS {data_config['acs_year']} B25077_001E unavailable for this tract)*"
            )

        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({data_config['lodes_end_year']}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )
            st.markdown("**🔍 Existing Infrastructure Context (OSM):**")
            if detected_features:
                for feat in detected_features:
                    st.markdown(f"- ✅ Detected: `{feat}`")
            else:
                st.markdown(
                    "- *No major commercial anchors detected via OpenStreetMap in this specific block.*"
                )
            st.success(f"**Highly Probable Fit (Based on OSM gaps):** {likely_anchor}")
            st.info(f"**Dream Catalyst Scenario:** {dream_anchor}")

        with col_controls:
            current_mods = st.session_state.tract_modifications.get(
                st.session_state.selected_geoid, []
            )
            feature_options = list(IO_MATRIX.keys())

            with st.form(key=f"sim_form_{st.session_state.selected_geoid}"):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:", options=feature_options, default=current_mods
                )
                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("🚀 Load Simulation")
                clear_sim = c2.form_submit_button("🗑️ Clear Tract")

            if run_sim:
                st.session_state.tract_modifications[st.session_state.selected_geoid] = (
                    selected_adds
                )
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications[st.session_state.selected_geoid] = []
                st.rerun()

        # --- I-O MATH ---
        st.markdown("---")
        st.markdown("### 📊 Projected Input-Output (I-O) Impact")

        (
            tot_capex,
            tot_const,
            tot_direct,
            tot_indirect,
            tot_induced,
            tot_tax,
            tot_retail,
            tot_housing_pct,
        ) = (
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0.0,
        )
        has_commercial, has_transit, max_build_years = False, False, 1
        job_categories = set()

        if current_mods:
            dream_flags, stretch_flags, plausible_flags = [], [], []

            for anchor_name in current_mods:
                if (
                    "Mega-Scale" in anchor_name or "High-Speed Rail" in anchor_name
                ) and base_j < 1500:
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

                if anchor_name in IO_MATRIX:
                    if (
                        "Transit" in anchor_name
                        or "BRT" in anchor_name
                        or "Complete Streets" in anchor_name
                        or "Freight" in anchor_name
                    ):
                        has_transit = True
                    elif (
                        "Campus" in anchor_name or "Hospital" in anchor_name or "Hub" in anchor_name
                    ):
                        has_commercial = True

                    if "Hospital" in anchor_name:
                        job_categories.update(
                            ["Clinical Healthcare", "Medical Admin", "Facilities Ops"]
                        )
                    elif "Grocery" in anchor_name:
                        job_categories.update(["Retail Sales", "Inventory Mgt", "Customer Service"])
                    elif "College" in anchor_name:
                        job_categories.update(["Higher Education", "Research", "Campus Admin"])
                    elif "Fulfillment" in anchor_name:
                        job_categories.update(["Logistics", "Warehousing", "Supply Chain Ops"])
                    elif "Bank" in anchor_name:
                        job_categories.update(
                            ["Financial Services", "Wealth Mgt", "Retail Banking"]
                        )
                    elif "Childcare" in anchor_name:
                        job_categories.update(["Early Education", "Caregiving"])
                    elif "Manufacturing" in anchor_name:
                        job_categories.update(
                            ["Precision Manufacturing", "Engineering", "Assembly"]
                        )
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

                    d = IO_MATRIX[anchor_name]
                    tot_capex += d["capex"]
                    tot_const += d["const"]
                    tot_direct += d["direct"]
                    tot_indirect += d["indirect"]
                    tot_induced += d["induced"]
                    tot_tax += d["tax"]
                    tot_retail += d["retail"]
                    tot_housing_pct += d["housing"]

            st.markdown("#### 🎯 Deployment Feasibility Analysis")
            if plausible_flags:
                st.success(f"**🟢 Plausible Fit:** {', '.join(plausible_flags)}")
            if stretch_flags:
                st.warning(f"**🟡 Stretch Goal:** {', '.join(stretch_flags)}")
            if dream_flags:
                st.error(f"**🟣 Dream Scenario:** {', '.join(dream_flags)}")

        synergy_active = has_commercial and has_transit
        synergy_multiplier = TOD_SYNERGY_MULTIPLIER if synergy_active else 1.0

        if synergy_active:
            st.success(
                "🚆 **Transit-Oriented Development (TOD) Synergy Activated!** Labor pool expands by 25%."
            )

        tot_direct = int(tot_direct * synergy_multiplier)
        tot_indirect = int(tot_indirect * synergy_multiplier)
        tot_induced = int(tot_induced * synergy_multiplier)
        tot_retail = int(tot_retail * synergy_multiplier)
        tot_tax = int(tot_tax * synergy_multiplier)
        tot_housing_pct = tot_housing_pct * synergy_multiplier

        primary_indirect = tot_indirect * LOCAL_CAPTURE_SHARE
        primary_induced = tot_induced * LOCAL_CAPTURE_SHARE
        primary_retail = tot_retail * LOCAL_CAPTURE_SHARE
        primary_jobs_created = tot_direct + primary_indirect + primary_induced + primary_retail
        primary_proj_jobs = base_j + primary_jobs_created
        primary_proj_val = base_val * (1 + tot_housing_pct)

        halo_indirect = tot_indirect * HALO_CAPTURE_SHARE
        halo_induced = tot_induced * HALO_CAPTURE_SHARE
        halo_retail = tot_retail * HALO_CAPTURE_SHARE
        halo_total_jobs = halo_indirect + halo_induced + halo_retail
        halo_tax = tot_tax * HALO_TAX_FACTOR

        t1, t2, t3 = st.tabs(
            ["📍 Local Host Impact", "🌊 Regional Halo Impact", "⏳ Temporal Impact Horizon"]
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
            d4.metric(
                get_tab1_home_value_label(is_verified_home_val, data_config["acs_year"]),
                f"${round(primary_proj_val):,}",
                delta=f"${round(primary_proj_val - base_val):+,} ({tot_housing_pct * 100:+.1f}%)",
            )

        with t2:
            if current_mods:
                st.info(
                    f"The model detected a **{zone_type}** topology, dynamically adjusting the trade area radius to **{halo_radius_miles} miles**."
                )
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Spillover Job Creation", f"+{int(halo_total_jobs)} jobs")
            h2.metric("Halo Retail/Dining Lift", f"+{int(halo_retail)} service jobs")
            h3.metric("Halo Municipal Tax Lift", f"+${halo_tax:,.0f}")
            h4.metric(
                "Secondary Housing Bump",
                f"+{tot_housing_pct * 100 * HALO_HOUSING_FACTOR:.1f}% avg lift",
            )

        with t3:
            if current_mods:
                core_sectors = (
                    ", ".join(list(job_categories)[:6])
                    if job_categories
                    else "Mixed Commercial Operations"
                )
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(f"#### Phase 1: Years 0 - {max_build_years} (Development)")
                    st.markdown(
                        "- **Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering."
                    )
                    st.markdown(f"- **Construction Jobs:** {tot_const:,} (Temporary Peak)")
                    st.markdown(f"- **CapEx Deployed:** ${tot_capex}M")
                with c2:
                    st.markdown(
                        f"#### Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)"
                    )
                    st.markdown(
                        f"- **Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**."
                    )
                    st.markdown(f"- **Direct Hiring:** {tot_direct:,} jobs")
                    st.markdown(f"- **Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})")
                with c3:
                    st.markdown(f"#### Phase 3: Years {max_build_years + 4}+ (Maturation)")
                    st.markdown(
                        f"- **Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services."
                    )
                    st.markdown(
                        f"- **Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs."
                    )
                    st.markdown(f"- **Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.")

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
import os
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

import branca.colormap as cm
import logging
import streamlit as st
import pandas as pd
import geopandas as gpd
import osmnx as ox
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
    build_halo_breakdown_df,
    build_io_breakdown_df,
    build_phase_timeline_df,
    build_scenario_export_records,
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

st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
st.title("Pennsylvania Economic & Infrastructure Gap Analysis")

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

    capex_ratio = (tot_capex / base_capex) if base_capex > 0 else 0.0
    tot_const = int(round(base_const * capex_ratio))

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
# --- SESSION STATE INITIALIZATION ---
if "selected_geoid" not in st.session_state:
    st.session_state.selected_geoid = "42003010300"
if "tract_modifications" not in st.session_state:
    st.session_state.tract_modifications = {}
if "last_region" not in st.session_state:
    st.session_state.last_region = selected_region


# 1. Federal Data (Chunked Memory Optimization)
@st.cache_data
def load_census_data():
    base_url = "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
    xwalk = pd.read_csv(f"{base_url}/pa_xwalk.csv.gz", usecols=["tabblk2020", "trct"], dtype=str)

    tract_21, tract_16 = pd.DataFrame(), pd.DataFrame()
    for chunk in pd.read_csv(
        f"{base_url}/wac/pa_wac_S000_JT00_2021.csv.gz",
        usecols=["w_geocode", "C000", "CE03"],
        dtype={"w_geocode": str},
        chunksize=50000,
    ):
        tract_21 = (
            pd.concat(
                [
                    tract_21,
                    chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
                    .groupby("trct")[["C000", "CE03"]]
                    .sum()
                    .reset_index(),
                ]
            )
            .groupby("trct")
            .sum()
            .reset_index()
        )

    for chunk in pd.read_csv(
        f"{base_url}/wac/pa_wac_S000_JT00_2016.csv.gz",
        usecols=["w_geocode", "C000", "CE03"],
        dtype={"w_geocode": str},
        chunksize=50000,
    ):
        tract_16 = (
            pd.concat(
                [
                    tract_16,
                    chunk.merge(xwalk, left_on="w_geocode", right_on="tabblk2020")
                    .groupby("trct")[["C000", "CE03"]]
                    .sum()
                    .reset_index(),
                ]
            )
            .groupby("trct")
            .sum()
            .reset_index()
        )

    del xwalk
    df_jobs = pd.merge(tract_21, tract_16, on="trct", suffixes=("_21", "_16"), how="outer").fillna(0)
    df_jobs["job_growth"] = df_jobs["C000_21"] - df_jobs["C000_16"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_21"] - df_jobs["CE03_16"]

    tiger_url = "https://www2.census.gov/geo/tiger/TIGER2021/TRACT/tl_2021_42_tract.zip"
    gdf_tracts = gpd.read_file(tiger_url)
    gdf_tracts["geometry"] = gdf_tracts["geometry"].simplify(tolerance=0.001, preserve_topology=True)

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "C000_21"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

    gdf_mapped["baseline_home_value"] = (
        180000 + (gdf_mapped["high_wage_growth"] * 1200) + (gdf_mapped["C000_21"] * 45)
    )
    gdf_mapped["baseline_home_value"] = gdf_mapped["baseline_home_value"].clip(lower=95000, upper=650000)
    return gdf_mapped


# 2. Capital Velocity Data
@st.cache_data
def load_permit_data():
    return fetch_permit_data()


# 3. True Polygon OSM Loaders
@st.cache_data
def load_osm_regional(query_str):
    return fetch_osm_regional(query_str, ox)


@st.cache_data
def load_osm_tract(wkt_polygon):
    return fetch_osm_tract(wkt_polygon, ox)


# 4. Federal Boundaries
@st.cache_data
def load_federal_boundaries(layer_type):
    return fetch_federal_boundaries(layer_type)


# --- INITIALIZE & LOAD DATA ---
loader_statuses = []
osm_available = False

with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
    try:
        gdf_mapped = load_census_data()
    except Exception as e:
        st.error(f"Failed to load core Census data: {e}")
        st.stop()

    # Synchronize selected_geoid when region changes BEFORE tract-level OSM fallback
    if selected_region != st.session_state.last_region:
        resolved_geoid = resolve_region_geoid(gdf_mapped, region_coords)
        if resolved_geoid:
            st.session_state.selected_geoid = resolved_geoid
        st.session_state.last_region = selected_region

    gdf_qct, qct_status = load_federal_boundaries("QCT")
    loader_statuses.append(qct_status)

    gdf_oz, oz_status = load_federal_boundaries("OZ")
    loader_statuses.append(oz_status)

    if selected_region == "Pittsburgh":
        gdf_permits, permits_status = load_permit_data()
        loader_statuses.append(permits_status)
    else:
        gdf_permits = gpd.GeoDataFrame()
        permits_status = make_loader_status("WPRDC Commercial Permits", ok=True, skipped=True)

    gdf_infra, osm_regional_status = load_osm_regional(region_query)
    if not osm_regional_status.get("skipped") and not osm_regional_status.get("ok"):
        loader_statuses.append(osm_regional_status)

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
            gdf_infra, osm_tract_status = load_osm_tract(buffered_wkt)
            if not osm_tract_status.get("ok"):
                loader_statuses.append(osm_tract_status)
            osm_available = bool(osm_tract_status.get("ok"))
        else:
            osm_available = bool(osm_regional_status.get("ok")) and not bool(
                osm_regional_status.get("skipped")
            )
    else:
        osm_available = bool(osm_regional_status.get("ok"))

# Display non-blocking degraded-data warnings for any failed or partial external loaders
for status_item in loader_statuses:
    warning_msg = format_status_warning(status_item)
    if warning_msg:
        st.warning(warning_msg)

# --- SEARCHABLE TRACT SELECTOR (SYNCED WITH selected_geoid) ---
tract_options, tract_labels = build_tract_labels(gdf_mapped)
if tract_options:
    if str(st.session_state.selected_geoid) not in tract_labels:
        st.session_state.selected_geoid = tract_options[0]
    current_tract_idx = tract_options.index(str(st.session_state.selected_geoid))
    chosen_geoid = st.sidebar.selectbox(
        "Search / Select Census Tract (GEOID or Name)",
        options=tract_options,
        index=current_tract_idx,
        format_func=lambda g: tract_labels.get(g, g),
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
halo_radius_m = active_halo["halo_radius_m"]
base_radius_m = active_halo["base_radius_m"]
spillover_geoids = active_halo["spillover_geoids"]
zone_type = active_halo["zone_type"]
halo_radius_miles = active_halo["halo_radius_miles"]

all_simulated_geoids, all_spillover_geoids = compute_multi_tract_spillover(
    gdf_mapped, st.session_state.tract_modifications
)

# --- DIAGNOSTIC EVALUATION ---
qct_ids = set(gdf_qct["GEOID"].astype(str)) if not gdf_qct.empty and "GEOID" in gdf_qct.columns else set()
oz_ids = set(gdf_oz["TRACT"].astype(str)) if not gdf_oz.empty and "TRACT" in gdf_oz.columns else set()
high_wage_threshold = np.percentile(gdf_mapped["high_wage_growth"].dropna(), 75)


def evaluate_investment_risk(row):
    geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
    is_distressed = (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
    job_str, hw_str = f"Net job change: {int(growth):+d}", f"High-Wage change: {int(high_wage):+d}"
    if growth <= -30:
        return f"⚠️ Severely Disadvantaged | {job_str} | {hw_str}."
    elif is_distressed:
        return (
            f"🔴 High-Risk / Caution | {job_str} | {hw_str}."
            if growth < -10
            else f"🟡 Distressed / Stagnant | {job_str} | {hw_str}."
            if growth < 20
            else f"🟢 Distressed / High-Growth | {job_str} | {hw_str}."
        )
    else:
        return (
            f"🌟 High Opportunity Hub | {job_str} | {hw_str}."
            if (high_wage >= high_wage_threshold and growth > 10)
            else f"⚠️ Declining Standard Tract | {job_str} | {hw_str}."
            if growth < -10
            else f"⚪ Stable | {job_str} | {hw_str}."
        )


gdf_mapped["Investment_Rating"] = gdf_mapped.apply(evaluate_investment_risk, axis=1)

gdf_high_opp = gdf_mapped[gdf_mapped["Investment_Rating"].str.contains("High Opportunity", na=False)].copy()
gdf_high_risk = gdf_mapped[gdf_mapped["Investment_Rating"].str.contains("High-Risk", na=False)].copy()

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
    filtered_tracts, used_fallback_all = filter_counterfactual_tracts(
        gdf_mapped, all_simulated_geoids, all_spillover_geoids, sim_focus
    )
    default_high_opp, default_high_risk, default_qct, default_oz = False, False, False, False

    st.sidebar.markdown("#### 🔮 Active Simulation Summary")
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
show_high_opp = st.sidebar.checkbox("High Opportunity Hubs - Neon Yellow", value=default_high_opp)
show_high_risk = st.sidebar.checkbox("High-Risk / Caution Zones - Neon Red", value=default_high_risk)
show_qct = st.sidebar.checkbox("Distressed Areas (HUD QCT) - Neon Blue", value=default_qct)
show_oz = st.sidebar.checkbox("Opportunity Zones (OZ) - Neon White", value=default_oz)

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
        colormap = cm.LinearColormap(colors=["#d73027", "#fee08b", "#1a9850"], vmin=vmin, vmax=vmax)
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
                return {"fillColor": "#00FF00", "color": "#000000", "weight": 3.5, "fillOpacity": 0.85}
            elif is_halo:
                return {
                    "fillColor": "#00BFFF",
                    "color": "#00BFFF",
                    "weight": 2.5,
                    "dashArray": "5, 5",
                    "fillOpacity": 0.45,
                }
            elif is_selected:
                return {"fillColor": "#9400D3", "color": "#000000", "weight": 3.5, "fillOpacity": 0.85}
            else:
                clamped = clamp_value(feature["properties"].get(metric_col), vmin, vmax)
                return {
                    "fillColor": colormap(clamped) if clamped is not None else "transparent",
                    "color": "#333333",
                    "weight": 0.4,
                    "fillOpacity": 0.75,
                }

        folium.GeoJson(
            filtered_tracts,
            name="Job Creation Heatmap (Census LEHD Net Job Growth)",
            style_function=style_job_base,
            tooltip=folium.features.GeoJsonTooltip(
                fields=["GEOID", "job_growth", "high_wage_growth", "baseline_home_value", "Investment_Rating"],
                aliases=["Tract:", "Total Growth:", "High-Wage Growth:", "Est. Home Value:", "Rating:"],
                style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
            ),
        ).add_to(m)

    sim_group = folium.FeatureGroup(name="Simulated Interventions (Your Deployed Anchors)")
    for geoid, mods in st.session_state.tract_modifications.items():
        if mods:
            tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(geoid)]
            if not tract_geom.empty:
                centroid = tract_geom.geometry.centroid.iloc[0]
                folium.Marker(
                    location=[centroid.y, centroid.x],
                    popup=f"Tract {geoid}: {', '.join(mods)}",
                    icon=folium.Icon(color="green", icon="industry", prefix="fa"),
                ).add_to(sim_group)
    sim_group.add_to(m)

    if show_permits and not gdf_permits.empty:
        HeatMap(
            [[row.geometry.y, row.geometry.x, row["cost"]] for _, row in gdf_permits.iterrows()],
            name="Capital Investment Density (Recent Commercial Permits)",
            radius=15,
            blur=10,
        ).add_to(m)

    if show_high_opp and not gdf_high_opp.empty:
        folium.GeoJson(
            gdf_high_opp,
            name="High Opportunity Hubs (Top 25% Wage Growth Areas)",
            style_function=lambda x: {
                "color": "#FFFF00",
                "weight": 3.0,
                "fillColor": "#FFFF00",
                "fillOpacity": 0.3,
                "dashArray": "2, 2",
            },
        ).add_to(m)
    if show_high_risk and not gdf_high_risk.empty:
        folium.GeoJson(
            gdf_high_risk,
            name="High-Risk / Caution Zones (Declining Distressed Areas)",
            style_function=lambda x: {
                "color": "#FF0055",
                "weight": 3.5,
                "fillColor": "#FF0055",
                "fillOpacity": 0.3,
                "dashArray": "5, 3",
            },
        ).add_to(m)
    if show_qct and not gdf_qct.empty:
        folium.GeoJson(
            gdf_qct,
            name="HUD Qualified Census Tracts (Federal Low-Income Zones)",
            style_function=lambda x: {
                "color": "#00FFFF",
                "weight": 3.5,
                "fillColor": "#00FFFF",
                "fillOpacity": 0.25,
                "dashArray": "4, 4",
            },
        ).add_to(m)
    if show_oz and not gdf_oz.empty:
        folium.GeoJson(
            gdf_oz,
            name="Federal Opportunity Zones (Tax Deferment Eligible)",
            style_function=lambda x: {
                "color": "#FFFFFF",
                "weight": 3.5,
                "fillColor": "#FFFFFF",
                "fillOpacity": 0.25,
            },
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    if colormap:
        colormap.add_to(m)

    map_output = st_folium(m, width=None, returned_objects=["last_clicked"], height=500)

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
except Exception as e:
    st.error(f"Map Rendering Error: {str(e)}")

# ==========================================
# --- TRACT INSPECTOR & I-O DASHBOARD ---
# ==========================================
st.markdown("---")
st.markdown(f"### 📍 Interactive Tract Inspector (Selected Tract: `{st.session_state.selected_geoid}`)")

filtered_tract_options = []
filtered_tract_labels = {}
filtered_tract_centers = {}
if not filtered_tracts.empty:
    for _, t_row in filtered_tracts.sort_values("GEOID").iterrows():
        geoid_str = str(t_row["GEOID"])
        filtered_tract_options.append(geoid_str)
        filtered_tract_labels[geoid_str] = (
            f"Tract {geoid_str} — {t_row.get('Investment_Rating', '')}"
        )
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
    base_j, base_val = row_data["C000_21"], row_data["baseline_home_value"]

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
            likely_anchor, dream_anchor = "Medium / Regional-Scale College / University", "Large / Enterprise Mega-Scale Tech Campus"
        elif has_edu and not has_med:
            likely_anchor, dream_anchor = "Medium / Regional Hospital", "Large / Enterprise Mega-Scale Advanced Manufacturing"
        else:
            likely_anchor, dream_anchor = "Medium / Regional Bus Rapid Transit (BRT)", "Large / Enterprise Smart Freight Corridor"
    elif base_j > 800:
        if has_food and has_fin:
            likely_anchor, dream_anchor = "Small / Community-Scale Childcare Facility", "Medium / Regional Hospital"
        elif has_food and not has_fin:
            likely_anchor, dream_anchor = "Small / Community-Scale Bank", "Medium / Regional-Scale Tech / R&D Campus"
        else:
            likely_anchor, dream_anchor = "Small / Community-Scale Grocery Store", "Large / Enterprise Mega-Scale Hospital"
    else:
        if has_food:
            likely_anchor, dream_anchor = "Small / Community EV Charging Hub", "Medium / Regional-Scale Advanced Manufacturing"
        else:
            likely_anchor, dream_anchor = "Small / Community-Scale Childcare", "Small / Community-Scale Bank"

    col_info, col_controls = st.columns([1, 1.2])

    with col_info:
        st.markdown(
            f"- **Baseline Jobs:** `{int(base_j):,}`\n"
            f"- **Job Growth (16-21):** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
            f"- **Est. Home Value:** `${int(base_val):,}`"
        )
        st.markdown("**🔍 Existing Infrastructure Context (OSM):**")
        if not osm_available:
            st.warning(
                "OpenStreetMap data is currently unavailable for this tract. "
                "Existing commercial anchors could not be verified."
            )
            st.info(
                "Gap-based anchor recommendations are paused while OpenStreetMap data is unavailable."
            )
        else:
            if detected_features:
                for feat in detected_features:
                    st.markdown(f"- ✅ Detected: `{feat}`")
            else:
                st.markdown("- *No major commercial anchors detected via OpenStreetMap in this specific block.*")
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
            st.rerun()
        if clear_sim:
            st.session_state.tract_modifications[primary_geoid] = []
            st.rerun()

    # --- I-O MATH ---
    st.markdown("---")
    st.markdown("### 📊 Projected Input-Output (I-O) Impact")

    projection = compute_tract_io_projection(primary_geoid, row_data, current_mods, active_halo)

    if current_mods:
        st.markdown("#### 🎯 Deployment Feasibility Analysis")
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
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
        d2.metric("Total Local Jobs", f"{int(primary_proj_jobs):,}", delta=f"+{int(primary_jobs_created)} net local lift")
        d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
        d4.metric(
            "Est. Host Median Home Value",
            f"${int(primary_proj_val):,}",
            delta=f"${int(primary_proj_val - base_val):+,} ({tot_housing_pct * 100:+.1f}%)",
        )
        if current_mods:
            st.markdown("#### I-O Job Creation Breakdown (Direct, Indirect, Induced, Retail & Halo)")
            st.bar_chart(build_io_breakdown_df(projection))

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
        h4.metric("Secondary Housing Bump", f"+{tot_housing_pct * 100 * 0.35:.1f}% avg lift")
        if current_mods:
            st.markdown("#### Regional Halo Spillover Breakdown")
            st.bar_chart(build_halo_breakdown_df(projection))

    with t3:
        if current_mods:
            core_sectors = ", ".join(job_categories[:6]) if job_categories else "Mixed Commercial Operations"
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"#### Phase 1: Years 0 - {max_build_years} (Development)")
                st.markdown(
                    "- **Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering."
                )
                st.markdown(f"- **Construction Jobs:** {tot_const:,} (Temporary Peak)")
                st.markdown(f"- **CapEx Deployed:** ${tot_capex}M")
            with c2:
                st.markdown(f"#### Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)")
                st.markdown(f"- **Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**.")
                st.markdown(f"- **Direct Hiring:** {tot_direct:,} jobs")
                st.markdown(f"- **Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})")
            with c3:
                st.markdown(f"#### Phase 3: Years {max_build_years + 4}+ (Maturation)")
                st.markdown(f"- **Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services.")
                st.markdown(f"- **Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs.")
                st.markdown(f"- **Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.")

            st.markdown("#### Multi-Year Phased Workforce Trajectory")
            st.area_chart(build_phase_timeline_df(projection))
        else:
            st.info(
                "No anchors have been deployed for this tract yet. "
                "Pick one or more anchors in the **Tract Inspector** above and click **🚀 Load Simulation** "
                "to view the multi-year development, ramp-up, and maturation timeline."
            )

    # --- SCENARIO EXPORTS ---
    st.markdown("---")
    st.markdown("### 📤 Export Simulation Scenario")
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
            width="stretch",
        )
    with exp_col2:
        st.download_button(
            label="📥 Download Scenario JSON",
            data=json_payload,
            file_name=f"pa_economic_scenario_{file_suffix}.json",
            mime="application/json",
            width="stretch",
        )
import streamlit as st
import pandas as pd
import geopandas as gpd
import osmnx as ox
import folium
import requests
import numpy as np
import branca.colormap as cm
from shapely.geometry import Point
from folium.plugins import HeatMap
from streamlit_folium import st_folium
from a11y_helpers import (
    decorative_icon,
    inject_a11y_styles,
    render_accessible_table,
    render_heading,
    render_viz_summary,
)

# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
inject_a11y_styles(theme="light")
st.title("Pennsylvania Economic & Infrastructure Gap Analysis")

# --- SESSION STATE INITIALIZATION ---
if "selected_geoid" not in st.session_state:
    st.session_state.selected_geoid = "42003010300" 
if "tract_modifications" not in st.session_state:
    st.session_state.tract_modifications = {} 

REGIONS = {
    "Statewide View": {"coords": [40.9, -77.6], "zoom": 7, "query": None},
    "Pittsburgh": {"coords": [40.4406, -79.9959], "zoom": 12, "query": "Allegheny County, Pennsylvania, USA"},
    "Philadelphia": {"coords": [39.9526, -75.1652], "zoom": 12, "query": "Philadelphia County, Pennsylvania, USA"},
    "Harrisburg": {"coords": [40.2732, -76.8867], "zoom": 13, "query": "Dauphin County, Pennsylvania, USA"},
    "Allentown": {"coords": [40.6023, -75.4714], "zoom": 13, "query": "Lehigh County, Pennsylvania, USA"},
    "Erie": {"coords": [42.1292, -80.0851], "zoom": 13, "query": "Erie County, Pennsylvania, USA"},
    "Scranton": {"coords": [41.4090, -75.6624], "zoom": 13, "query": "Lackawanna County, Pennsylvania, USA"},
    "Lancaster": {"coords": [40.0379, -76.3055], "zoom": 13, "query": "Lancaster County, Pennsylvania, USA"}
}

selected_region = st.sidebar.selectbox("Select Target Analysis Region", list(REGIONS.keys()))
region_coords = REGIONS[selected_region]["coords"]
region_zoom = REGIONS[selected_region]["zoom"]
region_query = REGIONS[selected_region]["query"]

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
# 1. Federal Data (Chunked Memory Optimization)
@st.cache_data
def load_census_data():
    base_url = "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
    xwalk = pd.read_csv(f"{base_url}/pa_xwalk.csv.gz", usecols=['tabblk2020', 'trct'], dtype=str)
    
    tract_21, tract_16 = pd.DataFrame(), pd.DataFrame()
    for chunk in pd.read_csv(f"{base_url}/wac/pa_wac_S000_JT00_2021.csv.gz", usecols=['w_geocode', 'C000', 'CE03'], dtype={'w_geocode': str}, chunksize=50000):
        tract_21 = pd.concat([tract_21, chunk.merge(xwalk, left_on='w_geocode', right_on='tabblk2020').groupby('trct')[['C000', 'CE03']].sum().reset_index()]).groupby('trct').sum().reset_index()
        
    for chunk in pd.read_csv(f"{base_url}/wac/pa_wac_S000_JT00_2016.csv.gz", usecols=['w_geocode', 'C000', 'CE03'], dtype={'w_geocode': str}, chunksize=50000):
        tract_16 = pd.concat([tract_16, chunk.merge(xwalk, left_on='w_geocode', right_on='tabblk2020').groupby('trct')[['C000', 'CE03']].sum().reset_index()]).groupby('trct').sum().reset_index()
    
    del xwalk 
    df_jobs = pd.merge(tract_21, tract_16, on='trct', suffixes=('_21', '_16'), how='outer').fillna(0)
    df_jobs['job_growth'] = df_jobs['C000_21'] - df_jobs['C000_16']
    df_jobs['high_wage_growth'] = df_jobs['CE03_21'] - df_jobs['CE03_16']
    
    tiger_url = "https://www2.census.gov/geo/tiger/TIGER2021/TRACT/tl_2021_42_tract.zip"
    gdf_tracts = gpd.read_file(tiger_url)
    gdf_tracts['geometry'] = gdf_tracts['geometry'].simplify(tolerance=0.001, preserve_topology=True)
    
    gdf_mapped = gdf_tracts.merge(df_jobs, left_on='GEOID', right_on='trct', how='left')
    for col in ['job_growth', 'high_wage_growth', 'C000_21']: gdf_mapped[col] = gdf_mapped[col].fillna(0)
        
    gdf_mapped['baseline_home_value'] = 180000 + (gdf_mapped['high_wage_growth'] * 1200) + (gdf_mapped['C000_21'] * 45)
    gdf_mapped['baseline_home_value'] = gdf_mapped['baseline_home_value'].clip(lower=95000, upper=650000)
    return gdf_mapped

# 2. Capital Velocity Data
@st.cache_data
def load_permit_data():
    wprdc_url = "https://data.wprdc.org/api/3/action/datastore_search"
    params = {'resource_id': '20162fb2-7a09-43c1-b0b3-34e87754d9a8', 'q': 'COMMERCIAL', 'limit': 1000}
    try:
        response = requests.get(wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        df_permits = pd.DataFrame(response.json()['result']['records'])
        if df_permits.empty: return gpd.GeoDataFrame()
        df_permits['cost'] = pd.to_numeric(df_permits.get('estimated_cost', 0), errors='coerce').fillna(0)
        lat_col = 'latitude' if 'latitude' in df_permits.columns else 'y'
        lon_col = 'longitude' if 'longitude' in df_permits.columns else 'x'
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        return gpd.GeoDataFrame(df_permits, geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]), crs="EPSG:4326")[lambda x: x['cost'] > 0]
    except: return gpd.GeoDataFrame()

# 1. Federal Data (Prebuilt Versioned GeoParquet Snapshot keyed on manifest metadata)
@st.cache_data
def load_census_data(snapshot_id: str, file_name: str) -> gpd.GeoDataFrame:
    snapshot_path = DATA_DIR / file_name
    gdf_mapped = gpd.read_parquet(snapshot_path)
    gdf_mapped["GEOID"] = gdf_mapped["GEOID"].astype(str)
    for col in ["job_growth", "high_wage_growth", "baseline_jobs"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)
    gdf_mapped["home_value_display"] = gdf_mapped["median_home_value"].apply(format_home_value)
    return gdf_mapped
# 3. True Polygon OSM Loaders
osm_tags = {'amenity': ['bank', 'hospital', 'childcare', 'university', 'college', 'clinic', 'dentist', 'pharmacy'], 'shop': ['supermarket', 'mall', 'wholesale'], 'healthcare': ['hospital', 'clinic', 'center']}

@st.cache_data
def load_osm_regional(query_str):
    if not query_str: return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=osm_tags)
        if not gdf.empty: return gdf.to_crs(epsg=4326)
    except: pass
    return gpd.GeoDataFrame()

@st.cache_data
def load_osm_tract(wkt_polygon):
    from shapely import wkt
    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=osm_tags)
        if not gdf.empty: return gdf.to_crs(epsg=4326)
    except: pass
    return gpd.GeoDataFrame()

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
# 4. Federal Boundaries
@st.cache_data
def load_federal_boundaries(layer_type):
    url = "https://services6.arcgis.com/zDzo4EZXf1AjkPjO/ArcGIS/rest/services/Qualified_Census_Tracts_2025/FeatureServer/0/query" if layer_type == "QCT" else "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Opportunity_Zones/FeatureServer/0/query"
    out_fields = "GEOID,TRACT,NAME" if layer_type == "QCT" else "TRACT,STATE_NAME"
    where_clause = "GEOID LIKE '42%'" if layer_type == "QCT" else "TRACT LIKE '42%'"
    all_features = []
    offset = 0
    while offset < 4000:
        params = {"where": where_clause, "outFields": out_fields, "resultRecordCount": 1000, "resultOffset": offset, "f": "geojson"}
        try:
            response = requests.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if response.ok:
                features = response.json().get("features", [])
                if not features: break
                all_features.extend(features)
                if len(features) < 1000: break
                offset += 1000
            else: break
        except: break
    if all_features:
        gdf = gpd.GeoDataFrame.from_features({"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326")
        if not gdf.empty:
            gdf['geometry'] = gdf['geometry'].simplify(tolerance=0.001, preserve_topology=True)
            return gdf
    return gpd.GeoDataFrame()

# --- INITIALIZE & LOAD DATA ---
with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
    try:
        gdf_mapped = load_census_data()
        gdf_qct = load_federal_boundaries("QCT")
        gdf_oz = load_federal_boundaries("OZ")
        gdf_permits = load_permit_data() if selected_region == "Pittsburgh" else gpd.GeoDataFrame()
        
        gdf_infra = load_osm_regional(region_query)
        if gdf_infra.empty and not gdf_mapped.empty:
            active_row = gdf_mapped[gdf_mapped['GEOID'] == st.session_state.selected_geoid]
            if not active_row.empty:
                buffered_wkt = gpd.GeoSeries([active_row.geometry.iloc[0]], crs="EPSG:4326").to_crs(epsg=3857).buffer(500).to_crs(epsg=4326).iloc[0].wkt
                gdf_infra = load_osm_tract(buffered_wkt)
    except Exception as e:
        st.error(f"Failed to load core data: {e}")
        st.stop()

# --- DYNAMIC SPATIAL SPILLOVER HALO CALCULATION ---
halo_radius_m, base_radius_m, spillover_geoids, zone_type, halo_radius_miles = 0, 0, [], "Unknown", 0
primary_geoid = st.session_state.selected_geoid
active_mods = st.session_state.tract_modifications.get(primary_geoid, [])

if active_mods:
    for anchor in active_mods:
        if "Large" in anchor: base_radius_m = max(base_radius_m, 8046) 
        elif "Medium" in anchor: base_radius_m = max(base_radius_m, 3218)
        elif "Small" in anchor: base_radius_m = max(base_radius_m, 1609)
        
    if base_radius_m > 0 and not gdf_mapped.empty:
        try:
            active_tract_geom = gdf_mapped[gdf_mapped['GEOID'] == primary_geoid]
            if not active_tract_geom.empty:
                target_geom_3857 = active_tract_geom.to_crs(epsg=3857).geometry.iloc[0]
                tract_area_sqkm = target_geom_3857.area / 1e6
                if tract_area_sqkm < 2.0: zone_type, multiplier = "Dense Urban", 0.70
                elif tract_area_sqkm < 10.0: zone_type, multiplier = "Suburban", 1.0
                elif tract_area_sqkm < 50.0: zone_type, multiplier = "Exurban / Rural", 2.0
                else: zone_type, multiplier = "Deep Rural", 4.0
                
                halo_radius_m = base_radius_m * multiplier
                halo_radius_miles = round(halo_radius_m / 1609.34, 1)
                buffer_4326 = gpd.GeoSeries([target_geom_3857], crs="EPSG:3857").buffer(halo_radius_m).to_crs(epsg=4326).iloc[0]
                spillover_geoids = gdf_mapped[(gdf_mapped.intersects(buffer_4326)) & (gdf_mapped['GEOID'] != primary_geoid)]['GEOID'].astype(str).tolist()
        except: pass

def get_home_value_tooltip_alias(acs_live: bool, acs_year: str) -> str:
    if acs_live:
        return f"Median Home Value (ACS {acs_year} B25077_001E):"
    return "Median Home Value (ACS):"
# --- DIAGNOSTIC EVALUATION ---
qct_ids = set(gdf_qct['GEOID'].astype(str)) if not gdf_qct.empty and 'GEOID' in gdf_qct.columns else set()
oz_ids = set(gdf_oz['TRACT'].astype(str)) if not gdf_oz.empty and 'TRACT' in gdf_oz.columns else set()
high_wage_threshold = np.percentile(gdf_mapped['high_wage_growth'].dropna(), 75)

def evaluate_investment_risk(row):
    geoid, growth, high_wage = str(row['GEOID']), row['job_growth'], row['high_wage_growth']
    is_distressed = (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
    job_str, hw_str = f"Net job change: {int(growth):+d}", f"High-Wage change: {int(high_wage):+d}"
    if growth <= -30: return f"Severely Disadvantaged | {job_str} | {hw_str}."
    elif is_distressed: return f"High-Risk / Caution | {job_str} | {hw_str}." if growth < -10 else f"Distressed / Stagnant | {job_str} | {hw_str}." if growth < 20 else f"Distressed / High-Growth | {job_str} | {hw_str}."
    else: return f"High Opportunity Hub | {job_str} | {hw_str}." if (high_wage >= high_wage_threshold and growth > 10) else f"Declining Standard Tract | {job_str} | {hw_str}." if growth < -10 else f"Stable | {job_str} | {hw_str}."

def get_tab1_home_value_label(is_verified: bool, acs_year: str) -> str:
    if is_verified:
        return f"Host Median Home Value (ACS {acs_year})"
    return "Host Median Home Value (ACS)"
gdf_mapped['Investment_Rating'] = gdf_mapped.apply(evaluate_investment_risk, axis=1)

gdf_high_opp = gdf_mapped[gdf_mapped['Investment_Rating'].str.contains("High Opportunity", na=False)].copy()
gdf_high_risk = gdf_mapped[gdf_mapped['Investment_Rating'].str.contains("High-Risk", na=False)].copy()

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
# --- SIDEBAR ---
st.sidebar.markdown("---")
analysis_mode = st.sidebar.radio("Select Map Objective", ["Full Spectrum View (All Tracts)", "Severely Disadvantaged Focus", "Turnaround Target Focus", "High-Growth Scaling Focus", "Counterfactual Simulation"])

base_metric = st.sidebar.radio("Base Heatmap Metric", ["Total Job Growth (All Wages)", "High-Wage Job Growth (Exceeding $40k/yr)"])
metric_col = 'job_growth' if "Total" in base_metric else 'high_wage_growth'

if "Severely Disadvantaged" in analysis_mode:
    filtered_tracts = gdf_mapped[gdf_mapped['job_growth'] <= -30]
    default_high_opp, default_high_risk, default_qct, default_oz = False, True, True, True
elif "Turnaround" in analysis_mode:
    filtered_tracts = gdf_mapped[(gdf_mapped[metric_col] < 20) & (gdf_mapped['Investment_Rating'].str.contains("High-Risk|Distressed", na=False))]
    default_high_opp, default_high_risk, default_qct, default_oz = False, True, True, True
elif "High-Growth" in analysis_mode:
    filtered_tracts = gdf_mapped[gdf_mapped['Investment_Rating'].str.contains("High Opportunity|High-Growth", na=False)]
    default_high_opp, default_high_risk, default_qct, default_oz = True, False, False, False
else:
    min_growth = st.sidebar.slider("Minimum Job Growth Threshold", min_value=int(gdf_mapped[metric_col].min()), max_value=int(gdf_mapped[metric_col].max()), value=int(gdf_mapped[metric_col].min()), step=50)
    filtered_tracts = gdf_mapped[gdf_mapped[metric_col] >= min_growth]
    default_high_opp, default_high_risk, default_qct, default_oz = True, True, True, True

show_permits = st.sidebar.checkbox("Overlay Capital Investment Heatmap (WPRDC)", value=True) if selected_region == "Pittsburgh" else False
show_high_opp = st.sidebar.checkbox("High Opportunity Hubs - Neon Yellow", value=default_high_opp)
show_high_risk = st.sidebar.checkbox("High-Risk / Caution Zones - Neon Red", value=default_high_risk)
show_qct = st.sidebar.checkbox("Distressed Areas (HUD QCT) - Neon Blue", value=default_qct)
show_oz = st.sidebar.checkbox("Opportunity Zones (OZ) - Neon White", value=default_oz)

# --- MAP RENDERING ---
try:
    m = folium.Map(location=region_coords, zoom_start=region_zoom, tiles="OpenStreetMap")
    colormap = None

    if not filtered_tracts.empty:
        global_p5, global_p95 = np.percentile(gdf_mapped[metric_col].dropna(), [5, 95])
        vmin, vmax = min(global_p5, gdf_mapped[metric_col].min()), max(global_p95, gdf_mapped[metric_col].max())
        if vmin == vmax: vmax += 1
        colormap = cm.LinearColormap(colors=['#d73027', '#fee08b', '#1a9850'], vmin=vmin, vmax=vmax)
        colormap.caption = f'Net Growth: {base_metric} (Absolute Statewide Scale)'

        def style_job_base(feature):
            geoid = str(feature['properties'].get('GEOID'))
            is_selected = (geoid == st.session_state.selected_geoid)
            has_mod = geoid in st.session_state.tract_modifications and len(st.session_state.tract_modifications[geoid]) > 0
            is_halo = geoid in spillover_geoids
            
            if has_mod: return {'fillColor': '#00FF00', 'color': '#000000', 'weight': 3.5, 'fillOpacity': 0.85}
            elif is_halo: return {'fillColor': '#00BFFF', 'color': '#00BFFF', 'weight': 2.5, 'dashArray': '5, 5', 'fillOpacity': 0.45}
            elif is_selected: return {'fillColor': '#9400D3', 'color': '#000000', 'weight': 3.5, 'fillOpacity': 0.85}
            else: return {'fillColor': colormap(feature['properties'][metric_col]) if feature['properties'][metric_col] is not None else 'transparent', 'color': '#333333', 'weight': 0.4, 'fillOpacity': 0.75}

        # User-Friendly Layer Name 1
        folium.GeoJson(
            filtered_tracts, 
            name='Job Creation Heatmap (Census LEHD Net Job Growth)', 
            style_function=style_job_base, 
            tooltip=folium.features.GeoJsonTooltip(fields=['GEOID', 'job_growth', 'high_wage_growth', 'baseline_home_value', 'Investment_Rating'], aliases=['Tract:', 'Total Growth:', 'High-Wage Growth:', 'Est. Home Value:', 'Rating:'], style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;")
        ).add_to(m)

    # User-Friendly Layer Name 2
    sim_group = folium.FeatureGroup(name="Simulated Interventions (Your Deployed Anchors)")
    for geoid, mods in st.session_state.tract_modifications.items():
        if mods:
            tract_geom = gdf_mapped[gdf_mapped['GEOID'].astype(str) == geoid]
            if not tract_geom.empty:
                centroid = tract_geom.geometry.centroid.iloc[0]
                marker_desc = f"Simulated intervention marker for Census Tract {geoid}: {', '.join(mods)}"
                folium.Marker(
                    location=[centroid.y, centroid.x],
                    popup=f"Tract {geoid}: {', '.join(mods)}",
                    tooltip=marker_desc,
                    alt=marker_desc,
                    icon=folium.Icon(color='green', icon='industry', prefix='fa'),
                ).add_to(sim_group)
    sim_group.add_to(m)

    # User-Friendly Layer Name 3
    if show_permits and not gdf_permits.empty: 
        HeatMap([[row.geometry.y, row.geometry.x, row['cost']] for idx, row in gdf_permits.iterrows()], name="Capital Investment Density (Recent Commercial Permits)", radius=15, blur=10).add_to(m)
        
    # User-Friendly Layer Names 4 - 7
    if show_high_opp and not gdf_high_opp.empty: folium.GeoJson(gdf_high_opp, name="High Opportunity Hubs (Top 25% Wage Growth Areas)", style_function=lambda x: {'color': '#FFFF00', 'weight': 3.0, 'fillColor': '#FFFF00', 'fillOpacity': 0.3, 'dashArray': '2, 2'}).add_to(m)
    if show_high_risk and not gdf_high_risk.empty: folium.GeoJson(gdf_high_risk, name="High-Risk / Caution Zones (Declining Distressed Areas)", style_function=lambda x: {'color': '#FF0055', 'weight': 3.5, 'fillColor': '#FF0055', 'fillOpacity': 0.3, 'dashArray': '5, 3'}).add_to(m)
    if show_qct and not gdf_qct.empty: folium.GeoJson(gdf_qct, name="HUD Qualified Census Tracts (Federal Low-Income Zones)", style_function=lambda x: {'color': '#00FFFF', 'weight': 3.5, 'fillColor': '#00FFFF', 'fillOpacity': 0.25, 'dashArray': '4, 4'}).add_to(m)
    if show_oz and not gdf_oz.empty: folium.GeoJson(gdf_oz, name="Federal Opportunity Zones (Tax Deferment Eligible)", style_function=lambda x: {'color': '#FFFFFF', 'weight': 3.5, 'fillColor': '#FFFFFF', 'fillOpacity': 0.25}).add_to(m)

    # Generate the Layer Control Checkbox FIRST...
    folium.LayerControl(collapsed=False).add_to(m)
    
    # ...And inject the Colormap Legend LAST so it doesn't show up as 'macro_element_div_4'
    if colormap:
        colormap.add_to(m)

    map_output = st_folium(m, width=None, returned_objects=['last_clicked'], height=500)

    if map_output and map_output.get('last_clicked'):
        click_lat, click_lng = map_output['last_clicked']['lat'], map_output['last_clicked']['lng']
        containing_tract = gdf_mapped[gdf_mapped.contains(Point(click_lng, click_lat))]
        if not containing_tract.empty:
            clicked_geoid = str(containing_tract.iloc[0]['GEOID'])
            if st.session_state.selected_geoid != clicked_geoid:
                st.session_state.selected_geoid = clicked_geoid
                st.rerun()
except Exception as e:
    st.error(f"Map Rendering Error: {str(e)}")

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
    avg_job_growth = filtered_tracts['job_growth'].mean()
    avg_hw_growth = filtered_tracts['high_wage_growth'].mean()
    avg_home_val = filtered_tracts['baseline_home_value'].mean()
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
    f"Simulated interventions deployed on {deployed_tract_count} tract(s). "
    f"Currently selected tract: {st.session_state.selected_geoid}."
)
render_viz_summary(
    "Pennsylvania Economic & Infrastructure Map Summary",
    econ_summary_text,
    region_label="Pennsylvania Economic and Infrastructure Map Summary",
)

tract_search = st.text_input(
    "Filter Companion Tract Table by GEOID or Rating",
    value="",
    key="econ_tract_table_search",
    help="Type a Census Tract GEOID or rating keyword to narrow the companion data table.",
)
table_tracts = filtered_tracts[['GEOID', 'C000_21', 'job_growth', 'high_wage_growth', 'baseline_home_value', 'Investment_Rating']].copy() if not filtered_tracts.empty else pd.DataFrame()
if not table_tracts.empty and tract_search.strip():
    q = tract_search.strip().lower()
    table_tracts = table_tracts[
        table_tracts['GEOID'].astype(str).str.lower().str.contains(q, na=False)
        | table_tracts['Investment_Rating'].astype(str).str.lower().str.contains(q, na=False)
    ]
if not table_tracts.empty:
    table_tracts = table_tracts.sort_values(by=metric_col, ascending=False)

render_accessible_table(
    table_tracts,
    caption="Filtered Pennsylvania Census Tracts (Economic & Infrastructure Metrics)",
    columns=['GEOID', 'C000_21', 'job_growth', 'high_wage_growth', 'baseline_home_value', 'Investment_Rating'],
    column_labels={
        'GEOID': 'Tract GEOID',
        'C000_21': 'Baseline Jobs (2021)',
        'job_growth': 'Total Job Growth (16-21)',
        'high_wage_growth': 'High-Wage Growth (16-21)',
        'baseline_home_value': 'Est. Home Value',
        'Investment_Rating': 'Investment Rating',
    },
    formatters={
        'C000_21': lambda v: f"{int(v):,}" if pd.notna(v) else "0",
        'job_growth': lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
        'high_wage_growth': lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
        'baseline_home_value': lambda v: f"${int(v):,}" if pd.notna(v) else "N/A",
    },
    page_size=15,
    key_prefix="econ_tracts_table",
    empty_message="No census tracts match the current filters.",
)

# ==========================================
# --- TRACT INSPECTOR & I-O DASHBOARD ---
# ==========================================
st.markdown("---")
render_heading(f"Interactive Tract Inspector (Selected Tract: {st.session_state.selected_geoid})", level=3, emoji="📍")

selector_source = filtered_tracts if not filtered_tracts.empty else gdf_mapped
tract_geoids = selector_source['GEOID'].astype(str).tolist()
if str(st.session_state.selected_geoid) not in tract_geoids and str(st.session_state.selected_geoid) in set(gdf_mapped['GEOID'].astype(str)):
    tract_geoids.insert(0, str(st.session_state.selected_geoid))

tract_label_map = {}
for _, trow in gdf_mapped[gdf_mapped['GEOID'].astype(str).isin(tract_geoids)].iterrows():
    gid = str(trow['GEOID'])
    rating_short = str(trow['Investment_Rating']).split('|')[0].strip()
    tract_label_map[gid] = f"Tract {gid} — {rating_short} (Job Growth: {int(trow['job_growth']):+d})"

if tract_geoids:
    current_idx = tract_geoids.index(str(st.session_state.selected_geoid)) if str(st.session_state.selected_geoid) in tract_geoids else 0
    chosen_geoid = st.selectbox(
        "Select Census Tract to Inspect (Keyboard & Screen Reader Selector)",
        options=tract_geoids,
        index=current_idx,
        format_func=lambda gid: tract_label_map.get(gid, f"Tract {gid}"),
        key="econ_keyboard_tract_selector",
        help="Use keyboard arrows and Enter to select any filtered census tract without clicking on the map.",
    )
    df["acs_home_value"] = pd.to_numeric(df["B25077_001E"], errors="coerce")
    df.loc[df["acs_home_value"] <= 0, "acs_home_value"] = np.nan
    if chosen_geoid != st.session_state.selected_geoid:
        st.session_state.selected_geoid = chosen_geoid
        st.rerun()

selected_row = gdf_mapped[gdf_mapped['GEOID'].astype(str) == st.session_state.selected_geoid]

if not selected_row.empty:
    row_data = selected_row.iloc[0]
    base_j, base_val = row_data['C000_21'], row_data['baseline_home_value']
    
    detected_features = []
    if not gdf_infra.empty:
        active_geom = selected_row.geometry.iloc[0]
        local_infra = gdf_infra[gdf_infra.intersects(active_geom)]
        for _, row in local_infra.iterrows():
            val = row.get('amenity') or row.get('healthcare') or row.get('shop')
            if pd.notna(val):
                detected_features.append(str(val).replace('_', ' ').title())
    detected_features = list(set(detected_features))
    
    jg = int(row_data['job_growth'])
    if jg <= -50: trend_word, trend_color = "Severe Historical Decline", "red"
    elif jg < 0: trend_word, trend_color = "Contracting Job Market", "orange"
    elif jg == 0: trend_word, trend_color = "Stagnant Market", "gray"
    elif jg < 50: trend_word, trend_color = "Moderate Growth", "green"
    else: trend_word, trend_color = "Rapid Economic Expansion", "green"

    has_med = any(x in detected_features for x in ['Hospital', 'Clinic', 'Dentist', 'Doctors', 'Pharmacy'])
    has_food = any(x in detected_features for x in ['Supermarket', 'Convenience', 'Mall'])
    has_edu = any(x in detected_features for x in ['University', 'College'])
    has_fin = any(x in detected_features for x in ['Bank'])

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
    if base_j > 3000:
        if has_med and not has_edu: likely_anchor, dream_anchor = "Medium / Regional-Scale College / University", "Large / Enterprise Mega-Scale Tech Campus"
        elif has_edu and not has_med: likely_anchor, dream_anchor = "Medium / Regional Hospital", "Large / Enterprise Mega-Scale Advanced Manufacturing"
        else: likely_anchor, dream_anchor = "Medium / Regional Bus Rapid Transit (BRT)", "Large / Enterprise Smart Freight Corridor"
    elif base_j > 800:
        if has_food and has_fin: likely_anchor, dream_anchor = "Small / Community-Scale Childcare Facility", "Medium / Regional Hospital"
        elif has_food and not has_fin: likely_anchor, dream_anchor = "Small / Community-Scale Bank", "Medium / Regional-Scale Tech / R&D Campus"
        else: likely_anchor, dream_anchor = "Small / Community-Scale Grocery Store", "Large / Enterprise Mega-Scale Hospital"
    else:
        if has_food: likely_anchor, dream_anchor = "Small / Community EV Charging Hub", "Medium / Regional-Scale Advanced Manufacturing"
        else: likely_anchor, dream_anchor = "Small / Community-Scale Childcare", "Small / Community-Scale Bank"

# 2. Capital Velocity Data (Live volatile source with bounded 24h TTL)
@st.cache_data(ttl=86400)
def load_permit_data():
    wprdc_url = "https://data.wprdc.org/api/3/action/datastore_search"
    params = {"resource_id": "20162fb2-7a09-43c1-b0b3-34e87754d9a8", "q": "COMMERCIAL", "limit": 1000}
    try:
        response = requests.get(wprdc_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame()
        df_permits["cost"] = pd.to_numeric(df_permits.get("estimated_cost", 0), errors="coerce").fillna(0)
        lat_col = "latitude" if "latitude" in df_permits.columns else "y"
        lon_col = "longitude" if "longitude" in df_permits.columns else "x"
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        return gpd.GeoDataFrame(
            df_permits,
            geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
            crs="EPSG:4326",
        )[lambda x: x["cost"] > 0]
    except Exception:
        return gpd.GeoDataFrame()
    col_info, col_controls = st.columns([1, 1.2])
    
    with col_info:
        st.markdown(f"- **Baseline Jobs:** `{int(base_j):,}`\n- **Job Growth (16-21):** `{jg:+d}` (:{trend_color}[{trend_word}])\n- **Est. Home Value:** `${int(base_val):,}`")
        st.markdown(f"{decorative_icon('🔍')} **Existing Infrastructure Context (OSM):**", unsafe_allow_html=True)
        if detected_features:
            for feat in detected_features: st.markdown(f"- {decorative_icon('✅')} Detected: `{feat}`", unsafe_allow_html=True)
        else:
            st.markdown("- *No major commercial anchors detected via OpenStreetMap in this specific block.*")
        st.success(f"**Highly Probable Fit (Based on OSM gaps):** {likely_anchor}")
        st.info(f"**Dream Catalyst Scenario:** {dream_anchor}")

    with col_controls:
        current_mods = st.session_state.tract_modifications.get(st.session_state.selected_geoid, [])
        feature_options = [
            "Small / Community-Scale Hospital / Medical Center", "Medium / Regional-Scale Hospital / Medical Center", "Large / Enterprise Mega-Scale Hospital / Medical Center",
            "Small / Community-Scale Grocery Store / Supermarket", "Medium / Regional-Scale Grocery Store / Supermarket", "Large / Enterprise Mega-Scale Grocery Store / Supermarket",
            "Small / Community-Scale College / University", "Medium / Regional-Scale College / University", "Large / Enterprise Mega-Scale College / University",
            "Small / Community-Scale Fulfillment / Logistics Hub", "Medium / Regional-Scale Fulfillment / Logistics Hub", "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub",
            "Small / Community-Scale Bank / Financial Institution", "Medium / Regional-Scale Bank / Financial Institution", "Large / Enterprise Mega-Scale Bank / Financial Institution",
            "Small / Community-Scale Childcare Facility", "Medium / Regional-Scale Childcare Facility", "Large / Enterprise Mega-Scale Childcare Facility",
            "Small / Community-Scale Advanced Manufacturing", "Medium / Regional-Scale Advanced Manufacturing", "Large / Enterprise Mega-Scale Advanced Manufacturing",
            "Small / Community-Scale Tech / R&D Campus", "Medium / Regional-Scale Tech / R&D Campus", "Large / Enterprise Mega-Scale Tech / R&D Campus",
            "Small / Community EV Charging & Micro-Grid Hub", "Medium / Regional Complete Streets & Pedestrianization", "Medium / Regional Bus Rapid Transit (BRT) Corridor",
            "Large / Enterprise Smart Freight Corridor", "Large / Enterprise High-Speed Rail & Transit Hub"
        ]
        
        with st.form(key=f"sim_form_{st.session_state.selected_geoid}"):
            selected_adds = st.multiselect("Select Anchors to Deploy:", options=feature_options, default=current_mods)
            c1, c2 = st.columns([1, 1])
            run_sim = c1.form_submit_button("Load Simulation")
            clear_sim = c2.form_submit_button("Clear Tract")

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
def load_osm_regional(query_str):
    if not query_str:
        return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=osm_tags)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except Exception:
        pass
    return gpd.GeoDataFrame()
        if run_sim:
            st.session_state.tract_modifications[st.session_state.selected_geoid] = selected_adds
            st.rerun()
        if clear_sim:
            st.session_state.tract_modifications[st.session_state.selected_geoid] = []
            st.rerun()

    # --- I-O MATH ---
    st.markdown("---")
    render_heading("Projected Input-Output (I-O) Impact", level=3, emoji="📊")
    
    io_matrix = {
        "Small / Community-Scale Hospital / Medical Center": {"capex": 15, "const": 45, "direct": 50, "indirect": 15, "induced": 20, "tax": 450000, "retail": 12, "housing": 0.025},
        "Medium / Regional-Scale Hospital / Medical Center": {"capex": 150, "const": 400, "direct": 300, "indirect": 120, "induced": 150, "tax": 3500000, "retail": 75, "housing": 0.080},
        "Large / Enterprise Mega-Scale Hospital / Medical Center": {"capex": 500, "const": 1400, "direct": 700, "indirect": 350, "induced": 420, "tax": 12000000, "retail": 190, "housing": 0.160},
        "Small / Community-Scale Grocery Store / Supermarket": {"capex": 2, "const": 10, "direct": 25, "indirect": 6, "induced": 10, "tax": 60000, "retail": 5, "housing": 0.015},
        "Medium / Regional-Scale Grocery Store / Supermarket": {"capex": 18, "const": 50, "direct": 90, "indirect": 28, "induced": 35, "tax": 280000, "retail": 22, "housing": 0.045},
        "Large / Enterprise Mega-Scale Grocery Store / Supermarket": {"capex": 45, "const": 120, "direct": 210, "indirect": 75, "induced": 85, "tax": 750000, "retail": 55, "housing": 0.075},
        "Small / Community-Scale College / University": {"capex": 40, "const": 110, "direct": 120, "indirect": 45, "induced": 70, "tax": 150000, "retail": 40, "housing": 0.050},
        "Medium / Regional-Scale College / University": {"capex": 180, "const": 500, "direct": 350, "indirect": 160, "induced": 240, "tax": 600000, "retail": 120, "housing": 0.100},
        "Large / Enterprise Mega-Scale College / University": {"capex": 600, "const": 1800, "direct": 800, "indirect": 420, "induced": 650, "tax": 2200000, "retail": 320, "housing": 0.180},
        "Small / Community-Scale Fulfillment / Logistics Hub": {"capex": 25, "const": 70, "direct": 75, "indirect": 30, "induced": 25, "tax": 400000, "retail": 14, "housing": 0.020},
        "Medium / Regional-Scale Fulfillment / Logistics Hub": {"capex": 120, "const": 350, "direct": 250, "indirect": 115, "induced": 90, "tax": 1800000, "retail": 50, "housing": 0.060},
        "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub": {"capex": 350, "const": 1000, "direct": 500, "indirect": 260, "induced": 190, "tax": 4500000, "retail": 110, "housing": 0.110},
        "Small / Community-Scale Bank / Financial Institution": {"capex": 2, "const": 8, "direct": 6, "indirect": 2, "induced": 3, "tax": 25000, "retail": 1, "housing": 0.005},
        "Medium / Regional-Scale Bank / Financial Institution": {"capex": 10, "const": 30, "direct": 22, "indirect": 8, "induced": 10, "tax": 150000, "retail": 4, "housing": 0.020},
        "Large / Enterprise Mega-Scale Bank / Financial Institution": {"capex": 75, "const": 250, "direct": 180, "indirect": 75, "induced": 90, "tax": 1200000, "retail": 25, "housing": 0.055},
        "Small / Community-Scale Childcare Facility": {"capex": 0.3, "const": 3, "direct": 8, "indirect": 2, "induced": 3, "tax": 8000, "retail": 2, "housing": 0.010},
        "Medium / Regional-Scale Childcare Facility": {"capex": 2, "const": 15, "direct": 28, "indirect": 8, "induced": 12, "tax": 45000, "retail": 6, "housing": 0.025},
        "Large / Enterprise Mega-Scale Childcare Facility": {"capex": 8, "const": 40, "direct": 85, "indirect": 25, "induced": 35, "tax": 180000, "retail": 18, "housing": 0.050},
        "Small / Community-Scale Advanced Manufacturing": {"capex": 20, "const": 60, "direct": 40, "indirect": 35, "induced": 20, "tax": 200000, "retail": 8, "housing": 0.030},
        "Medium / Regional-Scale Advanced Manufacturing": {"capex": 85, "const": 250, "direct": 180, "indirect": 160, "induced": 85, "tax": 900000, "retail": 35, "housing": 0.075},
        "Large / Enterprise Mega-Scale Advanced Manufacturing": {"capex": 400, "const": 1100, "direct": 600, "indirect": 550, "induced": 320, "tax": 3800000, "retail": 140, "housing": 0.140},
        "Small / Community-Scale Tech / R&D Campus": {"capex": 12, "const": 35, "direct": 60, "indirect": 15, "induced": 45, "tax": 350000, "retail": 18, "housing": 0.040},
        "Medium / Regional-Scale Tech / R&D Campus": {"capex": 80, "const": 220, "direct": 300, "indirect": 80, "induced": 240, "tax": 1600000, "retail": 90, "housing": 0.110},
        "Large / Enterprise Mega-Scale Tech / R&D Campus": {"capex": 300, "const": 850, "direct": 950, "indirect": 260, "induced": 750, "tax": 5500000, "retail": 280, "housing": 0.210},
        "Small / Community EV Charging & Micro-Grid Hub": {"capex": 5, "const": 15, "direct": 5, "indirect": 5, "induced": 5, "tax": 40000, "retail": 10, "housing": 0.015},
        "Medium / Regional Complete Streets & Pedestrianization": {"capex": 45, "const": 150, "direct": 20, "indirect": 15, "induced": 50, "tax": 800000, "retail": 350, "housing": 0.060}, 
        "Medium / Regional Bus Rapid Transit (BRT) Corridor": {"capex": 120, "const": 400, "direct": 150, "indirect": 60, "induced": 90, "tax": 1500000, "retail": 200, "housing": 0.080},
        "Large / Enterprise Smart Freight Corridor": {"capex": 600, "const": 1800, "direct": 150, "indirect": 800, "induced": 200, "tax": 5000000, "retail": 100, "housing": 0.050}, 
        "Large / Enterprise High-Speed Rail & Transit Hub": {"capex": 800, "const": 2500, "direct": 400, "indirect": 200, "induced": 300, "tax": 8000000, "retail": 500, "housing": 0.250}
    }
    
    tot_capex, tot_const, tot_direct, tot_indirect, tot_induced, tot_tax, tot_retail, tot_housing_pct = 0, 0, 0, 0, 0, 0, 0, 0.0
    has_commercial, has_transit, max_build_years = False, False, 1 
    job_categories = set()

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
            st.dataframe(pd.DataFrame(provenance_rows), width="stretch", hide_index=True)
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
            st.dataframe(sources_df, width="stretch", hide_index=True)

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
        st.dataframe(pd.DataFrame(io_rows), width="stretch", hide_index=True)
def load_osm_tract(wkt_polygon):
    from shapely import wkt

    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=osm_tags)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except Exception:
        pass
    return gpd.GeoDataFrame()
    if current_mods:
        dream_flags, stretch_flags, plausible_flags = [], [], []
        
        for anchor_name in current_mods:
            if ("Mega-Scale" in anchor_name or "High-Speed Rail" in anchor_name) and base_j < 1500: dream_flags.append(anchor_name)
            elif ("Regional" in anchor_name or "BRT" in anchor_name) and base_j < 500: stretch_flags.append(anchor_name)
            else: plausible_flags.append(anchor_name)

            if "Mega-Scale Hospital" in anchor_name or "High-Speed Rail" in anchor_name or "Mega-Scale College" in anchor_name or "Mega-Scale Advanced Manufacturing" in anchor_name or "Mega-Scale Tech" in anchor_name: max_build_years = max(max_build_years, 5)
            elif "Regional-Scale Hospital" in anchor_name or "Smart Freight Corridor" in anchor_name or "BRT" in anchor_name or "Large / Enterprise" in anchor_name: max_build_years = max(max_build_years, 3)
            elif "Medium / Regional" in anchor_name or "Small / Community-Scale Hospital" in anchor_name or "University" in anchor_name or "Manufacturing" in anchor_name: max_build_years = max(max_build_years, 2)

            if anchor_name in io_matrix:
                if "Transit" in anchor_name or "BRT" in anchor_name or "Complete Streets" in anchor_name or "Freight" in anchor_name: has_transit = True
                elif "Campus" in anchor_name or "Hospital" in anchor_name or "Hub" in anchor_name: has_commercial = True
                
                if "Hospital" in anchor_name: job_categories.update(["Clinical Healthcare", "Medical Admin", "Facilities Ops"])
                elif "Grocery" in anchor_name: job_categories.update(["Retail Sales", "Inventory Mgt", "Customer Service"])
                elif "College" in anchor_name: job_categories.update(["Higher Education", "Research", "Campus Admin"])
                elif "Fulfillment" in anchor_name: job_categories.update(["Logistics", "Warehousing", "Supply Chain Ops"])
                elif "Bank" in anchor_name: job_categories.update(["Financial Services", "Wealth Mgt", "Retail Banking"])
                elif "Childcare" in anchor_name: job_categories.update(["Early Education", "Caregiving"])
                elif "Manufacturing" in anchor_name: job_categories.update(["Precision Manufacturing", "Engineering", "Assembly"])
                elif "Tech" in anchor_name: job_categories.update(["Software Engineering", "R&D", "Data Science"])
                elif "Transit" in anchor_name or "BRT" in anchor_name or "Rail" in anchor_name or "Complete Streets" in anchor_name: job_categories.update(["Transit Operations", "Fleet Maintenance", "Civil Engineering"])

# 4. Federal Boundaries (Prebuilt Versioned GeoParquet Snapshot keyed on manifest metadata)
@st.cache_data
def load_federal_boundaries(layer_type: str, snapshot_id: str, file_name: str) -> gpd.GeoDataFrame:
    snapshot_path = DATA_DIR / file_name
    if not snapshot_path.exists():
        return gpd.GeoDataFrame()
    return gpd.read_parquet(snapshot_path)
                d = io_matrix[anchor_name]
                tot_capex += d["capex"]; tot_const += d["const"]; tot_direct += d["direct"]
                tot_indirect += d["indirect"]; tot_induced += d["induced"]; tot_tax += d["tax"]
                tot_retail += d["retail"]; tot_housing_pct += d["housing"]

        render_heading("Deployment Feasibility Analysis", level=4, emoji="🎯")
        if plausible_flags: st.success(f"**Plausible Fit:** {', '.join(plausible_flags)}")
        if stretch_flags: st.warning(f"**Stretch Goal:** {', '.join(stretch_flags)}")
        if dream_flags: st.error(f"**Dream Scenario:** {', '.join(dream_flags)}")
    
    synergy_active = has_commercial and has_transit
    synergy_multiplier = 1.25 if synergy_active else 1.0

def score_investment_risk(gdf_mapped, gdf_qct, gdf_oz):
    """Vectorized investment risk scoring for census tracts against QCT and OZ overlays."""
    scored = gdf_mapped.copy()
    if scored.empty:
        scored["Investment_Rating"] = pd.Series(dtype=object, index=scored.index)
        return scored, scored.copy(), scored.copy()

    qct_ids = (
        set(gdf_qct["GEOID"].dropna().astype(str))
        if gdf_qct is not None and not gdf_qct.empty and "GEOID" in gdf_qct.columns
        else set()
    )
    if gdf_oz is not None and not gdf_oz.empty and "TRACT" in gdf_oz.columns:
        oz_ids = {t for t in gdf_oz["TRACT"].dropna().astype(str) if t}
    elif gdf_oz is not None and not gdf_oz.empty and "GEOID" in gdf_oz.columns:
        oz_ids = {t for t in gdf_oz["GEOID"].dropna().astype(str) if t}
    else:
        oz_ids = set()
    if synergy_active:
        st.success("**Transit-Oriented Development (TOD) Synergy Activated!** Labor pool expands by 25%.")

    tot_direct = int(tot_direct * synergy_multiplier)
    tot_indirect = int(tot_indirect * synergy_multiplier)
    tot_induced = int(tot_induced * synergy_multiplier)
    tot_retail = int(tot_retail * synergy_multiplier)
    tot_tax = int(tot_tax * synergy_multiplier)
    tot_housing_pct = tot_housing_pct * synergy_multiplier
            
    local_capture, halo_capture = 0.40, 0.60
    primary_indirect, primary_induced, primary_retail = tot_indirect * local_capture, tot_induced * local_capture, tot_retail * local_capture
    primary_jobs_created = tot_direct + primary_indirect + primary_induced + primary_retail
    primary_proj_jobs = base_j + primary_jobs_created
    primary_proj_val = base_val * (1 + tot_housing_pct)
    
    halo_indirect, halo_induced, halo_retail = tot_indirect * halo_capture, tot_induced * halo_capture, tot_retail * halo_capture
    halo_total_jobs = halo_indirect + halo_induced + halo_retail
    halo_tax = tot_tax * 0.35 
    
    t1, t2, t3 = st.tabs(["Local Host Impact", "Regional Halo Impact", "Temporal Impact Horizon"])
    
    with t1:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
        d2.metric("Total Local Jobs", f"{int(primary_proj_jobs):,}", delta=f"+{int(primary_jobs_created)} net local lift")
        d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
        d4.metric("Est. Host Median Home Value", f"${int(primary_proj_val):,}", delta=f"${int(primary_proj_val - base_val):+,} ({tot_housing_pct*100:+.1f}%)")
        
    with t2:
        if current_mods: st.info(f"The model detected a **{zone_type}** topology, dynamically adjusting the trade area radius to **{halo_radius_miles} miles**.")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Spillover Job Creation", f"+{int(halo_total_jobs)} jobs")
        h2.metric("Halo Retail/Dining Lift", f"+{int(halo_retail)} service jobs")
        h3.metric("Halo Municipal Tax Lift", f"+${halo_tax:,.0f}")
        h4.metric("Secondary Housing Bump", f"+{tot_housing_pct*100*0.35:.1f}% avg lift")
        
    with t3:
        if current_mods:
            core_sectors = ", ".join(list(job_categories)[:6]) if job_categories else "Mixed Commercial Operations"
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown(f"#### Phase 1: Years 0 - {max_build_years} (Development)")
                st.markdown(f"- **Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering.")
                st.markdown(f"- **Construction Jobs:** {tot_const:,} (Temporary Peak)")
                st.markdown(f"- **CapEx Deployed:** ${tot_capex}M")
            with c2:
                st.markdown(f"#### Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)")
                st.markdown(f"- **Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**.")
                st.markdown(f"- **Direct Hiring:** {tot_direct:,} jobs")
                st.markdown(f"- **Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})")
            with c3:
                st.markdown(f"#### Phase 3: Years {max_build_years + 4}+ (Maturation)")
                st.markdown(f"- **Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services.")
                st.markdown(f"- **Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs.")
                st.markdown(f"- **Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.")
import os
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Dict, List, Tuple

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
    get_memoized_scenario_exports,
    resolve_region_geoid,
)

logger = logging.getLogger(__name__)

def main() -> None:
    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    inject_a11y_styles(theme="light")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")

    sim_live_region = mount_live_region("econ-sim-status", politeness="polite")
    kpi_live_region = mount_live_region("econ-kpi-status", politeness="polite")
    alert_live_region = mount_live_region("econ-alert-status", politeness="assertive")

    data_config = build_data_config()
# Prevent OpenStreetMap from hanging the cloud server
ox.settings.timeout = 20

STARTUP_MAX_WORKERS = 6
CENSUS_MAX_WORKERS = 4
_HTTP_SESSION = None
_HTTP_SESSION_LOCK = threading.Lock()


def get_http_session():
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

def _render_app() -> None:
    # Prevent OpenStreetMap from hanging the cloud server
    ox.settings.timeout = 20

    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")
    sim_live_region = mount_live_region("econ-sim-status", politeness="polite")
    kpi_live_region = mount_live_region("econ-kpi-status", politeness="polite")
    alert_live_region = mount_live_region("econ-alert-status", politeness="assertive")

    selected_region = st.sidebar.selectbox("Select Target Analysis Region", list(REGIONS.keys()))
    region_coords = REGIONS[selected_region]["coords"]
    region_zoom = REGIONS[selected_region]["zoom"]
    region_query = REGIONS[selected_region]["query"]

    # --- SESSION STATE INITIALIZATION ---
    if "selected_geoid" not in st.session_state:
        st.session_state.selected_geoid = "42003010300"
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
    if "tract_input_overrides" not in st.session_state:
        st.session_state.tract_input_overrides = {}
    if "map_center" not in st.session_state:
        st.session_state.map_center = None
    if "map_zoom" not in st.session_state:
        st.session_state.map_zoom = None

    selected_region = st.sidebar.selectbox("Select Target Analysis Region", list(REGIONS.keys()))
    region_coords = REGIONS[selected_region]["coords"]
    region_zoom = REGIONS[selected_region]["zoom"]
    region_query = REGIONS[selected_region]["query"]

    if "last_region" not in st.session_state:
        st.session_state.last_region = selected_region
    elif selected_region != st.session_state.last_region:
        st.session_state.map_center = None
        st.session_state.map_zoom = None
        st.session_state.last_region = selected_region

    # --- INITIALIZE & LOAD DATA ---
    with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
        try:
            manifest = load_manifest()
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
            lodes_vintage = lodes_meta["vintage"]
            lodes_end_year = lodes_meta.get("end_year", lodes_vintage)

            gdf_mapped = load_census_data(snapshot_id, tiger_meta["file"])
            gdf_qct = load_federal_boundaries("QCT", snapshot_id, qct_meta["file"])
            gdf_oz = load_federal_boundaries("OZ", snapshot_id, oz_meta["file"])

            # Ensure selected_geoid exists in the current TIGER vintage
            if not gdf_mapped.empty and st.session_state.selected_geoid not in set(gdf_mapped["GEOID"]):
                pgh_valid = gdf_mapped[
                    gdf_mapped["GEOID"].str.startswith("42003") & gdf_mapped["median_home_value"].notna()
                ]
                st.session_state.selected_geoid = (
                    str(pgh_valid.iloc[0]["GEOID"]) if not pgh_valid.empty else str(gdf_mapped.iloc[0]["GEOID"])
                )

            gdf_permits = load_permit_data() if selected_region == "Pittsburgh" else gpd.GeoDataFrame()

            gdf_infra = load_osm_regional(region_query)
            if gdf_infra.empty and not gdf_mapped.empty:
                active_row = gdf_mapped[gdf_mapped["GEOID"] == st.session_state.selected_geoid]
                if not active_row.empty:
                    buffered_wkt = (
                        gpd.GeoSeries([active_row.geometry.iloc[0]], crs="EPSG:4326")
                        .to_crs(epsg=3857)
                        .buffer(500)
                        .to_crs(epsg=4326)
                        .iloc[0]
                        .wkt
                    )
                    gdf_infra = load_osm_tract(buffered_wkt)
        except Exception as e:
            st.error(f"Failed to load core data: {e}")
            st.stop()

    # --- SEARCHABLE TRACT SELECTOR (SYNCED WITH selected_geoid & FLY-TO) ---
    sidebar_tract_options, sidebar_tract_labels = build_tract_lookup(gdf_mapped)
    if sidebar_tract_options:
        if str(st.session_state.selected_geoid) not in sidebar_tract_labels:
            st.session_state.selected_geoid = sidebar_tract_options[0]
        sidebar_tract_idx = sidebar_tract_options.index(str(st.session_state.selected_geoid))
        chosen_sidebar_geoid = st.sidebar.selectbox(
            "Search / Select Census Tract (GEOID or Name)",
            options=sidebar_tract_options,
            index=sidebar_tract_idx,
            format_func=lambda g: sidebar_tract_labels.get(g, g),
            help="Type a Census Tract GEOID or name to jump directly to that tract.",
            key="sidebar_tract_search",
        )
        if chosen_sidebar_geoid != str(st.session_state.selected_geoid):
            st.session_state.selected_geoid = chosen_sidebar_geoid
            fly_center, fly_zoom = resolve_tract_fly_to(gdf_mapped, chosen_sidebar_geoid, zoom=14)
            if fly_center is not None and fly_zoom is not None:
                st.session_state.map_center = fly_center
                st.session_state.map_zoom = fly_zoom
                focus_map_on(
                    key_prefix="econ_map_view",
                    lat=fly_center[0],
                    lon=fly_center[1],
                    min_zoom=float(fly_zoom),
                )
            st.rerun()

def close_http_session():
    global _HTTP_SESSION
    with _HTTP_SESSION_LOCK:
        if _HTTP_SESSION is not None:
            _HTTP_SESSION.close()
            _HTTP_SESSION = None


atexit.register(close_http_session)


def _download_to_file(url: str, dest_path: str, timeout: int = 60) -> str:
    session = get_http_session()
    with session.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
    return dest_path

# Cache TTL (24 hours) for all live dataset loaders
CACHE_TTL_SECONDS = 86400

# Fixed Input-Output (I-O) simulation model factors (disclosed in Data Sources & Assumptions)
TOD_SYNERGY_MULTIPLIER = 1.25
LOCAL_CAPTURE_SHARE = 0.40
HALO_CAPTURE_SHARE = 0.60
HALO_TAX_FACTOR = 0.35
HALO_HOUSING_FACTOR = 0.35

# Canonical anchor catalog shared by recommendations, selector, and I-O model
ANCHOR_OPTIONS: List[str] = list(IO_MATRIX.keys())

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

OSM_TAGS = {
    "amenity": ["bank", "hospital", "childcare", "university", "college", "clinic", "dentist", "pharmacy"],
    "shop": ["supermarket", "mall", "wholesale"],
    "healthcare": ["hospital", "clinic", "center"],
}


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

                    halo_radius_m = base_radius_m * multiplier
                    halo_radius_miles = round(halo_radius_m / 1609.34, 1)
                    buffer_4326 = (
                        gpd.GeoSeries([target_geom_3857], crs="EPSG:3857")
                        .buffer(halo_radius_m)
                        .to_crs(epsg=4326)
                        .iloc[0]
                    )
                    spillover_geoids = (
                        gdf_mapped[(gdf_mapped.intersects(buffer_4326)) & (gdf_mapped["GEOID"] != primary_geoid)][
                            "GEOID"
                        ]
                        .astype(str)
                        .tolist()
                    )
            except Exception:
                pass

    # --- DIAGNOSTIC EVALUATION ---
    gdf_mapped, gdf_high_opp, gdf_high_risk = score_investment_risk(gdf_mapped, gdf_qct, gdf_oz)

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


def merge_acs_home_values(gdf_mapped: gpd.GeoDataFrame, acs_result: dict, acs_year: str) -> gpd.GeoDataFrame:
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
    result["baseline_home_value"] = np.where(valid_acs_mask, result["acs_home_value"], modeled_values)
    result["home_value_is_verified"] = valid_acs_mask
    result["home_value_source"] = np.where(
        valid_acs_mask,
        f"ACS {acs_year} 5-Year (B25077_001E)",
        "Job-Based Modeled Proxy (Modeled Home Value Estimate)",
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
            if st.button("🔄 Retry Failed Sources", key="retry_external_sources_btn", width="stretch"):
                load_federal_boundaries.clear()
                load_federal_boundaries_snapshot.clear()
                load_permit_data.clear()
                load_osm_regional.clear()
                load_osm_tract.clear()
                st.rerun()
    show_oz = st.sidebar.checkbox("Opportunity Zones — Federal OZ (Indigo, solid border)", value=default_oz)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📦 Data Vintages & Freshness")
    st.sidebar.caption(f"**Snapshot UTC:** `{manifest['refreshed_at_utc']}`")
    st.sidebar.markdown(
        f"- **LODES8 Employment:** `{lodes_meta['vintage']}` ({lodes_meta['record_count']:,} tracts)\n"
        f"- **TIGER/Line Tracts:** `{tiger_meta['vintage']}` ({tiger_meta['record_count']:,} tracts)\n"
        f"- **ACS Home Value (`B25077_001E`):** `{acs_meta['vintage']}` "
        f"({acs_meta.get('valid_value_count', acs_meta['record_count']):,} valid, "
        f"{acs_meta.get('suppressed_count', 0):,} suppressed)\n"
        f"- **HUD QCT:** `{qct_meta['vintage']}` ({qct_meta['record_count']:,} tracts)\n"
        f"- **Opportunity Zones:** `{oz_meta['vintage']}` ({oz_meta['record_count']:,} tracts)"
    )
    st.sidebar.caption("Live OSM & WPRDC permit overlays are cached with a 24-hour TTL (`ttl=86400`).")
    result["home_value_display"] = [
        f"${int(round(val)):,} (ACS {acs_year} B25077_001E)"
        if verified
        else f"${int(round(val)):,} (Job-Based Proxy — Modeled Home Value Estimate)"
        for val, verified in zip(result["baseline_home_value"], result["home_value_is_verified"])
    ]
    return result


    highlighted_halos = set(all_spillover_geoids) if is_counterfactual_mode else set(spillover_geoids)

    try:
        active_map_center = (
            st.session_state.map_center if st.session_state.map_center is not None else [map_lat, map_lon]
        )
        active_map_zoom = (
            int(round(st.session_state.map_zoom))
            if st.session_state.map_zoom is not None
            else int(round(map_zoom))
        )
        m = folium.Map(location=active_map_center, zoom_start=active_map_zoom, tiles="OpenStreetMap")
        colormap = None

        if not filtered_tracts.empty:
            plotted_tracts = add_formatted_tooltip_columns(filtered_tracts)
            vmin, vmax = compute_percentile_bounds(gdf_mapped[metric_col])
            # Colorblind-safe diverging Red-White-Blue palette (ColorBrewer RdBu)
            colormap = cm.LinearColormap(colors=["#B2182B", "#F7F7F7", "#2166AC"], vmin=vmin, vmax=vmax)
            short_metric = "Total Job Growth" if "Total" in base_metric else "High-Wage Job Growth"
            colormap.caption = f"{short_metric} (Clipped 5th–95th Percentile)"
            global_p5, global_p95 = np.percentile(gdf_mapped[metric_col].dropna(), [5, 95])
            vmin, vmax = min(global_p5, gdf_mapped[metric_col].min()), max(global_p95, gdf_mapped[metric_col].max())
            if vmin == vmax:
                vmax += 1
            colormap = cm.LinearColormap(colors=["#B2182B", "#F7F7F7", "#2166AC"], vmin=vmin, vmax=vmax)
            colormap.caption = f"Net Growth: {base_metric}"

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
                        "fillColor": colormap(feature["properties"][metric_col])
                        if feature["properties"][metric_col] is not None
                        else "transparent",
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
            # User-Friendly Layer Name 1
            folium.GeoJson(
                filtered_tracts,
                name="Job Growth Heatmap",
                style_function=style_job_base,
                tooltip=folium.features.GeoJsonTooltip(
                    fields=["GEOID", "job_growth", "high_wage_growth", "home_value_display", "Investment_Rating"],
                    aliases=[
                        "Tract:",
                        f"Total Growth ({lodes_vintage}):",
                        f"High-Wage Growth ({lodes_vintage}):",
                        "Median Home Value (ACS B25077):",
                        "Rating:",
                    ],
                    style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
                ),
            ).add_to(m)

        # User-Friendly Layer Name 2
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
                [[row.geometry.y, row.geometry.x, row["cost"]] for idx, row in gdf_permits.iterrows()],
                name="Capital Investment Permits",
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
                name="Distressed Areas (QCT)",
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
                    "color": "#3D2C8D",
                    "weight": 3.5,
                    "fillColor": "#3D2C8D",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Keep layer control collapsed by default so it does not obscure the map at narrow widths
        folium.LayerControl(collapsed=True).add_to(m)

        map_output = st_folium(
            m,
            width=None,
            center=(map_lat, map_lon),
            zoom=int(round(map_zoom)),
            returned_objects=["last_clicked", "center", "zoom"],
            height=500,
        )
        # Keep layer control collapsed by default so it does not obscure the map at 320px width
        folium.LayerControl(collapsed=True).add_to(m)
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
def recommend_anchors(base_j: float, detected_features: List[str]) -> Tuple[str, str]:
    """Return canonical (likely_anchor, dream_anchor) labels from IO_MATRIX based on tract jobs & OSM gaps."""
    has_med = any(x in detected_features for x in ["Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"])
    has_food = any(x in detected_features for x in ["Supermarket", "Convenience", "Mall"])
    has_edu = any(x in detected_features for x in ["University", "College"])
    has_fin = any(x in detected_features for x in ["Bank"])
# 1. Federal Data (Pre-indexed Crosswalk & Chunked Aggregation)
@st.cache_data(ttl=86400)
def load_census_data(xwalk_url: str, start_wac_url: str, end_wac_url: str, tiger_tract_url: str):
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
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            return gdf

        with ThreadPoolExecutor(max_workers=CENSUS_MAX_WORKERS) as executor:
            fut_xwalk = executor.submit(_fetch_xwalk)
            fut_end_wac = executor.submit(_download_to_file, end_wac_url, end_wac_path)
            fut_start_wac = executor.submit(_download_to_file, start_wac_url, start_wac_path)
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

    df_jobs = pd.merge(tract_end, tract_start, on="trct", suffixes=("_end", "_start"), how="outer").fillna(0)
    df_jobs["baseline_jobs"] = df_jobs["C000_end"]
    df_jobs["C000_21"] = df_jobs["C000_end"]
    df_jobs["job_growth"] = df_jobs["C000_end"] - df_jobs["C000_start"]
    df_jobs["high_wage_growth"] = df_jobs["CE03_end"] - df_jobs["CE03_start"]

    gdf_mapped = gdf_tracts.merge(df_jobs, left_on="GEOID", right_on="trct", how="left")
    for col in ["job_growth", "high_wage_growth", "baseline_jobs", "C000_21"]:
        gdf_mapped[col] = gdf_mapped[col].fillna(0)

    gdf_mapped = add_tract_display_columns(gdf_mapped)
    return gdf_mapped, _utc_now_str()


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
    empty_df = pd.DataFrame(columns=["GEOID", "acs_home_value"])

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
            f"Average net job growth ({lodes_vintage}): {avg_job_growth:+.1f}; "
            f"average high-wage growth: {avg_hw_growth:+.1f}; "
            f"average ACS B25077 median home value (non-suppressed tracts): {avg_home_str}."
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

    render_accessible_table(
        table_tracts,
        caption="Filtered Pennsylvania Census Tracts (Economic & Infrastructure Metrics)",
        columns=["GEOID", "baseline_jobs", "job_growth", "high_wage_growth", "median_home_value", "Investment_Rating"],
        column_labels={
            "GEOID": "Tract GEOID",
            "baseline_jobs": f"Baseline Jobs ({lodes_end_year})",
            "job_growth": f"Total Job Growth ({lodes_vintage})",
            "high_wage_growth": f"High-Wage Growth ({lodes_vintage})",
            "median_home_value": "Median Home Value (ACS B25077)",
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
            tract_options.append(geoid_str)
            tract_labels[geoid_str] = f"Tract {geoid_str} — {t_row.get('Investment_Rating', '')}"
            centroid_pt = t_row.geometry.centroid
            filtered_tract_centers[geoid_str] = (float(centroid_pt.y), float(centroid_pt.x))

    if filtered_tract_options:
        render_synced_selectbox(
            label="⌨️ Census Tract Selector (Search Filtered Tracts)",
            options=filtered_tract_options,
            format_func=lambda g: filtered_tract_labels.get(g, f"Tract {g}"),
    if tract_options:
        render_synced_selectbox(
            label="⌨️ Census Tract Selector (Search Filtered Tracts)",
            options=tract_options,
            format_func=lambda g: tract_labels.get(g, f"Tract {g}"),
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            placeholder=f"Current: {st.session_state.selected_geoid} — Type a GEOID or rating to switch tracts...",
            help_text="Keyboard-accessible alternative to clicking census tracts on the map. Selecting a tract highlights and centers it on the map.",
            center_lookup=filtered_tract_centers,
            center_lookup=tract_centers,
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
        if not table_tracts.empty:
            table_geoids = table_tracts["GEOID"].astype(str).tolist()
            if str(st.session_state.selected_geoid) not in table_geoids:
                table_geoids.insert(0, str(st.session_state.selected_geoid))
            chosen_table_geoid = st.selectbox(
                "Select Census Tract from Filtered Companion Table (Keyboard & Screen Reader Selector)",
                options=table_geoids,
                index=table_geoids.index(str(st.session_state.selected_geoid)),
                format_func=lambda g: tract_labels.get(g, f"Tract {g}"),
                key="econ_keyboard_tract_selector",
                help="Use keyboard arrows and Enter to jump to any tract shown in the companion table.",
            )
            if chosen_table_geoid != st.session_state.selected_geoid:
                st.session_state.selected_geoid = chosen_table_geoid
                st.rerun()
    else:
        st.info("No census tracts match the current filter. Adjust sidebar filters to populate the keyboard tract selector.")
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


# 2. Commercial Permit Data (Pittsburgh / Allegheny County)
@st.cache_data(ttl=86400, show_spinner=False)
def load_permit_data(wprdc_url: str, resource_id: str):
    loaded_at = _utc_now_str()
    params = {"resource_id": resource_id, "q": "COMMERCIAL", "limit": 1000}
    try:
        session = get_http_session()
        with session.get(wprdc_url, params=params, timeout=10) as response:
            response.raise_for_status()
            df_permits = pd.DataFrame(response.json()["result"]["records"])
        if df_permits.empty:
            return gpd.GeoDataFrame(), loaded_at
        df_permits["cost"] = pd.to_numeric(df_permits.get("estimated_cost", 0), errors="coerce").fillna(0)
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
    except Exception:
        return gpd.GeoDataFrame(), loaded_at

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j, base_val = row_data["baseline_jobs"], row_data["median_home_value"]
        base_val_display = format_home_value(base_val)

# 3. True Polygon OSM Loaders
@st.cache_data(ttl=86400, show_spinner=False)
def load_osm_regional(query_str: Optional[str]):
    if not query_str:
        return gpd.GeoDataFrame()
    try:
        gdf = ox.features_from_place(query_str, tags=OSM_TAGS)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except Exception:
        pass
    return gpd.GeoDataFrame()


@st.cache_data(ttl=86400, show_spinner=False)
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
@st.cache_data(ttl=86400, show_spinner=False)
def load_federal_boundaries(layer_type: str, service_url: str):
    loaded_at = _utc_now_str()
    out_fields = "GEOID,TRACT,NAME" if layer_type == "QCT" else "TRACT,STATE_NAME"
    where_clause = "GEOID LIKE '42%'" if layer_type == "QCT" else "TRACT LIKE '42%'"
    all_features = []
    offset = 0
    session = get_http_session()
    while offset < 4000:
        params = {
            "where": where_clause,
            "outFields": out_fields,
            "resultRecordCount": 1000,
            "resultOffset": offset,
            "f": "geojson",
        }
        try:
            with session.get(service_url, params=params, timeout=15) as response:
                if response.ok:
                    payload = response.json()
                    if isinstance(payload, dict) and "error" in payload:
                        break
                    features = payload.get("features", [])
                    if not features:
                        break
                    all_features.extend(features)
                    if len(features) < 1000:
                        break
                    offset += 1000
                else:
                    break
            response = requests.get(service_url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15)
            if response.ok:
                features = response.json().get("features", [])
                payload = response.json()
                if isinstance(payload, dict) and "error" in payload:
                    break
                features = payload.get("features", [])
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
            gdf["Designation"] = (
                "Low-Income Qualified Census Tract (HUD)" if layer_type == "QCT" else "Federal Opportunity Zone"
            )
            return gdf, loaded_at
    return gpd.GeoDataFrame(), loaded_at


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
        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({lodes_end_year}):** `{int(base_j):,}`\n"
                f"- **Job Growth ({lodes_vintage}):** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"- **Median Home Value (ACS `B25077_001E`):** `{base_val_display}`"
            )
            st.markdown("**🔍 Existing Infrastructure Context (OSM):**")
            if detected_features:
                for feat in detected_features:
                    st.markdown(f"- ✅ Detected: `{feat}`")
            else:
                st.markdown("- *No major commercial anchors detected via OpenStreetMap in this specific block.*")
            st.success(f"**Highly Probable Fit (Based on OSM gaps):** {likely_anchor}")
            st.info(f"**Dream Catalyst Scenario:** {dream_anchor}")

        with col_controls:
            active_geoid_str = str(st.session_state.selected_geoid)
            current_mods = st.session_state.tract_modifications.get(active_geoid_str, [])
            if not current_mods:
                reset_tract_overrides(st.session_state.tract_input_overrides, active_geoid_str)
            feature_options = list(IO_MATRIX.keys())

            with st.form(key=f"sim_form_{active_geoid_str}"):
                selected_adds = st.multiselect("Select Anchors to Deploy:", options=feature_options, default=current_mods)
                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("🚀 Load Simulation")
                clear_sim = c2.form_submit_button("🗑️ Clear Tract")

            if run_sim:
                if selected_adds != current_mods:
                    reset_tract_overrides(st.session_state.tract_input_overrides, active_geoid_str)
                    for wk in (
                        f"override_capex_{active_geoid_str}",
                        f"override_direct_{active_geoid_str}",
                        f"override_mult_{active_geoid_str}",
                    ):
                        st.session_state.pop(wk, None)
                st.session_state.tract_modifications[active_geoid_str] = selected_adds
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications[active_geoid_str] = []
                reset_tract_overrides(st.session_state.tract_input_overrides, active_geoid_str)
                for wk in (
                    f"override_capex_{active_geoid_str}",
                    f"override_direct_{active_geoid_str}",
                    f"override_mult_{active_geoid_str}",
                ):
                    st.session_state.pop(wk, None)
                st.rerun()

            baseline_totals = compute_baseline_io_totals(current_mods, IO_MATRIX)
            saved_override = st.session_state.tract_input_overrides.get(active_geoid_str, {})
            if current_mods:
                with st.expander(
                    "⚙️ Custom I-O Input Overrides (CapEx, Direct Jobs & Multipliers)",
                    expanded=bool(saved_override),
                ):
                    ov_c1, ov_c2, ov_c3 = st.columns(3)
                    custom_capex = ov_c1.number_input(
                        "CapEx ($M)",
                        min_value=0.0,
                        value=float(saved_override.get("capex", baseline_totals["capex"])),
                        step=1.0,
                        key=f"override_capex_{active_geoid_str}",
                    )
                    custom_direct = ov_c2.number_input(
                        "Direct Jobs",
                        min_value=0,
                        value=int(saved_override.get("direct", baseline_totals["direct"])),
                        step=10,
                        key=f"override_direct_{active_geoid_str}",
                    )
                    custom_mult = ov_c3.number_input(
                        "Multiplier Scale",
                        min_value=0.25,
                        max_value=3.0,
                        value=float(saved_override.get("multiplier_scale", 1.0)),
                        step=0.05,
                        key=f"override_mult_{active_geoid_str}",
                    )
                    if (
                        abs(custom_capex - baseline_totals["capex"]) > 1e-6
                        or int(custom_direct) != baseline_totals["direct"]
                        or abs(custom_mult - 1.0) > 1e-6
                    ):
                        st.session_state.tract_input_overrides[active_geoid_str] = {
                            "capex": float(custom_capex),
                            "direct": int(custom_direct),
                            "multiplier_scale": float(custom_mult),
                        }
                    else:
                        reset_tract_overrides(st.session_state.tract_input_overrides, active_geoid_str)

                    if st.button("↩️ Reset to Defaults", key=f"reset_overrides_{active_geoid_str}"):
                        reset_tract_overrides(st.session_state.tract_input_overrides, active_geoid_str)
                        for wk in (
                            f"override_capex_{active_geoid_str}",
                            f"override_direct_{active_geoid_str}",
                            f"override_mult_{active_geoid_str}",
                        ):
                            st.session_state.pop(wk, None)
                        st.rerun()

        # --- I-O MATH ---
        st.markdown("---")
        render_heading("Projected Input-Output (I-O) Impact", level=2, emoji="📊")

        io_matrix = IO_MATRIX
        active_overrides = st.session_state.tract_input_overrides.get(active_geoid_str) if current_mods else None
        impact = compute_io_impact(
            current_mods,
            io_matrix,
            overrides=active_overrides,
            base_jobs=base_j,
            base_home_value=base_val,
        )

        if current_mods:
            render_heading("Deployment Feasibility Analysis", level=3, emoji="🎯")
            if impact["plausible_flags"]:
                st.success(f"**🟢 Plausible Fit:** {', '.join(impact['plausible_flags'])}")
            if impact["stretch_flags"]:
                st.warning(f"**🟡 Stretch Goal:** {', '.join(impact['stretch_flags'])}")
            if impact["dream_flags"]:
                st.error(f"**🟣 Dream Scenario:** {', '.join(impact['dream_flags'])}")

        if impact["synergy_active"]:
            st.success("🚆 **Transit-Oriented Development (TOD) Synergy Activated!** Labor pool expands by 25%.")

        tot_capex = impact["tot_capex"]
        tot_const = impact["tot_const"]
        tot_direct = impact["tot_direct"]
        tot_tax = impact["tot_tax"]
        tot_housing_pct = impact["tot_housing_pct"]
        primary_jobs_created = impact["primary_jobs_created"]
        primary_proj_jobs = impact["primary_proj_jobs"]
        has_acs_home_val = pd.notna(base_val) and base_val > 0
        primary_proj_val = impact["primary_proj_val"] if has_acs_home_val else np.nan
        halo_retail = impact["halo_retail"]
        halo_total_jobs = impact["halo_total_jobs"]
        halo_tax = impact["halo_tax"]
        max_build_years = impact["max_build_years"]
        job_categories = impact["job_categories"]
def load_startup_data(
    selected_region: str,
    region_query: str | None,
    data_config: dict,
    max_workers: int = STARTUP_MAX_WORKERS,
):
    worker_count = max(1, min(max_workers, STARTUP_MAX_WORKERS))
    load_timestamps = {}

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
        except Exception as exc:
            acs_result = {
                "data": pd.DataFrame(columns=["GEOID", "acs_home_value"]),
                "status": "fallback",
                "error": f"Failed to load Census ACS API ({exc.__class__.__name__}).",
                "loaded_at": _utc_now_str(),
                "acs_year": data_config["acs_year"],
                "source_url": data_config["acs_api_url"],
            }

        def _safe_gdf_with_timestamp(key: str):
            if key not in futures:
                return gpd.GeoDataFrame(), None
            try:
                result = futures[key].result()
                if isinstance(result, tuple) and len(result) == 2:
                    gdf, ts = result
                    return (gdf if isinstance(gdf, gpd.GeoDataFrame) else gpd.GeoDataFrame()), ts
                if isinstance(result, gpd.GeoDataFrame):
                    return result, _utc_now_str()
            except Exception:
                pass
            return gpd.GeoDataFrame(), _utc_now_str()

        gdf_qct, load_timestamps["qct"] = _safe_gdf_with_timestamp("qct")
        gdf_oz, load_timestamps["oz"] = _safe_gdf_with_timestamp("oz")
        gdf_permits, permits_ts = _safe_gdf_with_timestamp("permits")
        if permits_ts is not None:
            load_timestamps["permits"] = permits_ts

        try:
            infra_res = futures["infra"].result()
            gdf_infra = infra_res if isinstance(infra_res, gpd.GeoDataFrame) else gpd.GeoDataFrame()
        except Exception:
            gdf_infra = gpd.GeoDataFrame()

    return gdf_base, acs_result, gdf_qct, gdf_oz, gdf_permits, gdf_infra, load_timestamps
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


def render_methodology_expander(
    config: dict,
    load_timestamps: dict,
    acs_result: dict,
    verified_tracts_count: int,
    total_tracts_count: int,
) -> None:
    """Render the collapsible Data Sources and Assumptions expander with proxy and I-O disclosures."""
    with st.expander("📚 Data Sources and Assumptions (Methodology)", expanded=False):
        st.markdown("#### 1. Active Dataset Vintages, Endpoints & Cache Freshness")
        st.markdown(
            f"All remote data loaders use `@st.cache_data(ttl={config['cache_ttl_seconds']})` "
            "(24-hour automatic refresh) so switching cities never re-downloads Census job or tract files. "
            "Endpoints can be overridden via environment variables or Streamlit secrets."
        )

        sources_df = pd.DataFrame(
            [
                {
                    "Dataset": "U.S. Census LODES8 Workplace Area Characteristics (Jobs & High-Wage)",
                    "Active Vintage": f"{config['lodes_start_year']}–{config['lodes_end_year']}",
                    "Endpoint / Source": config["lodes_end_wac_url"],
                    "Loaded At": load_timestamps.get("census", "Not loaded"),
                },
                {
                    "Dataset": "U.S. Census TIGER/Line Census Tracts (Pennsylvania)",
                    "Active Vintage": config["tiger_year"],
                    "Endpoint / Source": config["tiger_tract_url"],
                    "Loaded At": load_timestamps.get("census", "Not loaded"),
                },
                {
                    "Dataset": "U.S. Census ACS 5-Year (B25077_001E Median Home Value)",
                    "Active Vintage": config["acs_year"],
                    "Endpoint / Source": config["acs_api_url"],
                    "Loaded At": acs_result.get("loaded_at", "Not loaded"),
                },
                {
                    "Dataset": "HUD Low-Income Qualified Census Tracts",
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
                    "Dataset": "Western PA Regional Data Center Commercial Building Permits (Pittsburgh)",
                    "Active Vintage": f"Resource {config['wprdc_resource_id']}",
                    "Endpoint / Source": config["wprdc_url"],
                    "Loaded At": load_timestamps.get("permits", "Pittsburgh (Allegheny County) only"),
                },
            ]
        )
        st.dataframe(sources_df, width="stretch", hide_index=True)

        st.markdown("#### 2. Home Value Proxy Formula & Provenance Disclosure")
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
            "  `baseline_home_value = clip(180,000 + 1,200 × high_wage_growth + 45 × baseline_jobs, 95,000, 650,000)`.\n"
            "  All modeled values are explicitly labeled as job-based modeled proxies across map tooltips, the Tract Inspector, "
            "and the Local Host Impact tab."
        )

        st.markdown("#### 3. Stylized Input-Output (I-O) Simulation Multipliers & Assumptions")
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
        st.markdown("**Active Stylized Anchor Profiles (29 profiles):**")
        st.dataframe(pd.DataFrame(io_rows), use_container_width=True, hide_index=True)
        st.markdown("**Active `io_matrix` Anchor Profiles (29 profiles):**")
        st.dataframe(pd.DataFrame(io_rows), width="stretch", hide_index=True)


        with t1:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
            d2.metric("Total Local Jobs", f"{int(primary_proj_jobs):,}", delta=f"+{int(primary_jobs_created)} net local lift")
            d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
            if is_verified_home_val:
                d4.metric(
                    get_tab1_home_value_label(is_verified_home_val, acs_year_display),
            if has_acs_home_val:
                d4.metric(
                    "Projected Host Median Home Value (ACS)",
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
                    "Projected Host Median Home Value (ACS)",
                    ACS_UNAVAILABLE_LABEL,
                    delta=f"{tot_housing_pct * 100:+.1f}% modeled lift (no ACS baseline)",
                )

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
            h4.metric("Secondary Housing Bump", f"+{tot_housing_pct * 100 * 0.35:.1f}% avg lift")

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
                width="stretch",
            )
        with exp_col2:
            st.download_button(
                label="📥 Download Scenario JSON",
                data=json_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.json",
                mime="application/json",
                width="stretch",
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
                    st.markdown(
                        "- **Primary Workforce:** Heavy Civil construction, Trades (Steel, Electrical, Carpentry), Architecture & Engineering."
                    )
                    st.markdown(f"- **Construction Jobs:** {tot_const:,} (Temporary Peak)")
                    st.markdown(f"- **CapEx Deployed:** ${tot_capex}M")
                with c2:
                    render_heading(f"Phase 2: Years {max_build_years + 1} - {max_build_years + 3} (Ramp-Up)", level=3)
                    st.markdown(f"- **Emerging Sectors:** Initial facility hiring focusing on **{core_sectors}**.")
                    st.markdown(f"- **Direct Hiring:** {tot_direct:,} jobs")
                    st.markdown(f"- **Tax Base:** 50% realization (${tot_tax * 0.5:,.0f})")
                with c3:
                    render_heading(f"Phase 3: Years {max_build_years + 4}+ (Maturation)", level=3)
                    st.markdown(f"- **Dominant Sectors:** Stabilized **{core_sectors}**, supplemented by local services.")
                    st.markdown(f"- **Full Stabilization:** {int(primary_jobs_created + halo_total_jobs):,} total jobs.")
                    st.markdown(f"- **Full Tax Yield:** ${tot_tax + halo_tax:,.0f} annually.")

        with st.expander("📚 Data Sources & I-O Methodology Disclosures", expanded=False):
            st.markdown(
                "#### Illustrative Input-Output (I-O) Simulation Assumptions\n"
                "The counterfactual anchor simulator uses **illustrative modeled assumptions** rather than "
                "proprietary commercial Input-Output tables (such as BEA RIMS II or IMPLAN). Outputs are "
                "intended for scenario exploration and relative comparison across anchor scales—not formal "
                "fiscal underwriting or econometric forecasts.\n\n"
                "- **29 Anchor Profiles (`io_matrix`):** Each Small / Medium / Large profile specifies fixed "
                "illustrative parameters for capital expenditure (`capex`, $M), temporary peak construction jobs "
                "(`const`), permanent direct (`direct`), indirect supply-chain (`indirect`), induced household "
                "(`induced`), and retail/service (`retail`) jobs, annual host municipal tax lift (`tax`, $), "
                "and modeled housing appreciation (`housing`, %).\n"
                "- **TOD Synergy Multiplier (`1.25x`):** Combining a qualifying commercial anchor (`Campus`, "
                "`Hospital`, or `Hub`) with a transit/corridor anchor (`Transit`, `BRT`, `Complete Streets`, "
                "or `Freight`) applies a fixed **1.25x (+25%)** expansion to direct, indirect, induced, retail, "
                "tax, and housing impacts to illustrate Transit-Oriented Development agglomeration effects.\n"
                "- **Local vs. Regional Halo Capture Split (`40% / 60%`):** Indirect, induced, and retail "
                "spillover jobs are split **40% (`0.40`)** to the host census tract and **60% (`0.60`)** to "
                "the surrounding regional halo trade area (whose radius scales dynamically by tract density).\n"
                "- **Regional Halo Tax & Housing Factor (`0.35`):** Surrounding halo tracts are modeled to "
                "capture **35% (`0.35`)** of the host municipal tax lift and **35% (`0.35`)** of the modeled "
                "housing value appreciation percentage.\n"
                "- **Baseline Home Value Provenance:** Tract home values are sourced directly from the "
                f"U.S. Census Bureau ACS 5-Year table `B25077_001E` (`{acs_meta['vintage']}`). Tracts "
                "suppressed by the Census Bureau display `Unavailable (ACS Suppressed)` rather than synthetic estimates."
            )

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
            st.dataframe(pd.DataFrame(provenance_rows), width="stretch", hide_index=True)

            st.markdown("#### Illustrative Anchor Profile Matrix (`io_matrix` — 29 Profiles)")
            io_df = pd.DataFrame.from_dict(io_matrix, orient="index").reset_index()
            io_df = io_df.rename(
                columns={
                    "index": "Anchor Profile",
                    "capex": "CapEx ($M)",
                    "const": "Construction Jobs",
                    "direct": "Direct Jobs",
                    "indirect": "Indirect Jobs",
                    "induced": "Induced Jobs",
                    "tax": "Annual Tax Lift ($)",
                    "retail": "Retail Jobs",
                    "housing": "Housing Lift (%)",
                }
            )
            io_df["Housing Lift (%)"] = (io_df["Housing Lift (%)"] * 100).round(1)
            st.dataframe(io_df, width="stretch", hide_index=True)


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


if __name__ == "__main__":
    _render_app()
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

    # --- SESSION STATE INITIALIZATION ---
    if "selected_geoid" not in st.session_state:
        st.session_state.selected_geoid = "42003010301"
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
    with st.spinner(f"Loading {selected_region} Data & Compiling Spatial Matrices..."):
    loader_statuses = []
    osm_context_ok = True
    osm_context_error = None
    with st.spinner(
        f"Loading Pennsylvania job counts, tract boundaries, and local amenities for {selected_region}..."
    ):
        try:
            (
                gdf_base,
                acs_result,
                gdf_qct,
                gdf_oz,
                gdf_permits,
                gdf_infra,
                load_timestamps,
            ) = load_startup_data(
                selected_region,
                region_query,
                data_config,
            )
            gdf_merged = merge_acs_home_values(gdf_base, acs_result, data_config["acs_year"])
            gdf_mapped, gdf_high_opp, gdf_high_risk = score_investment_risk(gdf_merged, gdf_qct, gdf_oz)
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

            if selected_region != st.session_state.last_region:
                resolved_geoid = resolve_region_geoid(gdf_mapped, region_coords)
                if resolved_geoid:
                    st.session_state.selected_geoid = resolved_geoid
                st.session_state.last_region = selected_region

            if not gdf_mapped.empty and str(st.session_state.selected_geoid) not in set(gdf_mapped["GEOID"].astype(str)):
                st.session_state.selected_geoid = str(gdf_mapped["GEOID"].iloc[0])
            # Synchronize selected_geoid when region changes BEFORE running spatial intersections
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
            if gdf_infra.empty and not gdf_mapped.empty:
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
            f"**Live Census ACS {data_config['acs_year']} (`B25077_001E`) home value data could not be reached** "
            f"({err_detail}). Displaying the **Job-Based Modeled Home Value Proxy** across map tooltips, "
            "the Tract Inspector, and the Local Host Impact tab. "
            "See **Data Sources and Assumptions** below for the proxy formula."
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
    # --- SEARCHABLE SIDEBAR TRACT SELECTOR (SYNCED WITH selected_geoid) ---
    sidebar_tract_options = sorted(gdf_mapped["GEOID"].astype(str).tolist()) if not gdf_mapped.empty else []
    sidebar_tract_labels = (
        dict(zip(gdf_mapped["GEOID"].astype(str), gdf_mapped["tract_tooltip_label"].astype(str)))
        if not gdf_mapped.empty
        else {}
    )
    if sidebar_tract_options:
        if str(st.session_state.selected_geoid) not in sidebar_tract_labels:
            st.session_state.selected_geoid = sidebar_tract_options[0]
        if str(st.session_state.selected_geoid) != st.session_state.get("econ_sidebar_tract_synced_geoid"):
            st.session_state["econ_keyboard_tract_selector"] = str(st.session_state.selected_geoid)
            st.session_state["econ_sidebar_tract_synced_geoid"] = str(st.session_state.selected_geoid)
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
    # --- DIAGNOSTIC EVALUATION ---
    qct_ids = set(gdf_qct["GEOID"].astype(str)) if not gdf_qct.empty and "GEOID" in gdf_qct.columns else set()
    oz_ids = set(gdf_oz["TRACT"].astype(str)) if not gdf_oz.empty and "TRACT" in gdf_oz.columns else set()
    high_wage_threshold = np.percentile(gdf_mapped["high_wage_growth"].dropna(), 75)

    def evaluate_investment_risk(row):
        geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
        is_distressed = (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
        job_str, hw_str = f"Net job change: {int(growth):+d}", f"High-Wage change: {int(high_wage):+d}"
        if growth <= -30:
            return f"⚠️ Severely Disadvantaged | {job_str} | {hw_str}."
        elif is_distressed:
            return (
                f"🔴 High-Risk / Caution | {job_str} | {hw_str}."
                if growth < -10
                else f"🟡 Distressed / Stagnant | {job_str} | {hw_str}."
                if growth < 20
                else f"🟢 Distressed / High-Growth | {job_str} | {hw_str}."
            )
        else:
            return (
                f"🌟 High Opportunity Hub | {job_str} | {hw_str}."
                if (high_wage >= high_wage_threshold and growth > 10)
                else f"⚠️ Declining Standard Tract | {job_str} | {hw_str}."
                if growth < -10
                else f"⚪ Stable | {job_str} | {hw_str}."
            )

    gdf_mapped["Investment_Rating"] = gdf_mapped.apply(evaluate_investment_risk, axis=1)

    gdf_high_opp = gdf_mapped[gdf_mapped["Investment_Rating"].str.contains("High Opportunity", na=False)].copy()
    gdf_high_risk = gdf_mapped[gdf_mapped["Investment_Rating"].str.contains("High-Risk", na=False)].copy()

    # --- SIDEBAR ---
    st.sidebar.markdown("---")
    analysis_mode = st.sidebar.radio(
        "Select Map Objective",
        [
            "Full Spectrum View (All Tracts)",
            "Severely Disadvantaged Focus",
            "Turnaround Target Focus",
            "High-Growth Scaling Focus",
            "Counterfactual Simulation",
        ],
    )

    base_metric = st.sidebar.radio(
        "Base Heatmap Metric",
        ["Total Job Growth (All Wages)", "High-Wage Job Growth (Exceeding $40k/yr)"],
    )
    metric_col = "job_growth" if "Total" in base_metric else "high_wage_growth"
    is_counterfactual_mode = "Counterfactual Simulation" in analysis_mode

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

        st.sidebar.markdown("#### Active Simulation Summary")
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

    show_permits = (
        st.sidebar.checkbox(
            "Overlay Capital Investment Heatmap (WPRDC)",
            value=not is_counterfactual_mode,
            key=f"show_permits_{analysis_mode}",
        )
        if selected_region == "Pittsburgh"
        else False
    )
    show_high_opp = st.sidebar.checkbox(
        "High Opportunity Hubs (Amber, short-dash border)",
        value=default_high_opp,
        key=f"show_high_opp_{analysis_mode}",
    )
    show_high_risk = st.sidebar.checkbox(
        "High-Risk / Caution Zones (Crimson, long-dash border)",
        value=default_high_risk,
        key=f"show_high_risk_{analysis_mode}",
    )
    show_qct = st.sidebar.checkbox(
        "Distressed Areas — HUD QCT (Teal, dot-dash border)",
        value=default_qct,
        key=f"show_qct_{analysis_mode}",
    )
    show_oz = st.sidebar.checkbox(
        "Opportunity Zones — Federal OZ (Indigo, solid border)",
        value=default_oz,
        key=f"show_oz_{analysis_mode}",
    )

    if is_counterfactual_mode and needs_sim_prompt:
        st.info(
            "**Counterfactual Simulation Ready:** Click any tract on the map below (or use the Tract Selector) "
            "and click **Apply Probable Fit**, **Apply Dream Catalyst**, or **🚀 Load Simulation** in the "
            "Tract Inspector to focus the map on simulated tracts and spillover halos."
        )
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
            global_p5, global_p95 = np.percentile(gdf_mapped[metric_col].dropna(), [5, 95])
            vmin, vmax = min(global_p5, gdf_mapped[metric_col].min()), max(global_p95, gdf_mapped[metric_col].max())
            if vmin == vmax:
                vmax += 1
            colormap = cm.LinearColormap(colors=["#d73027", "#fee08b", "#1a9850"], vmin=vmin, vmax=vmax)
            colormap.caption = f"Net Growth: {base_metric} (Absolute Statewide Scale)"
            vmin, vmax = float(global_p5), float(global_p95)
            if vmin == vmax:
                vmax += 1
            colormap = cm.LinearColormap(colors=["#d73027", "#fee08b", "#1a9850"], vmin=vmin, vmax=vmax)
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
                tooltip=folium.features.GeoJsonTooltip(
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
                    style="background-color: white; color: #333333; font-family: arial; font-size: 12px; padding: 10px;",
                ),
            ).add_to(m)

        # User-Friendly Layer Name 2
        sim_group = folium.FeatureGroup(name="Simulated Interventions")
        for geoid, mods in st.session_state.tract_modifications.items():
            if mods:
                tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(geoid)]
                if not tract_geom.empty:
                    centroid = tract_geom.geometry.centroid.iloc[0]
                    t_label = str(tract_geom.iloc[0].get("tract_tooltip_label", f"Tract {geoid}"))
                    marker_desc = f"Simulated intervention marker for {t_label}: {', '.join(mods)}"
                    folium.Marker(
                        location=[centroid.y, centroid.x],
                        popup=f"{t_label}: {', '.join(mods)}",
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

        risk_overlay_ts = (
            f"{load_timestamps.get('census')}|{load_timestamps.get('qct')}|{load_timestamps.get('oz')}"
        )
        if show_high_opp and not gdf_high_opp.empty:
            folium.GeoJson(
                serialize_overlay_geojson(
                    gdf_high_opp,
                    "High-Opportunity Job Hubs",
                    len(gdf_high_opp),
                    risk_overlay_ts,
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
                    risk_overlay_ts,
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
                    "color": "#3D2C8D",
                    "weight": 3.5,
                    "fillColor": "#3D2C8D",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Keep layer control collapsed by default so it does not obscure the map at narrow widths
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
    table_tracts = (
        filtered_tracts[
            ["GEOID", "baseline_jobs", "job_growth", "high_wage_growth", "baseline_home_value", "Investment_Rating"]
        ].sort_values(by=metric_col, ascending=False)
        if not filtered_tracts.empty
        else pd.DataFrame()
    )
    render_accessible_table(
        table_tracts,
        caption="Filtered Pennsylvania Census Tracts (Economic & Infrastructure Metrics)",
        columns=["GEOID", "baseline_jobs", "job_growth", "high_wage_growth", "baseline_home_value", "Investment_Rating"],
        column_labels={
            "GEOID": "Tract GEOID",
            "baseline_jobs": f"Baseline Jobs ({data_config['lodes_end_year']})",
            "job_growth": get_job_growth_label(data_config["lodes_start_year"], data_config["lodes_end_year"]),
            "high_wage_growth": "High-Wage Growth",
            "baseline_home_value": "Est. Home Value",
            "Investment_Rating": "Investment Rating",
        },
        formatters={
            "baseline_jobs": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
            "job_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
            "high_wage_growth": lambda v: f"{int(v):+d}" if pd.notna(v) else "0",
            "baseline_home_value": lambda v: f"${int(round(v)):,}" if pd.notna(v) else "N/A",
        },
        page_size=15,
        key_prefix="econ_tracts_table",
        empty_message="No census tracts match the current filters.",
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
        str(selected_row.iloc[0]["tract_display_name"]) if not selected_row.empty else f"Census Tract {primary_geoid}"
    )

    deployed_tract_count = sum(1 for mods in st.session_state.tract_modifications.values() if mods)
    if not filtered_tracts.empty:
        avg_job_growth = filtered_tracts["job_growth"].mean()
        avg_hw_growth = filtered_tracts["high_wage_growth"].mean()
        avg_home_val = filtered_tracts["baseline_home_value"].mean()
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
        table_tracts = filtered_tracts[table_cols].copy() if not filtered_tracts.empty else pd.DataFrame()
        if not table_tracts.empty and tract_search.strip():
            q = tract_search.strip().lower()
            table_tracts = table_tracts[
                table_tracts["tract_display_name"].astype(str).str.lower().str.contains(q, na=False)
                | table_tracts["GEOID"].astype(str).str.lower().str.contains(q, na=False)
                | table_tracts["Investment_Rating"].astype(str).str.lower().str.contains(q, na=False)
            ]
        if not table_tracts.empty:
            table_tracts = table_tracts.sort_values(by=metric_col, ascending=False)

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
    render_heading(f"Interactive Tract Inspector (Selected Tract: {primary_geoid})", level=2, emoji="📍")
    render_heading(f"Interactive Tract Inspector — {selected_display_name}", level=2, emoji="📍")
    st.caption(f"Census Tract GEOID: `{primary_geoid}`")

    filtered_tract_options = []
    filtered_tract_labels = {}
    filtered_tract_centers = {}
    if not filtered_tracts.empty:
        for _, t_row in filtered_tracts.sort_values("GEOID").iterrows():
            geoid_str = str(t_row["GEOID"])
            tract_options.append(geoid_str)
            tract_labels[geoid_str] = f"Tract {geoid_str} — {t_row.get('Investment_Rating', '')}"
            t_disp = str(t_row.get("tract_display_name", f"Tract {geoid_str}"))
            filtered_tract_options.append(geoid_str)
            filtered_tract_labels[geoid_str] = (
                f"{t_disp} (GEOID: {geoid_str}) — {t_row.get('Investment_Rating', '')}"
            )
            centroid_pt = t_row.geometry.centroid
            filtered_tract_centers[geoid_str] = (float(centroid_pt.y), float(centroid_pt.x))

    if filtered_tract_options:
    if tract_options:
        # Synchronized keyboard & screen-reader tract selector (econ_keyboard_tract_selector)
        render_synced_selectbox(
            label="Census Tract Selector (Search Filtered Tracts)",
            options=filtered_tract_options,
            format_func=lambda g: filtered_tract_labels.get(g, f"Tract {g}"),
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            placeholder=f"Current: {primary_geoid} — Type a GEOID or rating to switch tracts...",
            help_text="Keyboard-accessible alternative to clicking census tracts on the map. Selecting a tract highlights and centers it on the map.",
            center_lookup=tract_centers,
            placeholder=f"Current: {selected_display_name} ({primary_geoid}) — Type a county, tract name, or GEOID...",
            help_text=(
                "Keyboard-accessible alternative to clicking census tracts on the map. "
                "Selecting a tract highlights and centers it on the map."
            ),
            center_lookup=filtered_tract_centers,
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

        # Verify loaded OSM regional cache matches the selected tract's county before intersecting
        active_geom = selected_row.geometry.iloc[0]
        if gdf_infra.empty or not tract_matches_region(primary_geoid, region_cfg):
            tract_infra = fetch_tract_osm_features(active_geom)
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

        likely_anchor, dream_anchor = recommend_anchors(base_j, detected_features)

        col_info, col_controls = st.columns([1, 1.2])

        job_growth_label = get_job_growth_label(data_config["lodes_start_year"], data_config["lodes_end_year"])
        if is_verified_home_val:
            home_value_line = (
                f"- **Median Home Value (ACS {data_config['acs_year']} B25077_001E):** "
                f"`${int(round(base_val)):,}` "
                "*(see Data Sources and Assumptions below)*"
            )
        else:
            home_value_line = (
                f"- **Modeled Home Value Estimate (Job-Based Proxy):** `${int(round(base_val)):,}` "
                "*(synthetic job-based proxy — see Data Sources and Assumptions below)*"
            )

        with col_info:
            st.markdown(
                f"- **Baseline Jobs ({data_config['lodes_end_year']}):** `{int(base_j):,}`\n"
                f"- **{job_growth_label}:** `{jg:+d}` (:{trend_color}[{trend_word}])\n"
                f"{home_value_line}"
            )
            render_heading("Existing Infrastructure Context (OSM)", level=3, emoji="🔍")
            render_heading("Existing Community Amenities & Anchors (OpenStreetMap)", level=3, emoji="🔍")
            if detected_features:
                render_semantic_list([f"✅ Detected: `{feat}`" for feat in detected_features])
            st.markdown("**🔍 Existing Infrastructure Context (OSM):**")
            if detected_features:
            if not osm_context_ok:
                st.warning(
                    f"OpenStreetMap context is currently unavailable ({osm_context_error}). Existing commercial anchors could not be verified for this tract."
                )
            elif detected_features:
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
                render_semantic_list(["*No major commercial anchors detected via OpenStreetMap in this census tract.*"])
            st.success(f"**Suggested Next Anchor (Based on Local Amenity Gaps):** {likely_anchor}")
            st.info(f"**Long-Term Catalyst Scenario:** {dream_anchor}")

        with col_controls:
            current_mods = st.session_state.tract_modifications.get(primary_geoid, [])
            with st.form(key=f"sim_form_{primary_geoid}"):
                selected_adds = st.multiselect(
                    "Select Anchors to Deploy:",
                    options=FEATURE_OPTIONS,
                    default=current_mods,
                    help="Pick one or more civic, commercial, or transit investments to simulate in this tract.",
                )
                c1, c2 = st.columns([1, 1])
                run_sim = c1.form_submit_button("Load Simulation")
                clear_sim = c2.form_submit_button("Clear Tract")

            if run_sim:
                st.session_state.tract_modifications[primary_geoid] = selected_adds
                st.session_state.sim_status_message = (
                    f"Simulation loaded for {selected_display_name} (GEOID {primary_geoid}) "
                    f"with {len(selected_adds)} deployed anchor(s)."
                )
                st.rerun()
            if clear_sim:
                st.session_state.tract_modifications[primary_geoid] = []
                st.session_state.sim_status_message = (
                    f"Simulation cleared for {selected_display_name} (GEOID {primary_geoid})."
                )
                st.rerun()

        # --- I-O MATH ---
        st.markdown("---")
        render_heading("Projected Input-Output (I-O) Impact", level=2, emoji="📊")
        render_heading("Projected Economic Impact (Stylized Input-Output Model)", level=2, emoji="📊")
        st.caption(
            "Input-Output (I-O) estimates model direct facility jobs, supplier (indirect) jobs, and "
            "worker-spending (induced) jobs using stylized planning multipliers. See **Data Sources and Assumptions** below."
        )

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
                st.success(f"**Plausible Fit:** {', '.join(projection['plausible_flags'])}")
            if projection["stretch_flags"]:
                st.warning(f"**Stretch Goal:** {', '.join(projection['stretch_flags'])}")
            if projection["dream_flags"]:
                st.error(f"**Dream Scenario:** {', '.join(projection['dream_flags'])}")

        if projection["synergy_active"]:
            st.success("**Transit-Oriented Development Synergy Activated!** Labor pool expands by 25%.")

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
        t1, t2, t3 = st.tabs(["Local Host Impact", "Regional Halo Impact", "Temporal Impact Horizon"])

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
                    "(clip(180,000 + 1,200 × high_wage_growth + 45 × baseline_jobs, 95,000, 650,000)) "
                    "adjusted by stylized housing lift multipliers. See Data Sources and Assumptions below."
                )
            )
            d4.metric(
                get_tab1_home_value_label(is_verified_home_val, data_config["acs_year"]),
                f"${int(round(primary_proj_val)):,}",
                delta=f"${int(round(primary_proj_val - base_val)):+,} ({tot_housing_pct * 100:+.1f}%)",
                help=hv_metric_help,
            )
            if not is_verified_home_val:
                st.caption(
                    "Note: Home values shown above are derived from a job-based modeled proxy, not live sales data. "
                    "Open **Data Sources and Assumptions** below to review the formula and stylized I-O multipliers."
                )
            if current_mods:
                st.markdown("#### Job Creation Breakdown (Direct, Supplier, Worker-Spending, Retail & Halo)")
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
                    f"The model detected a **{zone_type}** topology, dynamically adjusting the trade area "
                    f"radius to **{halo_radius_miles} miles** ({len(spillover_geoids)} intersecting neighbor tracts)."
                )
            h1, h2, h3, h4 = st.columns(4)
            h1.metric("Spillover Job Creation", f"+{int(halo_total_jobs)} jobs")
            h2.metric("Halo Retail/Dining Lift", f"+{int(halo_retail)} service jobs")
            h3.metric("Halo Municipal Tax Lift", f"+${halo_tax:,.0f}")
            h4.metric("Secondary Housing Bump", f"+{tot_housing_pct * 100 * HALO_HOUSING_FACTOR:.1f}% avg lift")
            if current_mods:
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
            if current_mods:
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
            else:
                st.info(
                    "No anchors have been deployed for this tract yet. "
                    "Pick one or more anchors in the **Tract Inspector** above and click **Load Simulation** "
                    "to view the multi-year development, ramp-up, and maturation timeline."
                )

        if st.session_state.sim_status_message:
            sim_live_region.announce(st.session_state.sim_status_message)
        else:
            sim_live_region.clear()

        alert_live_region.clear()
        kpi_live_region.announce(
            f"Impact metrics updated for tract {primary_geoid}: "
            f"Impact metrics updated for {selected_display_name} (GEOID {primary_geoid}): "
            f"${tot_capex:,}M capital investment, {int(primary_proj_jobs):,} total local jobs "
            f"(+{int(primary_jobs_created)} net local lift), +{int(halo_total_jobs)} regional spillover jobs, "
            f"${tot_tax:,.0f} host municipal tax lift."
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
        export_records, csv_payload, json_payload = get_memoized_scenario_exports(
            session_state=st.session_state,
            gdf_mapped=gdf_mapped,
            tract_modifications=st.session_state.tract_modifications,
            selected_geoid=primary_geoid,
            selected_region=selected_region,
            scope=export_scope,
            precomputed_halos={primary_geoid: active_halo},
            precomputed_projections={primary_geoid: projection},
        )
        file_suffix = f"tract_{primary_geoid}" if export_scope == "active" else f"multi_tract_{len(export_records)}"

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.download_button(
                label="Download Scenario CSV",
                data=csv_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp_col2:
            st.download_button(
                label="Download Scenario JSON",
                data=json_payload,
                file_name=f"pa_economic_scenario_{file_suffix}.json",
                mime="application/json",
                use_container_width=True,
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
