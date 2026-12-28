import json
import logging
from pathlib import Path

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
from a11y_controls import (
    focus_map_on,
    render_map_navigation_controls,
    render_synced_selectbox,
)
from a11y_helpers import (
    mount_live_region,
    render_accessible_table,
    render_heading,
    render_viz_summary,
)
from simulation_utils import IO_MATRIX

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
ACS_UNAVAILABLE_LABEL = "Unavailable (ACS Suppressed)"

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

osm_tags = {
    "amenity": ["bank", "hospital", "childcare", "university", "college", "clinic", "dentist", "pharmacy"],
    "shop": ["supermarket", "mall", "wholesale"],
    "healthcare": ["hospital", "clinic", "center"],
}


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


# 3. True Polygon OSM Loaders (Live volatile source with bounded 24h TTL)
@st.cache_data(ttl=86400)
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


@st.cache_data(ttl=86400)
def load_osm_tract(wkt_polygon):
    from shapely import wkt

    try:
        gdf = ox.features_from_polygon(wkt.loads(wkt_polygon), tags=osm_tags)
        if not gdf.empty:
            return gdf.to_crs(epsg=4326)
    except Exception:
        pass
    return gpd.GeoDataFrame()


# 4. Federal Boundaries (Prebuilt Versioned GeoParquet Snapshot keyed on manifest metadata)
@st.cache_data
def load_federal_boundaries(layer_type: str, snapshot_id: str, file_name: str) -> gpd.GeoDataFrame:
    snapshot_path = DATA_DIR / file_name
    if not snapshot_path.exists():
        return gpd.GeoDataFrame()
    return gpd.read_parquet(snapshot_path)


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


def _render_app() -> None:
    # Prevent OpenStreetMap from hanging the cloud server
    ox.settings.timeout = 20

    st.set_page_config(page_title="PA Economic Gap Analysis", layout="wide")
    st.title("Pennsylvania Economic & Infrastructure Gap Analysis")
    sim_live_region = mount_live_region("econ-sim-status", politeness="polite")
    kpi_live_region = mount_live_region("econ-kpi-status", politeness="polite")
    alert_live_region = mount_live_region("econ-alert-status", politeness="assertive")

    # --- SESSION STATE INITIALIZATION ---
    if "selected_geoid" not in st.session_state:
        st.session_state.selected_geoid = "42003010300"
    if "tract_modifications" not in st.session_state:
        st.session_state.tract_modifications = {}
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

    # --- DYNAMIC SPATIAL SPILLOVER HALO CALCULATION ---
    halo_radius_m, base_radius_m, spillover_geoids, zone_type, halo_radius_miles = 0, 0, [], "Unknown", 0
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
    show_high_opp = st.sidebar.checkbox("High Opportunity Hubs (Amber, short-dash border)", value=default_high_opp)
    show_high_risk = st.sidebar.checkbox("High-Risk / Caution Zones (Crimson, long-dash border)", value=default_high_risk)
    show_qct = st.sidebar.checkbox("Distressed Areas — HUD QCT (Teal, dot-dash border)", value=default_qct)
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
            global_p5, global_p95 = np.percentile(gdf_mapped[metric_col].dropna(), [5, 95])
            vmin, vmax = min(global_p5, gdf_mapped[metric_col].min()), max(global_p95, gdf_mapped[metric_col].max())
            if vmin == vmax:
                vmax += 1
            colormap = cm.LinearColormap(colors=["#B2182B", "#F7F7F7", "#2166AC"], vmin=vmin, vmax=vmax)
            colormap.caption = f"Net Growth: {base_metric}"

            def style_job_base(feature):
                geoid = str(feature["properties"].get("GEOID"))
                is_selected = geoid == st.session_state.selected_geoid
                has_mod = (
                    geoid in st.session_state.tract_modifications
                    and len(st.session_state.tract_modifications[geoid]) > 0
                )
                is_halo = geoid in spillover_geoids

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
                    return {
                        "fillColor": colormap(feature["properties"][metric_col])
                        if feature["properties"][metric_col] is not None
                        else "transparent",
                        "color": "#222222",
                        "weight": 0.8,
                        "fillOpacity": 0.80,
                    }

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
                tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == geoid]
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

        # User-Friendly Layer Name 3
        if show_permits and not gdf_permits.empty:
            HeatMap(
                [[row.geometry.y, row.geometry.x, row["cost"]] for idx, row in gdf_permits.iterrows()],
                name="Capital Investment Permits",
                radius=15,
                blur=10,
            ).add_to(m)

        # User-Friendly Layer Names 4 - 7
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
                    "color": "#3D2C8D",
                    "weight": 3.5,
                    "fillColor": "#3D2C8D",
                    "fillOpacity": 0.20,
                },
            ).add_to(m)

        # Keep layer control collapsed by default so it does not obscure the map at 320px width
        folium.LayerControl(collapsed=True).add_to(m)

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
                    if st.session_state.selected_geoid != clicked_geoid:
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

    deployed_tract_count = sum(1 for mods in st.session_state.tract_modifications.values() if mods)
    if not filtered_tracts.empty:
        avg_job_growth = filtered_tracts["job_growth"].mean()
        avg_hw_growth = filtered_tracts["high_wage_growth"].mean()
        valid_home_vals = filtered_tracts["median_home_value"].dropna()
        avg_home_str = f"${int(round(valid_home_vals.mean())):,}" if not valid_home_vals.empty else ACS_UNAVAILABLE_LABEL
        tract_stats_str = (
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

    selected_row = gdf_mapped[gdf_mapped["GEOID"].astype(str) == st.session_state.selected_geoid]

    if not selected_row.empty:
        row_data = selected_row.iloc[0]
        base_j, base_val = row_data["baseline_jobs"], row_data["median_home_value"]
        base_val_display = format_home_value(base_val)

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

        t1, t2, t3 = st.tabs(["📍 Local Host Impact", "🌊 Regional Halo Impact", "⏳ Temporal Impact Horizon"])

        with t1:
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Est. Capital Investment", f"${tot_capex:,}M")
            d2.metric("Total Local Jobs", f"{int(primary_proj_jobs):,}", delta=f"+{int(primary_jobs_created)} net local lift")
            d3.metric("Host Municipal Tax Lift", f"${tot_tax:,.0f}")
            if has_acs_home_val:
                d4.metric(
                    "Projected Host Median Home Value (ACS)",
                    f"${int(round(primary_proj_val)):,}",
                    delta=f"${int(round(primary_proj_val - base_val)):+,} ({tot_housing_pct * 100:+.1f}%)",
                )
            else:
                d4.metric(
                    "Projected Host Median Home Value (ACS)",
                    ACS_UNAVAILABLE_LABEL,
                    delta=f"{tot_housing_pct * 100:+.1f}% modeled lift (no ACS baseline)",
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
                core_sectors = ", ".join(list(job_categories)[:6]) if job_categories else "Mixed Commercial Operations"
                c1, c2, c3 = st.columns(3)
                with c1:
                    render_heading(f"Phase 1: Years 0 - {max_build_years} (Development)", level=3)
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
