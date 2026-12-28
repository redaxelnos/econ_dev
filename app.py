import streamlit as st
import pandas as pd
import geopandas as gpd
import osmnx as ox
import folium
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

from simulation_utils import (
    FEATURE_OPTIONS,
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
    fetch_federal_boundaries,
    fetch_osm_regional,
    fetch_osm_tract,
    fetch_permit_data,
    filter_counterfactual_tracts,
    format_status_warning,
    make_loader_status,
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

    np.random.seed(42)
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

    map_output = st_folium(m, use_container_width=True, returned_objects=["last_clicked"], height=500)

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
