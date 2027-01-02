import ast
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import folium
import geopandas as gpd
import streamlit as st
import streamlit_folium
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = REPO_ROOT / "app.py"
DATA_DIR = REPO_ROOT / "data"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_geojson_helpers():
    """Import GeoJSON helpers from app.py, falling back to AST-isolated loading if unrelated lines fail."""
    try:
        import app as app_module

        return app_module
    except SyntaxError:
        source = APP_PATH.read_text(encoding="utf-8")
        start_marker = "BASE_MAP_GEOJSON_PROPERTIES: Tuple[str, ...] = ("
        end_marker = "\ndef main() -> None:"
        start_idx = source.index(start_marker)
        end_idx = source.index(end_marker, start_idx)
        snippet = source[start_idx:end_idx]
        namespace = {
            "List": list,
            "Optional": Optional,
            "Set": set,
            "Tuple": tuple,
            "gpd": gpd,
            "st": st,
        }
        exec(compile(snippet, str(APP_PATH), "exec"), namespace)
        return SimpleNamespace(**namespace)


helpers = _load_geojson_helpers()


def _make_sample_tracts(count: int = 4, include_all_base_cols: bool = True) -> gpd.GeoDataFrame:
    geoms = [
        Polygon(
            [
                (-80.02 + i * 0.01, 40.42),
                (-80.01 + i * 0.01, 40.42),
                (-80.01 + i * 0.01, 40.43),
                (-80.02 + i * 0.01, 40.43),
            ]
        )
        for i in range(count)
    ]
    data = {
        "GEOID": [f"42003010{i:03d}" for i in range(count)],
        "tract_tooltip_label": [f"Census Tract {i} (Allegheny)" for i in range(count)],
        "job_growth": [15 * (i - 1) for i in range(count)],
        "high_wage_growth": [8 * i for i in range(count)],
        "Investment_Rating": [
            "⚪ Stable | Net job change: +15 | High-Wage change: +8." for _ in range(count)
        ],
        "suitability_score": [50.0 + i * 10.0 for i in range(count)],
        "suitability_rank": [count - i for i in range(count)],
        # Extra columns that should be stripped from GeoJSON output
        "NAME": [str(i) for i in range(count)],
        "NAMELSAD": [f"Census Tract {i}" for i in range(count)],
        "baseline_jobs": [1000 + i * 50 for i in range(count)],
        "baseline_high_wage_jobs": [400 + i * 20 for i in range(count)],
        "start_jobs": [985 + i * 50 for i in range(count)],
        "start_high_wage_jobs": [392 + i * 20 for i in range(count)],
        "median_home_value": [225000 + i * 10000 for i in range(count)],
        "home_value_is_verified": [True for _ in range(count)],
        "Designation": ["Federal QCT" for _ in range(count)],
    }
    if include_all_base_cols:
        data["home_value_display"] = [f"${225000 + i * 10000:,}" for i in range(count)]
    return gpd.GeoDataFrame(data, geometry=geoms, crs="EPSG:4326")


def test_base_properties_constant_has_exact_six_fields():
    assert helpers.BASE_MAP_GEOJSON_PROPERTIES == (
        "GEOID",
        "tract_tooltip_label",
        "job_growth",
        "high_wage_growth",
        "home_value_display",
        "Investment_Rating",
        "suitability_score",
        "suitability_rank",
    )


def test_project_geojson_columns_keeps_only_six_base_properties_plus_geometry():
    gdf = _make_sample_tracts()
    projected = helpers.project_geojson_columns(gdf, helpers.BASE_MAP_GEOJSON_PROPERTIES)

    assert list(projected.columns) == [*helpers.BASE_MAP_GEOJSON_PROPERTIES, "geometry"]
    assert "baseline_jobs" not in projected.columns
    assert "median_home_value" not in projected.columns
    assert len(projected) == len(gdf)


def test_project_geojson_columns_filters_missing_columns_and_handles_empty():
    gdf_missing = _make_sample_tracts(include_all_base_cols=False)
    projected = helpers.project_geojson_columns(gdf_missing, helpers.BASE_MAP_GEOJSON_PROPERTIES)
    assert "home_value_display" not in projected.columns
    assert set(projected.columns) == (
        set(helpers.BASE_MAP_GEOJSON_PROPERTIES) - {"home_value_display"}
    ) | {"geometry"}

    geom_only = helpers.project_geojson_columns(gdf_missing, ())
    assert list(geom_only.columns) == ["geometry"]

    assert helpers.project_geojson_columns(
        gpd.GeoDataFrame(), helpers.BASE_MAP_GEOJSON_PROPERTIES
    ).empty
    assert helpers.project_geojson_columns(None, helpers.BASE_MAP_GEOJSON_PROPERTIES).empty


def test_serialize_overlay_geojson_emits_zero_properties_and_handles_empty():
    helpers.serialize_overlay_geojson.clear()
    gdf = _make_sample_tracts(count=3)

    payload = helpers.serialize_overlay_geojson(
        gdf, "Low-Income Qualified Tracts", len(gdf), "2026-12-28T16:49:51Z"
    )
    parsed = json.loads(payload)

    assert parsed["type"] == "FeatureCollection"
    assert len(parsed["features"]) == 3
    for feature in parsed["features"]:
        assert feature["properties"] == {}
        assert feature["geometry"]["type"] == "Polygon"

    empty_payload = helpers.serialize_overlay_geojson(
        gpd.GeoDataFrame(), "Empty Overlay", 0, "2026-12-28T16:49:51Z"
    )
    assert json.loads(empty_payload) == {"type": "FeatureCollection", "features": []}

    none_payload = helpers.serialize_overlay_geojson(None, "None Overlay", 0, None)
    assert json.loads(none_payload) == {"type": "FeatureCollection", "features": []}


def test_serialize_overlay_geojson_caches_and_invalidates_on_timestamp():
    helpers.serialize_overlay_geojson.clear()
    gdf = _make_sample_tracts(count=3)

    with patch.object(
        gpd.GeoDataFrame, "to_json", wraps=gpd.GeoDataFrame.to_json, autospec=True
    ) as mock_to_json:
        first = helpers.serialize_overlay_geojson(
            gdf, "Federal Opportunity Zones", len(gdf), "ts-1"
        )
        second = helpers.serialize_overlay_geojson(
            gdf, "Federal Opportunity Zones", len(gdf), "ts-1"
        )
        assert first == second
        assert mock_to_json.call_count == 1

        # Refresh timestamp invalidates cache
        third = helpers.serialize_overlay_geojson(
            gdf, "Federal Opportunity Zones", len(gdf), "ts-2"
        )
        assert third == first
        assert mock_to_json.call_count == 2


def test_serialize_base_tracts_geojson_trims_properties_fills_missing_and_caches():
    helpers.serialize_base_tracts_geojson.clear()
    gdf = _make_sample_tracts(count=4, include_all_base_cols=True)
    geoid_key = tuple(gdf["GEOID"].astype(str).tolist())

    with patch.object(
        gpd.GeoDataFrame, "to_json", wraps=gpd.GeoDataFrame.to_json, autospec=True
    ) as mock_to_json:
        payload = helpers.serialize_base_tracts_geojson(gdf, geoid_key, "job_growth", "ts-1")
        cached = helpers.serialize_base_tracts_geojson(gdf, geoid_key, "job_growth", "ts-1")
        assert payload == cached
        assert mock_to_json.call_count == 1

        # Changing metric_col or timestamp invalidates cache
        helpers.serialize_base_tracts_geojson(gdf, geoid_key, "high_wage_growth", "ts-1")
        assert mock_to_json.call_count == 2
        helpers.serialize_base_tracts_geojson(gdf, geoid_key, "job_growth", "ts-2")
        assert mock_to_json.call_count == 3

    parsed = json.loads(payload)
    assert len(parsed["features"]) == 4
    expected_keys = set(helpers.BASE_MAP_GEOJSON_PROPERTIES)
    for feature in parsed["features"]:
        assert set(feature["properties"].keys()) == expected_keys

    # Empty GeoDataFrame returns valid empty FeatureCollection without error
    empty_payload = helpers.serialize_base_tracts_geojson(
        gpd.GeoDataFrame(), (), "job_growth", "ts-1"
    )
    assert json.loads(empty_payload) == {"type": "FeatureCollection", "features": []}

    # Synthetic dataset missing one of the 6 base columns still renders cleanly with GeoJsonTooltip
    gdf_missing = _make_sample_tracts(count=2, include_all_base_cols=False)
    missing_key = tuple(gdf_missing["GEOID"].astype(str).tolist())
    missing_payload = helpers.serialize_base_tracts_geojson(
        gdf_missing, missing_key, "job_growth", "ts-3"
    )
    missing_parsed = json.loads(missing_payload)
    for feature in missing_parsed["features"]:
        assert set(feature["properties"].keys()) == expected_keys
        assert feature["properties"]["home_value_display"] == ""


def test_folium_renders_trimmed_base_and_geometry_only_overlays():
    helpers.serialize_base_tracts_geojson.clear()
    helpers.serialize_overlay_geojson.clear()
    gdf = _make_sample_tracts(count=3)
    geoid_key = tuple(gdf["GEOID"].astype(str).tolist())

    base_json = helpers.serialize_base_tracts_geojson(gdf, geoid_key, "job_growth", "ts-render")
    overlay_json = helpers.serialize_overlay_geojson(
        gdf, "Low-Income Qualified Tracts", len(gdf), "ts-render"
    )

    m = folium.Map(location=[40.425, -80.00], zoom_start=12)
    folium.GeoJson(
        base_json,
        name="Job Growth Heatmap",
        style_function=lambda f: {
            "fillColor": "#1a9850" if f["properties"].get("job_growth", 0) >= 0 else "#d73027",
            "color": "#222222",
            "weight": 0.8,
            "fillOpacity": 0.80,
        },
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
                "Median Home Value:",
                "Rating:",
            ],
        ),
    ).add_to(m)
    folium.GeoJson(
        overlay_json,
        name="Low-Income Qualified Tracts",
        style_function=lambda x: {
            "color": "#005F73",
            "weight": 3.5,
            "fillColor": "#005F73",
            "fillOpacity": 0.20,
            "dashArray": "8, 3, 2, 3",
        },
    ).add_to(m)

    html = m._repr_html_()
    assert "Census Tract 0 (Allegheny)" in html
    assert "baseline_jobs" not in html


def test_benchmark_trimmed_and_cached_payload_reduces_bytes_and_rerun_time():
    helpers.serialize_base_tracts_geojson.clear()
    helpers.serialize_overlay_geojson.clear()

    tract_files = sorted(DATA_DIR.glob("pa_tracts_lodes8_acs_*.parquet"))
    qct_files = sorted(DATA_DIR.glob("pa_qct_*.parquet"))
    if tract_files and qct_files:
        base_gdf = gpd.read_parquet(tract_files[-1])
        base_gdf["tract_tooltip_label"] = (
            base_gdf["NAMELSAD"].fillna("") + " (" + base_gdf["GEOID"].astype(str) + ")"
        )
        base_gdf["home_value_display"] = "$250,000"
        base_gdf["Investment_Rating"] = "⚪ Stable | Net job change: +10 | High-Wage change: +5."
        overlay_gdf = gpd.read_parquet(qct_files[-1])
    else:
        base_gdf = _make_sample_tracts(count=400)
        overlay_gdf = _make_sample_tracts(count=150)

    geoid_key = tuple(base_gdf["GEOID"].astype(str).tolist())

    t0 = time.perf_counter()
    full_base_json = base_gdf.to_json()
    full_overlay_json = overlay_gdf.to_json()
    uncached_full_elapsed = time.perf_counter() - t0

    # Prime caches
    trimmed_base_json = helpers.serialize_base_tracts_geojson(
        base_gdf, geoid_key, "job_growth", "bench-ts"
    )
    trimmed_overlay_json = helpers.serialize_overlay_geojson(
        overlay_gdf, "Low-Income Qualified Tracts", len(overlay_gdf), "bench-ts"
    )

    # Measure cached rerun time
    t1 = time.perf_counter()
    cached_base_json = helpers.serialize_base_tracts_geojson(
        base_gdf, geoid_key, "job_growth", "bench-ts"
    )
    cached_overlay_json = helpers.serialize_overlay_geojson(
        overlay_gdf, "Low-Income Qualified Tracts", len(overlay_gdf), "bench-ts"
    )
    cached_rerun_elapsed = time.perf_counter() - t1

    assert cached_base_json == trimmed_base_json
    assert cached_overlay_json == trimmed_overlay_json
    assert len(trimmed_base_json) < len(full_base_json)
    assert len(trimmed_overlay_json) < len(full_overlay_json)
    assert cached_rerun_elapsed < uncached_full_elapsed


def _extract_function_node(tree: ast.Module, func_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return node
    raise AssertionError(f"Function {func_name!r} not found in app.py")


def test_app_map_builder_wires_trimmed_and_cached_geojson_and_keeps_layer_names():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    base_map_fn = _extract_function_node(tree, "build_cached_base_folium_map")
    overlay_fn = _extract_function_node(tree, "build_cached_overlay_feature_group")
    permits_fn = _extract_function_node(tree, "build_cached_permits_heatmap_group")
    dynamic_fn = _extract_function_node(tree, "build_dynamic_session_feature_groups")
    main_fn = _extract_function_node(tree, "main")

    # Verify all 7 canonical layer names are preserved across the map and overlay builders.
    expected_layers = [
        "Job Growth Heatmap",
        "Simulated Interventions",
        "Commercial Building Permits",
        "High-Opportunity Job Hubs",
        "High-Risk Distressed Tracts",
        "Low-Income Qualified Tracts",
        "Federal Opportunity Zones",
    ]
    base_src = ast.get_source_segment(source, base_map_fn) or ""
    overlay_src = ast.get_source_segment(source, overlay_fn) or ""
    permits_src = ast.get_source_segment(source, permits_fn) or ""
    dynamic_src = ast.get_source_segment(source, dynamic_fn) or ""
    main_src = ast.get_source_segment(source, main_fn) or ""

    assert '"Job Growth Heatmap"' in base_src
    assert '"Simulated Interventions"' in dynamic_src
    assert '"Commercial Building Permits"' in permits_src
    for static_overlay_name in expected_layers[3:]:
        assert f'"{static_overlay_name}"' in main_src
        assert static_overlay_name in helpers._STATIC_OVERLAY_STYLES

    assert "serialize_base_tracts_geojson(" in base_src
    assert "serialize_overlay_geojson(" in overlay_src
    assert "style_function=style_job_base" in base_src
    assert "folium.features.GeoJsonPopup(" in base_src
    assert "folium.features.GeoJsonTooltip(" not in base_src
    assert "folium.features.GeoJsonTooltip(" not in main_src


def test_st_folium_call_uses_stable_key_dynamic_viewport_and_render_false():
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))

    # Cached resource decorators on base map and static overlay builders
    for fn_name in (
        "build_cached_base_folium_map",
        "build_cached_overlay_feature_group",
        "build_cached_permits_heatmap_group",
    ):
        fn_node = _extract_function_node(tree, fn_name)
        decorator_sources = [ast.unparse(d) for d in fn_node.decorator_list]
        assert any("st.cache_resource" in d for d in decorator_sources), (
            f"{fn_name} must be decorated with @st.cache_resource"
        )

    # Pre-rendering inside build_cached_base_folium_map via m.get_root().render()
    base_map_fn = _extract_function_node(tree, "build_cached_base_folium_map")
    base_map_src = ast.get_source_segment(source, base_map_fn) or ""
    assert "m.get_root().render()" in base_map_src
    # Viewport coordinates must not be part of the cached base map signature
    base_param_names = [arg.arg for arg in base_map_fn.args.args]
    assert "map_lat" not in base_param_names
    assert "map_lon" not in base_param_names
    assert "map_zoom" not in base_param_names

    # Verify st_folium call in main() passes key, center, zoom, render=False,
    # feature_group_to_add, and returned_objects=["last_clicked", "center", "zoom"].
    main_fn = _extract_function_node(tree, "main")
    st_folium_calls = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "st_folium"
    ]
    assert len(st_folium_calls) == 1
    kw_map = {kw.arg: kw.value for kw in st_folium_calls[0].keywords if kw.arg is not None}

    for required_kw in (
        "key",
        "center",
        "zoom",
        "render",
        "feature_group_to_add",
        "returned_objects",
    ):
        assert required_kw in kw_map, f"st_folium call is missing required keyword {required_kw!r}"

    assert isinstance(kw_map["render"], ast.Constant) and kw_map["render"].value is False
    assert ast.unparse(kw_map["center"]) == "(map_lat, map_lon)"
    assert ast.unparse(kw_map["zoom"]) == "round(map_zoom)"
    assert ast.unparse(kw_map["returned_objects"]) == "['last_clicked', 'center', 'zoom']"


def test_cached_base_map_immutability_and_identical_js_hash_across_pan_zoom():
    helpers.serialize_base_tracts_geojson.clear()
    helpers.serialize_overlay_geojson.clear()
    helpers.build_cached_base_folium_map.clear()
    helpers.build_cached_overlay_feature_group.clear()

    gdf = _make_sample_tracts(count=5)
    geoid_key = tuple(gdf["GEOID"].astype(str).tolist())

    cached_map = helpers.build_cached_base_folium_map(
        gdf,
        data_vintage="test-vintage",
        active_map_metric="job_growth",
        screener_enabled=False,
        vmin=-15.0,
        vmax=45.0,
        base_geoid_key=geoid_key,
        screener_cache_key="default",
        home_val_alias="Median Home Value (ACS 2024):",
        census_load_timestamp="ts-1",
    )
    cached_overlay = helpers.build_cached_overlay_feature_group(
        gdf.iloc[:2],
        "Low-Income Qualified Tracts",
        2,
        "ts-qct-1",
    )

    # Second call with same cache key returns the exact cached map object
    cached_map_again = helpers.build_cached_base_folium_map(
        gdf,
        data_vintage="test-vintage",
        active_map_metric="job_growth",
        screener_enabled=False,
        vmin=-15.0,
        vmax=45.0,
        base_geoid_key=geoid_key,
        screener_cache_key="default",
        home_val_alias="Median Home Value (ACS 2024):",
        census_load_timestamp="ts-1",
    )
    assert cached_map_again is cached_map

    orig_children_keys = list(cached_map._children.keys())
    orig_child_ids = {k: v._id for k, v in cached_map._children.items()}

    captured_calls = []

    def _fake_component(**kwargs):
        captured_calls.append(kwargs)
        return kwargs["default"]

    viewports = [
        (40.4406, -79.9959, 11),
        (40.4812, -79.9201, 13),
        (39.9526, -75.1652, 10),
    ]
    with patch.object(streamlit_folium, "_component_func", side_effect=_fake_component):
        for idx, (lat, lon, zoom) in enumerate(viewports):
            m_view = helpers.clone_cached_map_for_render(cached_map)
            fgs = helpers.build_dynamic_session_feature_groups(
                filtered_tracts=gdf,
                gdf_mapped=gdf,
                primary_geoid=str(gdf["GEOID"].iloc[idx]),
                tract_modifications={},
                highlighted_halos=set(),
                catchment_neighbor_geoids=set(),
                is_ring_scope=False,
                trade_area_catchment={"is_ring": False},
            )
            if idx % 2 == 0:
                fgs.append(helpers.clone_cached_feature_group(cached_overlay))

            streamlit_folium.st_folium(
                m_view,
                key=helpers.MAIN_MAP_COMPONENT_KEY,
                center=(lat, lon),
                zoom=zoom,
                render=False,
                feature_group_to_add=fgs or None,
                width=None,
                returned_objects=["last_clicked", "center", "zoom"],
                height=500,
            )

    # Identical JS hash across all 3 pan/zoom viewport positions
    hashes = [call["key"] for call in captured_calls]
    assert len(set(hashes)) == 1
    assert [call["center"] for call in captured_calls] == [(v[0], v[1]) for v in viewports]
    assert [call["zoom"] for call in captured_calls] == [v[2] for v in viewports]

    # Cached base map and cached overlay FeatureGroup were never mutated in place
    assert list(cached_map._children.keys()) == orig_children_keys
    assert {k: v._id for k, v in cached_map._children.items()} == orig_child_ids
    assert cached_overlay._parent is None

    # 7-field GeoJsonPopup is preserved in the rendered leaflet script
    rendered_script = captured_calls[0]["script"]
    for field in (
        "tract_tooltip_label",
        "suitability_rank",
        "suitability_score",
        "job_growth",
        "high_wage_growth",
        "home_value_display",
        "Investment_Rating",
    ):
        assert field in rendered_script


def test_dynamic_session_feature_groups_highlight_selection_halos_and_interventions():
    gdf = _make_sample_tracts(count=4)
    selected_geoid = str(gdf["GEOID"].iloc[0])
    halo_geoid = str(gdf["GEOID"].iloc[1])
    mod_geoid = str(gdf["GEOID"].iloc[2])
    catchment_geoid = str(gdf["GEOID"].iloc[3])

    groups = helpers.build_dynamic_session_feature_groups(
        filtered_tracts=gdf,
        gdf_mapped=gdf,
        primary_geoid=selected_geoid,
        tract_modifications={
            mod_geoid: [
                {
                    "type": "Custom <script>alert(1)</script> Hub",
                    "jobs": 120,
                    "wage_tier": "High-Wage",
                }
            ]
        },
        highlighted_halos={halo_geoid},
        catchment_neighbor_geoids={catchment_geoid},
        is_ring_scope=False,
        trade_area_catchment={"is_ring": False},
    )
    group_names = [fg.layer_name for fg in groups]
    assert "Trade-Area Catchment Tracts" in group_names
    assert "Selected Tract Highlight" in group_names
    assert "Spillover Halos" in group_names
    assert "Modified Tracts" in group_names
    assert "Simulated Interventions" in group_names

    # Render dynamic groups onto a scratch map to inspect styles and escaped marker HTML
    scratch = folium.Map(location=[40.425, -80.00], zoom_start=12)
    for fg in groups:
        fg.add_to(scratch)
    html = scratch.get_root().render()
    assert "#9400D3" in html  # selected tract purple highlight
    assert "#004C97" in html  # spillover halo blue
    assert "#005A32" in html  # modified tract green highlight
    assert "#99EFE5" in html  # catchment neighbor teal tint
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html


def test_benchmark_cached_prerendered_folium_map_assembly_and_js_hash():
    helpers.serialize_base_tracts_geojson.clear()
    helpers.build_cached_base_folium_map.clear()

    tract_files = sorted(DATA_DIR.glob("pa_tracts_lodes8_acs_*.parquet"))
    if tract_files:
        base_gdf = gpd.read_parquet(tract_files[-1])
        base_gdf["tract_tooltip_label"] = (
            base_gdf["NAMELSAD"].fillna("") + " (" + base_gdf["GEOID"].astype(str) + ")"
        )
        base_gdf["home_value_display"] = "$250,000"
        base_gdf["Investment_Rating"] = "⚪ Stable | Net job change: +10 | High-Wage change: +5."
        base_gdf["suitability_score"] = 50.0
        base_gdf["suitability_rank"] = 1
    else:
        base_gdf = _make_sample_tracts(count=400)

    geoid_key = tuple(base_gdf["GEOID"].astype(str).tolist())
    vmin, vmax = -100.0, 200.0
    base_json = helpers.serialize_base_tracts_geojson(
        base_gdf, geoid_key, "job_growth", "bench-map-ts"
    )

    # Before: uncached rebuild + full m.get_root().render() on every pan
    uncached_times_ms = []
    for lat, lon, zoom in [(40.4406, -79.9959, 11), (40.50, -79.90, 12), (40.38, -80.05, 10)]:
        t0 = time.perf_counter()
        m_uncached = folium.Map(location=[lat, lon], zoom_start=zoom, tiles="OpenStreetMap")
        cmap = helpers._build_map_colormap(False, "job_growth", vmin, vmax)
        folium.GeoJson(
            base_json,
            name="Job Growth Heatmap",
            style_function=lambda f, c=cmap: {
                "fillColor": c(helpers.clamp_value(f["properties"].get("job_growth"), vmin, vmax))
                if helpers.clamp_value(f["properties"].get("job_growth"), vmin, vmax) is not None
                else "transparent",
                "color": "#222222",
                "weight": 0.8,
                "fillOpacity": 0.80,
            },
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
                    "Median Home Value:",
                    "Rating:",
                ],
            ),
        ).add_to(m_uncached)
        m_uncached.get_root().render()
        uncached_times_ms.append((time.perf_counter() - t0) * 1000.0)

    # Prime the @st.cache_resource base map
    helpers.build_cached_base_folium_map(
        base_gdf,
        data_vintage="bench-vintage",
        active_map_metric="job_growth",
        screener_enabled=False,
        vmin=vmin,
        vmax=vmax,
        base_geoid_key=geoid_key,
        screener_cache_key="default",
        home_val_alias="Median Home Value:",
        census_load_timestamp="bench-map-ts",
    )

    # After: warm-cache map assembly across 3 pan/zoom positions
    warm_times_ms = []
    js_hashes = []
    primary_geoid = str(base_gdf["GEOID"].iloc[0])

    def _capture_hash(**kwargs):
        js_hashes.append(kwargs["key"])
        return kwargs["default"]

    with patch.object(streamlit_folium, "_component_func", side_effect=_capture_hash):
        for lat, lon, zoom in [(40.4406, -79.9959, 11), (40.50, -79.90, 12), (40.38, -80.05, 10)]:
            t1 = time.perf_counter()
            cached_m = helpers.build_cached_base_folium_map(
                base_gdf,
                data_vintage="bench-vintage",
                active_map_metric="job_growth",
                screener_enabled=False,
                vmin=vmin,
                vmax=vmax,
                base_geoid_key=geoid_key,
                screener_cache_key="default",
                home_val_alias="Median Home Value:",
                census_load_timestamp="bench-map-ts",
            )
            m_view = helpers.clone_cached_map_for_render(cached_m)
            dynamic_fgs = helpers.build_dynamic_session_feature_groups(
                filtered_tracts=base_gdf,
                gdf_mapped=base_gdf,
                primary_geoid=primary_geoid,
                tract_modifications={},
                highlighted_halos=set(),
                catchment_neighbor_geoids=set(),
                is_ring_scope=False,
                trade_area_catchment={"is_ring": False},
            )
            warm_times_ms.append((time.perf_counter() - t1) * 1000.0)

            streamlit_folium.st_folium(
                m_view,
                key=helpers.MAIN_MAP_COMPONENT_KEY,
                center=(lat, lon),
                zoom=zoom,
                render=False,
                feature_group_to_add=dynamic_fgs or None,
                width=None,
                returned_objects=["last_clicked", "center", "zoom"],
                height=500,
            )

    median_uncached_ms = statistics.median(uncached_times_ms)
    median_warm_ms = statistics.median(warm_times_ms)
    assert median_warm_ms < 100.0, (
        f"Expected warm map assembly < 100 ms, got {median_warm_ms:.1f} ms"
    )
    assert median_warm_ms < median_uncached_ms
    assert len(set(js_hashes)) == 1
