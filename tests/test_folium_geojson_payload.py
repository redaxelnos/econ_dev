import ast
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import folium
import geopandas as gpd
import streamlit as st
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


def test_app_map_builder_wires_trimmed_and_cached_geojson_and_keeps_layer_names():
    source = APP_PATH.read_text(encoding="utf-8")
    # Isolate the active Folium map assembly try-block in main()
    marker = "m = folium.Map("
    start_idx = source.rindex(marker)
    end_marker = 'sync_map_viewport_from_output(map_output, key_prefix="econ_map_view")'
    end_idx = source.index(end_marker, start_idx) + len(end_marker)
    block = source[start_idx:end_idx]

    # Dedent by 8 spaces so the active map block parses cleanly via ast.parse
    dedented = "\n".join(
        line[8:] if line.startswith("        ") else line for line in block.splitlines()
    )
    tree = ast.parse(dedented)

    calls = sorted(
        (node for node in ast.walk(tree) if isinstance(node, ast.Call)),
        key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
    )
    layer_names = []
    geojson_first_args = []
    for node in calls:
        func = node.func
        func_name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if func_name in {"GeoJson", "FeatureGroup", "HeatMap"}:
            layer_names.extend(
                kw.value.value
                for kw in node.keywords
                if kw.arg == "name"
                and isinstance(kw.value, ast.Constant)
                and isinstance(kw.value.value, str)
            )
        if func_name == "GeoJson" and node.args:
            geojson_first_args.append(ast.unparse(node.args[0]))

    assert layer_names == [
        "Job Growth Heatmap",
        "Simulated Interventions",
        "Commercial Building Permits",
        "High-Opportunity Job Hubs",
        "High-Risk Distressed Tracts",
        "Low-Income Qualified Tracts",
        "Federal Opportunity Zones",
    ]
    assert len(geojson_first_args) == 5
    assert geojson_first_args[0] == "base_tracts_geojson"
    assert all(arg.startswith("serialize_overlay_geojson(") for arg in geojson_first_args[1:])
    assert "serialize_base_tracts_geojson(" in block
    assert "style_function=style_job_base" in block
    assert "folium.features.GeoJsonPopup(" in block
    assert "folium.features.GeoJsonTooltip(" not in block
