"""Tests for keyboard tract selection and single-pointer map navigation in econ_dev."""

import ast
import importlib
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from unittest.mock import patch

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

a11y_controls = importlib.import_module("a11y_controls")


def _load_app_helper(name: str):
    app_path = REPO_ROOT / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1, f"Expected exactly 1 definition of {name} in app.py, found {len(nodes)}"
    module_ast = ast.Module(body=nodes, type_ignores=[])
    namespace = {
        "Any": Any,
        "Callable": Callable,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "gpd": gpd,
        "pd": pd,
    }
    exec(compile(module_ast, str(app_path), "exec"), namespace)
    return namespace[name]


build_tract_selector_data = _load_app_helper("build_tract_selector_data")


def test_map_navigation_controls_clamp_and_reset():
    _lat, _lon, zoom = a11y_controls.apply_navigation_action(
        40.4406, -79.9959, 12.0, "zoom_in", 40.4406, -79.9959, 12.0, max_zoom=16.0
    )
    assert zoom == 13.0

    _, _, zoomed_max = a11y_controls.apply_navigation_action(
        40.4406, -79.9959, 16.0, "zoom_in", 40.4406, -79.9959, 12.0, max_zoom=16.0
    )
    assert zoomed_max == 16.0

    _, _, zoomed_min = a11y_controls.apply_navigation_action(
        40.4406, -79.9959, 6.0, "zoom_out", 40.4406, -79.9959, 12.0, min_zoom=6.0
    )
    assert zoomed_min == 6.0


def test_context_reset_when_region_changes():
    fake_state = {}
    with patch.object(a11y_controls.st, "session_state", fake_state):
        a11y_controls.init_map_view_state(
            "econ_map_view", 40.4406, -79.9959, 12.0, context_key="Pittsburgh"
        )
        fake_state["econ_map_view_lat"] = 40.50
        # Same region preserves panned viewport
        lat, _, _ = a11y_controls.init_map_view_state(
            "econ_map_view", 40.4406, -79.9959, 12.0, context_key="Pittsburgh"
        )
        assert lat == pytest.approx(40.50)

        # Switching region resets to new region defaults
        lat_phl, lon_phl, zoom_phl = a11y_controls.init_map_view_state(
            "econ_map_view", 39.9526, -75.1652, 12.0, context_key="Philadelphia"
        )
        assert (lat_phl, lon_phl, zoom_phl) == (39.9526, -75.1652, 12.0)


def test_econ_dev_app_wires_tract_selector_and_map_nav():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "render_map_navigation_controls" in source
    assert "render_synced_selectbox" in source
    assert "econ_tract_selector" in source
    assert "econ_map_last_click" in source
    assert 'external_state_key="selected_geoid"' in source


def test_map_navigation_controls_live_region_and_plain_labels():
    import inspect

    source = inspect.getsource(a11y_controls.render_map_navigation_controls)
    assert "queue_live_announcement(" in source
    assert "flush_live_announcement(" in source
    assert "mount_live_region(" in source
    for emoji in ('"🧭 ', '"\u2795 ', '"\u2796 ', '"🔄 ', '"⬆️ ', '"⬇️ ', '"⬅️ ', '"➡️ '):
        assert emoji not in source


def test_render_synced_selectbox_dict_center_lookup():
    fake_state = {
        "econ_map_view_lat": 40.0,
        "econ_map_view_lon": -79.0,
        "econ_map_view_zoom": 8.0,
    }
    captured = {}

    def fake_selectbox(*_args, **kwargs):
        captured["on_change"] = kwargs["on_change"]
        return fake_state.get(kwargs["key"])

    center_map = {"42003010300": (40.4406, -79.9959)}
    with (
        patch.object(a11y_controls.st, "session_state", fake_state),
        patch.object(a11y_controls.st, "selectbox", side_effect=fake_selectbox),
    ):
        a11y_controls.render_synced_selectbox(
            label="Census Tract Selector",
            options=["42003010300", "42101000100"],
            format_func=str,
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            center_lookup=center_map,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
        # No map center mutation on render alone
        assert fake_state["econ_map_view_lat"] == pytest.approx(40.0)

        # Selecting a tract present in dict focuses map
        fake_state["econ_tract_selector"] = "42003010300"
        captured["on_change"]()
        assert fake_state["selected_geoid"] == "42003010300"
        assert fake_state["econ_tract_selected_id"] == "42003010300"
        assert fake_state["econ_tract_source"] == "selector"
        assert fake_state["econ_map_view_lat"] == pytest.approx(40.4406)
        assert fake_state["econ_map_view_lon"] == pytest.approx(-79.9959)
        assert fake_state["econ_map_view_zoom"] == pytest.approx(12.0)

        # Selecting a tract absent from dict does not fail or move map
        fake_state["econ_tract_selector"] = "42101000100"
        captured["on_change"]()
        assert fake_state["selected_geoid"] == "42101000100"
        assert fake_state["econ_map_view_lat"] == pytest.approx(40.4406)
        assert fake_state["econ_map_view_lon"] == pytest.approx(-79.9959)


def test_render_synced_selectbox_callable_center_lookup_is_lazy():
    fake_state = {
        "econ_map_view_lat": 40.0,
        "econ_map_view_lon": -79.0,
        "econ_map_view_zoom": 9.0,
    }
    captured = {}
    calls = []

    def fake_selectbox(*_args, **kwargs):
        captured["on_change"] = kwargs["on_change"]
        return fake_state.get(kwargs["key"])

    def resolver(geoid):
        calls.append(geoid)
        if geoid == "42003010300":
            return (40.4406, -79.9959)
        return None

    with (
        patch.object(a11y_controls.st, "session_state", fake_state),
        patch.object(a11y_controls.st, "selectbox", side_effect=fake_selectbox),
    ):
        a11y_controls.render_synced_selectbox(
            label="Census Tract Selector",
            options=["42003010300", "42101000100"],
            format_func=str,
            state_prefix="econ_tract",
            selector_key="econ_tract_selector",
            center_lookup=resolver,
            map_key_prefix="econ_map_view",
            focus_min_zoom=12.0,
            external_state_key="selected_geoid",
        )
        # Must never invoke resolver during render
        assert calls == []

        # Selection change resolves single centroid and focuses map
        fake_state["econ_tract_selector"] = "42003010300"
        captured["on_change"]()
        assert calls == ["42003010300"]
        assert fake_state["selected_geoid"] == "42003010300"
        assert fake_state["econ_map_view_lat"] == pytest.approx(40.4406)
        assert fake_state["econ_map_view_lon"] == pytest.approx(-79.9959)
        assert fake_state["econ_map_view_zoom"] == pytest.approx(12.0)

        # Returning None from resolver skips focus_map_on cleanly
        fake_state["econ_tract_selector"] = "42101000100"
        captured["on_change"]()
        assert calls == ["42003010300", "42101000100"]
        assert fake_state["econ_map_view_lat"] == pytest.approx(40.4406)
        assert fake_state["econ_map_view_lon"] == pytest.approx(-79.9959)


def test_build_tract_selector_data_sorted_labels_and_lazy_centroid():
    centroid_calls = []

    class SpyGeom:
        def __init__(self, geoid: str, poly: Polygon):
            self._geoid = geoid
            self._poly = poly
            self.is_empty = poly.is_empty

        @property
        def centroid(self):
            centroid_calls.append(self._geoid)
            return self._poly.centroid

    p1 = Polygon([(-80.02, 40.42), (-79.98, 40.42), (-79.98, 40.46), (-80.02, 40.46)])
    p2 = Polygon([(-75.20, 39.94), (-75.16, 39.94), (-75.16, 39.98), (-75.20, 39.98)])
    df = pd.DataFrame(
        {
            "GEOID": ["42101000100", "42003010300"],
            "tract_display_name": [
                "Philadelphia County, Tract 1",
                "Allegheny County, Tract 103",
            ],
            "Investment_Rating": ["Tier 1 — High Opportunity", "Tier 2 — Moderate"],
            "geometry": [SpyGeom("42101000100", p2), SpyGeom("42003010300", p1)],
        }
    )

    options, labels, resolve_center = build_tract_selector_data(df)

    assert options == ["42003010300", "42101000100"]
    assert labels["42003010300"] == (
        "Allegheny County, Tract 103 (GEOID: 42003010300) — Tier 2 — Moderate"
    )
    assert labels["42101000100"] == (
        "Philadelphia County, Tract 1 (GEOID: 42101000100) — Tier 1 — High Opportunity"
    )
    # Zero centroid calculations during selector option/label preparation
    assert centroid_calls == []

    # Resolving one tract computes centroid only for that tract
    center = resolve_center("42003010300")
    assert centroid_calls == ["42003010300"]
    assert center is not None
    assert center[0] == pytest.approx(40.44, abs=1e-6)
    assert center[1] == pytest.approx(-80.00, abs=1e-6)

    # Unknown GEOID returns None without touching any geometry
    assert resolve_center("99999999999") is None
    assert centroid_calls == ["42003010300"]


def test_build_tract_selector_data_edge_cases():
    # Empty and None inputs
    opts, labels, resolve = build_tract_selector_data(gpd.GeoDataFrame())
    assert opts == []
    assert labels == {}
    assert resolve("42003010300") is None

    opts_none, labels_none, resolve_none = build_tract_selector_data(None)
    assert opts_none == []
    assert labels_none == {}
    assert resolve_none("42003010300") is None

    # Missing optional columns, duplicate GEOIDs, missing and empty geometries
    p_first = Polygon([(-80.02, 40.42), (-79.98, 40.42), (-79.98, 40.46), (-80.02, 40.46)])
    p_dup = Polygon([(-75.20, 39.94), (-75.16, 39.94), (-75.16, 39.98), (-75.20, 39.98)])
    gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300", "42003010300", "42043020100", "42101000100"],
        },
        geometry=[p_first, p_dup, None, Polygon()],
        crs="EPSG:4326",
    )

    options, labels, resolve_center = build_tract_selector_data(gdf)
    assert options == ["42003010300", "42043020100", "42101000100"]
    assert labels["42003010300"] == "Tract 42003010300 (GEOID: 42003010300) — "

    # Duplicate GEOID resolves using .iloc[0]
    center = resolve_center("42003010300")
    assert center is not None
    assert center[0] == pytest.approx(40.44, abs=1e-6)
    assert center[1] == pytest.approx(-80.00, abs=1e-6)

    # Missing and empty geometries return None cleanly
    assert resolve_center("42043020100") is None
    assert resolve_center("42101000100") is None


def test_app_uses_lazy_tract_selector_without_iterrows_centroids():
    source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "def build_tract_selector_data(" in source
    assert 'filtered_tracts.sort_values("GEOID").iterrows()' not in source
