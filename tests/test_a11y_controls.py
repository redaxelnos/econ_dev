"""Tests for keyboard tract selection and single-pointer map navigation in econ_dev."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

a11y_controls = importlib.import_module("a11y_controls")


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
