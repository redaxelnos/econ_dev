from pathlib import Path
from unittest.mock import patch

import geopandas as gpd
from shapely.errors import GEOSException
from shapely.geometry import Polygon

import a11y_controls
import app
from simulation_utils import compute_spillover_halo

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_format_data_health_banner_reports_only_degraded_or_unavailable():
    statuses = [
        {
            "source": "HUD Qualified Census Tracts (QCT)",
            "data": gpd.GeoDataFrame(),
            "status": "ok",
            "message": "",
            "loaded_at": None,
            "skipped": False,
        },
        {
            "source": "WPRDC Commercial Permits",
            "data": gpd.GeoDataFrame(),
            "status": "ok",
            "message": "",
            "loaded_at": None,
            "skipped": True,
        },
        {
            "source": "Federal Opportunity Zones (OZ)",
            "data": gpd.GeoDataFrame(),
            "status": "unavailable",
            "message": "Federal Opportunity Zones (OZ) service timed out.",
            "loaded_at": None,
            "skipped": False,
        },
        {
            "source": "OpenStreetMap (Tract)",
            "data": gpd.GeoDataFrame(),
            "status": "degraded",
            "message": "OpenStreetMap tract infrastructure service is temporarily unavailable.",
            "loaded_at": None,
            "skipped": False,
        },
    ]
    banner = app.format_data_health_banner(statuses)
    assert banner is not None
    assert "Federal Opportunity Zones (OZ)" in banner
    assert "OpenStreetMap (Tract)" in banner
    assert "WPRDC Commercial Permits" not in banner

    assert app.format_data_health_banner([statuses[0], statuses[1]]) is None


def test_spillover_halo_reports_geometry_error_instead_of_swallowing():
    poly = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
    gdf = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[poly], crs="EPSG:4326")

    with patch.object(gpd.GeoDataFrame, "to_crs", side_effect=GEOSException("Invalid topology")):
        halo = compute_spillover_halo(
            gdf, "42003010300", ["Medium / Regional-Scale Hospital / Medical Center"]
        )

    assert halo["zone_type"] == "Unknown"
    assert halo["error"] is not None
    assert "Unable to compute the spatial spillover halo" in halo["error"]


def test_stateful_map_viewport_persists_on_click_and_resets_on_region_change():
    fake_state = {}
    with patch.object(a11y_controls.st, "session_state", fake_state):
        # Initial region Pittsburgh
        lat, lon, zoom = a11y_controls.init_map_view_state(
            "econ_map_view", 40.4406, -79.9959, 12.0, context_key="Pittsburgh"
        )
        assert (lat, lon, zoom) == (40.4406, -79.9959, 12.0)

        # User pans and zooms in, then clicks a tract
        map_output = {
            "center": {"lat": 40.451234, "lng": -79.981111},
            "zoom": 14,
            "last_clicked": {"lat": 40.451, "lng": -79.981},
        }
        updated = app.sync_map_viewport_from_output(
            map_output, key_prefix="econ_map_view", session_state=fake_state
        )
        assert updated is True

        # On rerun in the same region, viewport is preserved
        lat2, lon2, zoom2 = a11y_controls.init_map_view_state(
            "econ_map_view", 40.4406, -79.9959, 12.0, context_key="Pittsburgh"
        )
        assert (lat2, lon2, zoom2) == (40.451234, -79.981111, 14.0)

        # Changing selected_region resets viewport to new region defaults
        lat3, lon3, zoom3 = a11y_controls.init_map_view_state(
            "econ_map_view", 39.9526, -75.1652, 12.0, context_key="Philadelphia"
        )
        assert (lat3, lon3, zoom3) == (39.9526, -75.1652, 12.0)


def test_map_visual_polish_oz_color_collapsed_layer_control_and_returned_objects():
    source = APP_PATH.read_text(encoding="utf-8")
    assert "#5B21B6" in source
    assert "Federal Opportunity Zones" in source
    assert "#FFFFFF" not in source
    assert "folium.LayerControl" not in source
    assert 'returned_objects=["last_clicked", "center", "zoom"]' in source
