from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import geopandas as gpd
import requests
from shapely.errors import GEOSException
from shapely.geometry import Polygon

import a11y_controls
import app
from simulation_utils import compute_spillover_halo

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _sample_feature(geoid: str = "42003010300") -> dict:
    return {
        "type": "Feature",
        "properties": {"GEOID": geoid, "TRACT": geoid[-6:], "NAME": "103"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [
                    [-80.02, 40.42],
                    [-79.97, 40.42],
                    [-79.97, 40.46],
                    [-80.02, 40.46],
                    [-80.02, 40.42],
                ]
            ],
        },
    }


def test_permit_loader_surfaces_degraded_status_on_snapshot_failure(tmp_path):
    app.load_permit_data.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    res_fail = app.load_permit_data(manifest_path=str(missing_manifest))
    assert res_fail["status"] == "degraded"
    assert res_fail["data"].empty
    assert "https://" not in res_fail["error"]
    assert "Traceback" not in res_fail["error"]

    # Valid default snapshot returns ok without calling live HTTP
    app.load_permit_data.clear()
    with patch("app.requests.get", side_effect=AssertionError("Live HTTP must not be called")):
        res_ok = app.fetch_permit_data_with_status(
            "https://data.wprdc.org/api/3/action/datastore_search", "res-1"
        )
    assert res_ok["status"] == "ok"
    assert len(res_ok["data"]) > 0


def test_federal_boundaries_surfaces_degraded_status_on_snapshot_failure(tmp_path):
    app.load_federal_boundaries.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    res_missing = app.load_federal_boundaries("QCT", manifest_path=str(missing_manifest))
    assert res_missing["status"] == "degraded"
    assert res_missing["data"].empty
    assert "https://" not in res_missing["error"]

    # Valid default snapshot returns ok without calling live HTTP
    app.load_federal_boundaries.clear()
    url = "https://services6.arcgis.com/example/FeatureServer/0/query"
    with patch("app.requests.get", side_effect=AssertionError("Live HTTP must not be called")):
        res_ok = app.fetch_federal_boundaries_with_status("QCT", url)
    assert res_ok["status"] == "ok"
    assert len(res_ok["data"]) > 0


def test_permit_loader_raises_typed_error_and_does_not_cache_failure(tmp_path):
    app.load_permit_data.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    with patch.object(app, "MANIFEST_PATH", missing_manifest):
        res_fail = app.fetch_permit_data_with_status(
            "https://data.wprdc.org/api/3/action/datastore_search", "res-1"
        )
        assert res_fail["status"] == "degraded"
        assert res_fail["data"].empty
        assert "https://" not in res_fail["message"]
        assert "Traceback" not in res_fail["message"]

    app.load_permit_data.clear()
    res_ok = app.fetch_permit_data_with_status(
        "https://data.wprdc.org/api/3/action/datastore_search", "res-1"
    )
    assert res_ok["status"] == "ok"
    assert not res_ok["data"].empty


def test_federal_boundaries_partial_pagination_raises_and_does_not_cache(tmp_path):
    app.load_federal_boundaries.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    url = "https://services6.arcgis.com/example/FeatureServer/0/query"
    with patch.object(app, "MANIFEST_PATH", missing_manifest):
        res_partial = app.fetch_federal_boundaries_with_status("QCT", url)
        assert res_partial["status"] == "degraded"
        assert res_partial["data"].empty
        assert "https://" not in res_partial["message"]
        assert "Traceback" not in res_partial["message"]

    app.load_federal_boundaries.clear()
    res_ok = app.fetch_federal_boundaries_with_status("QCT", url)
    assert res_ok["status"] == "ok"
    assert not res_ok["data"].empty


def test_osm_loaders_distinguish_outage_from_empty_with_structured_status():
    app.load_osm_regional.clear()
    app.load_osm_tract.clear()

    class InsufficientResponseError(Exception):
        pass

    sample_osm = gpd.GeoDataFrame(
        {"amenity": ["hospital"]},
        geometry=[Polygon([(-80.01, 40.43), (-80.00, 40.43), (-80.00, 40.44), (-80.01, 40.44)])],
        crs="EPSG:4326",
    )

    mirror_count = len(app.OSM_OVERPASS_ENDPOINTS)
    fake_ox = SimpleNamespace(
        _errors=SimpleNamespace(InsufficientResponseError=InsufficientResponseError),
        features_from_place=MagicMock(
            side_effect=[
                *[requests.ConnectionError("Overpass 504")] * mirror_count,
                sample_osm,
            ]
        ),
        features_from_polygon=MagicMock(
            side_effect=[
                *[TimeoutError("Overpass timeout")] * mirror_count,
                InsufficientResponseError("No features"),
            ]
        ),
    )

    with patch("app.ox", fake_ox):
        res_fail = app.fetch_osm_regional_with_status("Allegheny County, Pennsylvania, USA")
        assert res_fail["status"] == "degraded"
        assert res_fail["data"].empty

        app.load_osm_regional.clear()
        res_ok = app.fetch_osm_regional_with_status("Allegheny County, Pennsylvania, USA")
        assert res_ok["status"] == "ok"
        assert len(res_ok["data"]) == 1
        assert fake_ox.features_from_place.call_count == mirror_count + 1

        poly_wkt = (
            "POLYGON ((-80.02 40.42, -79.97 40.42, -79.97 40.46, -80.02 40.46, -80.02 40.42))"
        )
        tract_fail = app.fetch_osm_tract_with_status(poly_wkt)
        assert tract_fail["status"] == "degraded"

        app.load_osm_tract.clear()
        tract_empty = app.fetch_osm_tract_with_status(poly_wkt)
        assert tract_empty["status"] == "ok"
        assert tract_empty["data"].empty
        assert fake_ox.features_from_polygon.call_count == mirror_count + 1


def test_census_loader_raises_plain_language_error_without_urls():
    app.load_census_data.clear()
    config = app.build_data_config()

    with patch(
        "app._download_to_file",
        side_effect=requests.ConnectionError("https://lehd.ces.census.gov/secret-path 500"),
    ):
        res = app.fetch_census_with_status(config)
        assert res["status"] == "unavailable"
        assert res["data"] is None
        assert "https://" not in res["message"]
        assert "census" in res["message"].lower()


def test_evaluate_investment_risk_marks_unverified_when_qct_or_oz_unavailable():
    row_stable = {"GEOID": "42003010300", "job_growth": 5, "high_wage_growth": 2}
    row_high_opp = {"GEOID": "42003010400", "job_growth": 40, "high_wage_growth": 30}
    row_declining = {"GEOID": "42003010500", "job_growth": -15, "high_wage_growth": -5}
    row_severe = {"GEOID": "42003010600", "job_growth": -50, "high_wage_growth": -20}

    # When both QCT and OZ are available, non-distressed tracts get normal labels
    assert "Stable" in app.evaluate_investment_risk(row_stable, set(), set(), 20.0, True, True)
    assert "High Opportunity Hub" in app.evaluate_investment_risk(
        row_high_opp, set(), set(), 20.0, True, True
    )
    assert "Declining Standard Tract" in app.evaluate_investment_risk(
        row_declining, set(), set(), 20.0, True, True
    )

    # When QCT fails to load, unmatched tracts must be flagged as Unverified instead of non-distressed
    r_stable = app.evaluate_investment_risk(
        row_stable, set(), set(), 20.0, qct_available=False, oz_available=True
    )
    r_high = app.evaluate_investment_risk(
        row_high_opp, set(), set(), 20.0, qct_available=True, oz_available=False
    )
    r_dec = app.evaluate_investment_risk(
        row_declining, set(), set(), 20.0, qct_available=False, oz_available=False
    )
    r_sev = app.evaluate_investment_risk(
        row_severe, set(), set(), 20.0, qct_available=False, oz_available=False
    )

    assert "Unverified" in r_stable and "Stable" not in r_stable
    assert "Unverified" in r_high and "High Opportunity Hub" not in r_high
    assert "Unverified" in r_dec and "Standard Tract" not in r_dec
    assert "Severely Disadvantaged" in r_sev

    # If one layer succeeded and matched the tract, it is still recognized as distressed
    r_known_distressed = app.evaluate_investment_risk(
        row_stable, {"42003010300"}, set(), 20.0, qct_available=True, oz_available=False
    )
    assert "Distressed" in r_known_distressed


def test_format_data_health_banner_reports_only_degraded_or_unavailable():
    statuses = [
        app.make_fetch_status("HUD Qualified Census Tracts (QCT)", gpd.GeoDataFrame(), status="ok"),
        app.make_fetch_status(
            "WPRDC Commercial Permits", gpd.GeoDataFrame(), status="ok", skipped=True
        ),
        app.make_fetch_status(
            "Federal Opportunity Zones (OZ)",
            gpd.GeoDataFrame(),
            status="unavailable",
            message="Federal Opportunity Zones (OZ) service timed out.",
        ),
        app.make_fetch_status(
            "OpenStreetMap (Tract)",
            gpd.GeoDataFrame(),
            status="degraded",
            message="OpenStreetMap tract infrastructure service is temporarily unavailable.",
        ),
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


def test_tooltip_formatting_signed_integers_and_currency():
    poly = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
    gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300"],
            "job_growth": [1250.0],
            "high_wage_growth": [-42.0],
            "baseline_home_value": [285000.0],
        },
        geometry=[poly],
        crs="EPSG:4326",
    )
    formatted = app.add_formatted_tooltip_columns(gdf)
    assert formatted.iloc[0]["job_growth_display"] == "+1,250"
    assert formatted.iloc[0]["high_wage_growth_display"] == "-42"
    assert formatted.iloc[0]["home_value_display"] == "$285,000"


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
