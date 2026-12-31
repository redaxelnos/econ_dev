from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import Point, Polygon

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import refresh_data  # noqa: E402

import app  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
LEGACY_ROOT_MANIFEST = REPO_ROOT / "data_manifest.json"
LEGACY_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "refresh_data.yml"
CONSOLIDATED_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "data-refresh.yml"


def _sample_poly() -> Polygon:
    return Polygon([(-80.0, 40.4), (-79.99, 40.4), (-79.99, 40.41), (-80.0, 40.41)])


def test_single_authoritative_manifest_and_consolidated_workflow():
    assert not LEGACY_ROOT_MANIFEST.exists(), "Legacy root data_manifest.json must be removed"
    assert MANIFEST_PATH.exists(), (
        "data/data_manifest.json must exist as the authoritative manifest"
    )
    assert not LEGACY_WORKFLOW.exists(), (
        "Duplicate .github/workflows/refresh_data.yml must be removed"
    )
    assert CONSOLIDATED_WORKFLOW.exists(), (
        "Consolidated .github/workflows/data-refresh.yml must exist"
    )

    wf_text = CONSOLIDATED_WORKFLOW.read_text(encoding="utf-8")
    assert "scripts/refresh_data.py" in wf_text
    assert "pytest -v" in wf_text
    assert "add-paths: data/" in wf_text


def test_manifest_includes_validated_qct_oz_and_permits_snapshots():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    datasets = manifest["datasets"]
    required_keys = {
        "lodes8",
        "tiger_tracts",
        "acs_b25077",
        "hud_qct",
        "opportunity_zones",
        "wprdc_permits",
    }
    assert required_keys.issubset(set(datasets.keys()))

    for key in required_keys:
        meta = datasets[key]
        assert meta["record_count"] > 0
        assert meta["refreshed_at_utc"].endswith("Z")
        assert (DATA_DIR / meta["file"]).exists(), f"Snapshot file missing for {key}"

    permits_gdf = gpd.read_parquet(DATA_DIR / datasets["wprdc_permits"]["file"])
    refresh_data.validate_permits_snapshot(permits_gdf)
    assert len(permits_gdf) == datasets["wprdc_permits"]["record_count"]


def test_app_loads_qct_oz_and_permits_from_snapshots_without_live_http():
    app.load_federal_boundaries.clear()
    app.load_permit_data.clear()

    with mock.patch("app.requests.get", side_effect=AssertionError("Live HTTP must not be called")):
        qct_res = app.load_federal_boundaries("QCT")
        oz_res = app.load_federal_boundaries("OZ")
        permit_res = app.load_permit_data()

    for res in (qct_res, oz_res, permit_res):
        assert isinstance(res, dict)
        assert res["status"] == "ok"
        assert res["error"] is None
        assert res["record_count"] > 0
        assert not res["data"].empty
        assert "Parquet Snapshot" in res["source"]

    assert (qct_res["data"]["GEOID"].astype(str).str.startswith("42")).all()
    assert (oz_res["data"]["GEOID"].astype(str).str.startswith("42")).all()
    assert (permit_res["data"]["cost"] > 0).all()


def test_score_investment_risk_uses_populated_qct_and_oz_snapshots():
    app.load_federal_boundaries.clear()
    qct_gdf = app.load_federal_boundaries("QCT")["data"]
    oz_gdf = app.load_federal_boundaries("OZ")["data"]

    qct_geoid = str(qct_gdf["GEOID"].iloc[0])
    oz_geoid = str(oz_gdf["GEOID"].iloc[0])
    non_distressed_geoid = "42999999999"

    sample_tracts = gpd.GeoDataFrame(
        {
            "GEOID": [qct_geoid, oz_geoid, non_distressed_geoid],
            "job_growth": [-15.0, 25.0, 25.0],
            "high_wage_growth": [0.0, 5.0, 50.0],
        },
        geometry=[_sample_poly(), _sample_poly(), _sample_poly()],
        crs="EPSG:4326",
    )

    scored, gdf_high_opp, gdf_high_risk = app.score_investment_risk(sample_tracts, qct_gdf, oz_gdf)

    qct_rating = scored.loc[scored["GEOID"] == qct_geoid, "Investment_Rating"].iloc[0]
    oz_rating = scored.loc[scored["GEOID"] == oz_geoid, "Investment_Rating"].iloc[0]
    std_rating = scored.loc[scored["GEOID"] == non_distressed_geoid, "Investment_Rating"].iloc[0]

    assert "High-Risk / Caution" in qct_rating
    assert "Distressed / High-Growth" in oz_rating
    assert "High Opportunity Hub" in std_rating
    assert qct_geoid in set(gdf_high_risk["GEOID"])
    assert non_distressed_geoid in set(gdf_high_opp["GEOID"])


def test_simulated_snapshot_failures_surface_degraded_status(tmp_path: Path):
    app.load_permit_data.clear()
    app.load_federal_boundaries.clear()

    missing_manifest = tmp_path / "missing_manifest.json"
    permit_missing = app.load_permit_data(manifest_path=str(missing_manifest))
    qct_missing = app.load_federal_boundaries("QCT", manifest_path=str(missing_manifest))
    oz_missing = app.load_federal_boundaries("OZ", manifest_path=str(missing_manifest))

    for res in (permit_missing, qct_missing, oz_missing):
        assert res["status"] == "degraded"
        assert res["data"].empty
        assert res["error"]

    # Manifest pointing to non-PA GEOID QCT and non-positive cost permits
    bad_qct_path = tmp_path / "bad_qct.parquet"
    gpd.GeoDataFrame(
        {"GEOID": ["36061000100"], "TRACT": ["000100"], "geometry": [_sample_poly()]},
        crs="EPSG:4326",
    ).to_parquet(bad_qct_path, index=False)

    bad_permits_path = tmp_path / "bad_permits.parquet"
    gpd.GeoDataFrame(
        {
            "cost": [0.0],
            "latitude": [40.44],
            "longitude": [-79.99],
            "geometry": [Point(-79.99, 40.44)],
        },
        crs="EPSG:4326",
    ).to_parquet(bad_permits_path, index=False)

    bad_manifest = tmp_path / "data_manifest.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "datasets": {
                    "hud_qct": {
                        "file": "bad_qct.parquet",
                        "vintage": "2025",
                        "refreshed_at_utc": "2026-12-29T00:00:00Z",
                    },
                    "wprdc_permits": {
                        "file": "bad_permits.parquet",
                        "vintage": "PLI",
                        "refreshed_at_utc": "2026-12-29T00:00:00Z",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    qct_bad = app.load_federal_boundaries("QCT", manifest_path=str(bad_manifest))
    permits_bad = app.load_permit_data(manifest_path=str(bad_manifest))
    assert qct_bad["status"] == "degraded"
    assert "42" in qct_bad["error"]
    assert permits_bad["status"] == "degraded"
    assert "positive-cost" in permits_bad["error"]


def test_federal_boundaries_live_arcgis_fallback_on_missing_or_invalid_manifest(tmp_path: Path):
    app.load_federal_boundaries.clear()
    app.load_federal_boundaries_snapshot.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    arcgis_url = "https://services.arcgis.com/example/FeatureServer/0/query"

    fake_feature = {
        "type": "Feature",
        "properties": {"GEOID": "42003010300", "TRACT": "010300", "NAME": "103"},
        "geometry": {
            "type": "Polygon",
            "coordinates": [
                [[-80.0, 40.4], [-79.99, 40.4], [-79.99, 40.41], [-80.0, 40.41], [-80.0, 40.4]]
            ],
        },
    }
    fake_resp = mock.MagicMock()
    fake_resp.__enter__.return_value = fake_resp
    fake_resp.__exit__.return_value = False
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {"type": "FeatureCollection", "features": [fake_feature]}

    fake_session = mock.MagicMock()
    fake_session.get.return_value = fake_resp

    with mock.patch.object(app, "get_http_session", return_value=fake_session):
        res_live = app.load_federal_boundaries(
            "QCT", service_url=arcgis_url, manifest_path=str(missing_manifest)
        )

    assert res_live["status"] == "ok"
    assert len(res_live["data"]) == 1
    assert res_live["data"]["GEOID"].iloc[0] == "42003010300"
    assert "Fallback" in res_live["source"]
    assert fake_session.get.call_count == 1


def test_osm_loaders_return_structured_status_on_failure_and_empty():
    app.load_osm_regional.clear()
    app.load_osm_tract.clear()

    class InsufficientResponseError(Exception):
        pass

    mirror_count = len(app.OSM_OVERPASS_ENDPOINTS)
    fake_ox = SimpleNamespace(
        _errors=SimpleNamespace(InsufficientResponseError=InsufficientResponseError),
        features_from_place=mock.MagicMock(side_effect=requests.Timeout("Overpass timeout")),
        features_from_polygon=mock.MagicMock(
            side_effect=[
                *[RuntimeError("Overpass 504")] * mirror_count,
                InsufficientResponseError("No matching features"),
            ]
        ),
    )

    with mock.patch.object(app, "ox", fake_ox):
        skipped = app.load_osm_regional(None)
        assert skipped["status"] == "skipped"
        assert skipped["data"].empty

        try:
            app.load_osm_regional("Allegheny County, Pennsylvania, USA")
            raise AssertionError("Expected OSMDataError when all Overpass mirrors time out")
        except app.OSMDataError as exc:
            assert exc.status == "degraded"
            assert "Timeout" in exc.user_message

        poly_wkt = _sample_poly().wkt
        try:
            app.load_osm_tract(poly_wkt)
            raise AssertionError("Expected OSMDataError when all Overpass mirrors fail")
        except app.OSMDataError as exc:
            assert exc.status == "degraded"
            assert "RuntimeError" in exc.user_message

        app.load_osm_tract.clear()
        tract_empty = app.load_osm_tract(poly_wkt)
        assert tract_empty["status"] == "ok"
        assert tract_empty["error"] is None
        assert tract_empty["data"].empty


def test_warning_banner_and_data_sources_table_surface_degraded_layers():
    config = app.build_data_config()
    acs_result = {"status": "live", "error": None, "loaded_at": "2026-12-29T01:46:53Z"}
    layer_statuses = {
        "qct": app.make_layer_status(
            "HUD Low-Income Qualified Census Tracts (QCT)",
            gpd.GeoDataFrame(
                {"GEOID": ["42003010300"], "geometry": [_sample_poly()]}, crs="EPSG:4326"
            ),
            status="ok",
            loaded_at="2026-12-29T01:46:53Z",
            source="Parquet Snapshot (pa_qct.parquet)",
            vintage="2025",
        ),
        "oz": app.make_layer_status(
            "Federal Opportunity Zones (OZ)",
            status="degraded",
            error="Snapshot pa_oz.parquet is missing.",
            loaded_at="2026-12-29T01:46:53Z",
            source="Parquet Snapshot (pa_oz.parquet)",
            vintage="2018 Designation",
        ),
        "permits": app.make_layer_status(
            "Pittsburgh Commercial Building Permits (WPRDC)",
            gpd.GeoDataFrame(
                {"cost": [500000.0], "geometry": [Point(-79.99, 40.44)]},
                crs="EPSG:4326",
            ),
            status="ok",
            loaded_at="2026-12-29T01:46:53Z",
            source="Parquet Snapshot (pa_permits.parquet)",
            vintage="PLI Permits",
        ),
        "osm": app.make_layer_status(
            "OpenStreetMap Amenities (Tract)",
            status="degraded",
            error="Live OpenStreetMap tract query timed out.",
            loaded_at="2026-12-29 01:47:00 UTC",
            source="Live OpenStreetMap (500m tract buffer)",
            vintage="Live Overpass API",
        ),
    }

    warning = app.format_layer_health_warning(list(layer_statuses.values()))
    assert warning is not None
    assert "Federal Opportunity Zones (OZ)" in warning
    assert "OpenStreetMap Amenities (Tract)" in warning
    assert "HUD Low-Income Qualified Census Tracts" not in warning

    df = app.build_data_sources_table(
        config=config,
        load_timestamps={"census": "2026-12-29 01:46:53 UTC"},
        acs_result=acs_result,
        layer_statuses=layer_statuses,
    )
    assert "Health Status" in df.columns
    oz_health = df.loc[df["Dataset"] == "Federal Opportunity Zones", "Health Status"].iloc[0]
    osm_health = df.loc[df["Dataset"].str.contains("OpenStreetMap"), "Health Status"].iloc[0]
    qct_health = df.loc[
        df["Dataset"].str.contains("Qualified Census Tracts"), "Health Status"
    ].iloc[0]
    assert "Degraded" in oz_health
    assert "Degraded" in osm_health
    assert "Healthy (1 features)" in qct_health


def test_refresh_permits_validation_and_failure_preservation(tmp_path: Path):
    # Rejects non-positive cost
    bad_cost = gpd.GeoDataFrame(
        {"cost": [100.0, 0.0], "latitude": [40.44, 40.45], "longitude": [-79.99, -79.98]},
        geometry=[Point(-79.99, 40.44), Point(-79.98, 40.45)],
        crs="EPSG:4326",
    )
    with pytest.raises(refresh_data.ValidationError, match="positive cost"):
        refresh_data.validate_permits_snapshot(bad_cost)

    # Rejects out-of-PA coordinates
    bad_coords = gpd.GeoDataFrame(
        {"cost": [50000.0], "latitude": [34.05], "longitude": [-118.24]},
        geometry=[Point(-118.24, 34.05)],
        crs="EPSG:4326",
    )
    with pytest.raises(refresh_data.ValidationError, match="Pennsylvania bounds"):
        refresh_data.validate_permits_snapshot(bad_coords)

    # Preserves existing snapshots if WPRDC fetch fails
    existing_manifest = tmp_path / "data_manifest.json"
    existing_permits = tmp_path / "pa_permits_existing.parquet"
    existing_manifest.write_text('{"snapshot_id": "keep-me"}\n', encoding="utf-8")
    existing_permits.write_bytes(b"existing-permits")

    with (
        mock.patch.object(refresh_data, "discover_latest_lodes_years", return_value=(2019, 2024)),
        mock.patch.object(refresh_data, "discover_latest_tiger_year", return_value=2026),
        mock.patch.object(
            refresh_data, "discover_latest_acs_year", return_value=(2024, "summary_file")
        ),
        mock.patch.object(
            refresh_data,
            "fetch_lodes8",
            return_value=(pd.DataFrame({"GEOID": ["42003010300"]}), "u"),
        ),
        mock.patch.object(
            refresh_data,
            "fetch_tiger_tracts",
            return_value=(
                gpd.GeoDataFrame(
                    {"GEOID": ["42003010300"], "geometry": [_sample_poly()]}, crs="EPSG:4326"
                ),
                "u",
            ),
        ),
        mock.patch.object(
            refresh_data,
            "fetch_acs_b25077",
            return_value=(
                pd.DataFrame({"GEOID": ["42003010300"], "median_home_value": [200000.0]}),
                "u",
            ),
        ),
        mock.patch.object(
            refresh_data,
            "fetch_arcgis_pa_layer",
            return_value=(
                gpd.GeoDataFrame(
                    {
                        "GEOID": ["42003010300"],
                        "TRACT": ["010300"],
                        "NAME": ["103"],
                        "STATE_NAME": ["Pennsylvania"],
                        "Designation": ["Test"],
                        "geometry": [_sample_poly()],
                    },
                    crs="EPSG:4326",
                ),
                "u",
                "2025",
            ),
        ),
        mock.patch.object(
            refresh_data,
            "fetch_wprdc_commercial_permits",
            side_effect=RuntimeError("Simulated WPRDC outage"),
        ),
    ):
        exit_code = refresh_data.main(["--output-dir", str(tmp_path)])

    assert exit_code == 1
    assert json.loads(existing_manifest.read_text(encoding="utf-8")) == {"snapshot_id": "keep-me"}
    assert existing_permits.read_bytes() == b"existing-permits"
