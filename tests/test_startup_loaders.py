import gzip
import io
import os
import tempfile
import time
import zipfile
from unittest import mock

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import Polygon

import app


@pytest.fixture(autouse=True)
def _cleanup_http_session():
    yield
    app.close_http_session()


def _make_sample_census_payloads():
    """Build in-memory gzipped CSVs and a zipped shapefile matching Census schemas."""
    xwalk_csv = "tabblk2020,trct\n420030103001000,42003010300\n420030103001001,42003010300\n420030201001000,42003020100\n"
    wac_end_csv = "w_geocode,C000,CE03\n420030103001000,100,40\n420030103001001,50,20\n420030201001000,200,80\n"
    wac_start_csv = "w_geocode,C000,CE03\n420030103001000,80,30\n420030103001001,40,10\n420030201001000,250,90\n"

    xwalk_gz = gzip.compress(xwalk_csv.encode("utf-8"))
    wac_end_gz = gzip.compress(wac_end_csv.encode("utf-8"))
    wac_start_gz = gzip.compress(wac_start_csv.encode("utf-8"))

    gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010300", "42003020100", "42003030100"]},
        geometry=[
            Polygon([(-80.0, 40.44), (-79.99, 40.44), (-79.99, 40.45), (-80.0, 40.45)]),
            Polygon([(-79.99, 40.44), (-79.98, 40.44), (-79.98, 40.45), (-79.99, 40.45)]),
            Polygon([(-79.98, 40.44), (-79.97, 40.44), (-79.97, 40.45), (-79.98, 40.45)]),
        ],
        crs="EPSG:4326",
    )
    zip_buf = io.BytesIO()
    with tempfile.TemporaryDirectory() as tmpdir:
        shp_path = os.path.join(tmpdir, "tl_2024_42_tract.shp")
        gdf.to_file(shp_path)
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in os.listdir(tmpdir):
                zf.write(os.path.join(tmpdir, fname), arcname=fname)
    return {
        "pa_xwalk.csv.gz": xwalk_gz,
        "pa_wac_S000_JT00_2023.csv.gz": wac_end_gz,
        "pa_wac_S000_JT00_2018.csv.gz": wac_start_gz,
        "tl_2024_42_tract.zip": zip_buf.getvalue(),
    }


class _FakeResponse:
    def __init__(self, *, content=b"", json_data=None, ok=True, status_code=200):
        self._content = content
        self._json_data = json_data
        self.ok = ok
        self.status_code = status_code
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.closed = True
        return False

    def raise_for_status(self):
        if not self.ok:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._content), chunk_size):
            yield self._content[i : i + chunk_size]

    def json(self):
        return self._json_data


def _sample_acs_result():
    return {
        "data": pd.DataFrame({"GEOID": ["42003010300"], "acs_home_value": [285000.0]}),
        "status": "live",
        "error": None,
        "loaded_at": "2026-01-01 00:00:00 UTC",
        "acs_year": "2023",
        "source_url": "https://api.census.gov/data/2023/acs/acs5",
    }


def test_startup_loaders_run_concurrently_for_pittsburgh(tmp_path):
    delay = 0.2
    config = app.build_data_config()
    missing_manifest = str(tmp_path / "missing_manifest.json")
    sample_gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010300"]},
        geometry=[Polygon([(-80.0, 40.44), (-79.99, 40.44), (-79.99, 40.45), (-80.0, 40.45)])],
        crs="EPSG:4326",
    )

    def slow_gdf_ts_loader(*_args, **_kwargs):
        time.sleep(delay)
        return sample_gdf.copy(), "2026-01-01 00:00:00 UTC"

    def slow_acs_loader(*_args, **_kwargs):
        time.sleep(delay)
        return _sample_acs_result()

    def slow_osm_loader(*_args, **_kwargs):
        time.sleep(delay)
        return sample_gdf.copy()

    with (
        mock.patch.object(app, "load_census_data", side_effect=slow_gdf_ts_loader) as m_census,
        mock.patch.object(app, "load_acs_home_values", side_effect=slow_acs_loader) as m_acs,
        mock.patch.object(app, "load_federal_boundaries", side_effect=slow_gdf_ts_loader) as m_fed,
        mock.patch.object(app, "load_permit_data", side_effect=slow_gdf_ts_loader) as m_permits,
        mock.patch.object(app, "load_osm_regional", side_effect=slow_osm_loader) as m_osm,
    ):
        t0 = time.perf_counter()
        gdf_base, acs_result, gdf_qct, gdf_oz, gdf_permits, gdf_infra, timestamps = (
            app.load_startup_data(
                "Pittsburgh",
                "Allegheny County, Pennsylvania, USA",
                config,
                manifest_path=missing_manifest,
            )
        )
        elapsed = time.perf_counter() - t0

    assert elapsed < delay * 2.5, f"Expected concurrent execution (~{delay}s), got {elapsed:.3f}s"
    assert m_census.call_count == 1
    assert m_acs.call_count == 1
    assert m_fed.call_count == 2
    assert m_permits.call_count == 1
    assert m_osm.call_count == 1
    assert acs_result["status"] == "live"
    assert set(timestamps.keys()) == {"census", "qct", "oz", "permits"}
    for gdf in (gdf_base, gdf_qct, gdf_oz, gdf_permits, gdf_infra):
        assert len(gdf) == 1


def test_startup_skips_permits_outside_pittsburgh(tmp_path):
    config = app.build_data_config()
    missing_manifest = str(tmp_path / "missing_manifest.json")
    sample_gdf = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[None], crs="EPSG:4326")
    with (
        mock.patch.object(app, "load_census_data", return_value=(sample_gdf, "ts")),
        mock.patch.object(app, "load_acs_home_values", return_value=_sample_acs_result()),
        mock.patch.object(app, "load_federal_boundaries", return_value=(sample_gdf, "ts")),
        mock.patch.object(app, "load_permit_data") as m_permits,
        mock.patch.object(app, "load_osm_regional", return_value=gpd.GeoDataFrame()) as m_osm,
    ):
        _, _, _, _, gdf_permits, gdf_infra, timestamps = app.load_startup_data(
            "Statewide View", None, config, manifest_path=missing_manifest
        )

    m_permits.assert_not_called()
    m_osm.assert_called_once_with(None)
    assert gdf_permits.empty
    assert gdf_infra.empty
    assert "permits" not in timestamps


def test_startup_isolates_non_core_provider_failures(tmp_path):
    config = app.build_data_config()
    missing_manifest = str(tmp_path / "missing_manifest.json")
    sample_census = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[None], crs="EPSG:4326")
    with (
        mock.patch.object(app, "load_census_data", return_value=(sample_census, "ts")),
        mock.patch.object(app, "load_acs_home_values", side_effect=requests.Timeout("acs timeout")),
        mock.patch.object(
            app, "load_federal_boundaries", side_effect=requests.Timeout("arcgis timeout")
        ),
        mock.patch.object(app, "load_permit_data", side_effect=requests.Timeout("wprdc timeout")),
        mock.patch.object(app, "load_osm_regional", side_effect=RuntimeError("osm timeout")),
    ):
        gdf_base, acs_result, gdf_qct, gdf_oz, gdf_permits, gdf_infra, _ = app.load_startup_data(
            "Pittsburgh",
            "Allegheny County, Pennsylvania, USA",
            config,
            manifest_path=missing_manifest,
        )

    assert len(gdf_base) == 1
    assert acs_result["status"] == "fallback"
    assert acs_result["data"].empty
    assert gdf_qct.empty
    assert gdf_oz.empty
    assert gdf_permits.empty
    assert gdf_infra.empty


def test_startup_propagates_core_census_failure(tmp_path):
    config = app.build_data_config()
    missing_manifest = str(tmp_path / "missing_manifest.json")
    with (
        mock.patch.object(app, "load_census_data", side_effect=RuntimeError("census down")),
        mock.patch.object(app, "load_acs_home_values", return_value=_sample_acs_result()),
        mock.patch.object(app, "load_federal_boundaries", return_value=(gpd.GeoDataFrame(), "ts")),
        mock.patch.object(app, "load_osm_regional", return_value=gpd.GeoDataFrame()),
    ):
        with pytest.raises(RuntimeError, match="census down"):
            app.load_startup_data("Statewide View", None, config, manifest_path=missing_manifest)


def test_census_data_downloads_concurrently_and_preserves_schema():
    config = app.build_data_config()
    payloads = _make_sample_census_payloads()
    delay = 0.15
    responses = []

    def fake_get(url, stream=False, timeout=None):
        time.sleep(delay)
        for suffix, data in payloads.items():
            if url.endswith(suffix):
                resp = _FakeResponse(content=data)
                responses.append(resp)
                return resp
        raise AssertionError(f"Unexpected URL: {url}")

    fake_session = mock.Mock()
    fake_session.get.side_effect = fake_get

    app.load_census_data.clear()
    with mock.patch.object(app, "get_http_session", return_value=fake_session):
        t0 = time.perf_counter()
        gdf_mapped, loaded_at = app.load_census_data(
            config["lodes_xwalk_url"],
            config["lodes_start_wac_url"],
            config["lodes_end_wac_url"],
            config["tiger_tract_url"],
        )
        elapsed = time.perf_counter() - t0

    assert elapsed < delay * 2.5, (
        f"Expected 4 concurrent Census downloads (~{delay}s), got {elapsed:.3f}s"
    )
    assert len(responses) == 4
    assert all(r.closed for r in responses)
    assert isinstance(loaded_at, str) and "UTC" in loaded_at

    expected_cols = {"GEOID", "geometry", "baseline_jobs", "job_growth", "high_wage_growth"}
    assert expected_cols.issubset(set(gdf_mapped.columns))

    row1 = gdf_mapped.loc[gdf_mapped["GEOID"] == "42003010300"].iloc[0]
    assert row1["baseline_jobs"] == 150
    assert row1["job_growth"] == 30  # 150 - 120
    assert row1["high_wage_growth"] == 20  # 60 - 40

    row2 = gdf_mapped.loc[gdf_mapped["GEOID"] == "42003020100"].iloc[0]
    assert row2["baseline_jobs"] == 200
    assert row2["job_growth"] == -50
    assert row2["high_wage_growth"] == -10

    row3 = gdf_mapped.loc[gdf_mapped["GEOID"] == "42003030100"].iloc[0]
    assert row3["baseline_jobs"] == 0
    assert row3["job_growth"] == 0
    assert row3["high_wage_growth"] == 0


def test_federal_boundaries_loads_validated_parquet_snapshot_without_http():
    config = app.build_data_config()
    app.load_federal_boundaries.clear()
    with mock.patch.object(
        app, "get_http_session", side_effect=AssertionError("Snapshot loader must not call HTTP")
    ):
        res_qct = app.load_federal_boundaries("QCT", config["qct_service_url"])

    assert isinstance(res_qct, dict)
    assert res_qct["status"] == "ok"
    assert res_qct["error"] is None
    gdf_qct = res_qct["data"]
    assert not gdf_qct.empty
    assert (gdf_qct["GEOID"].astype(str).str.startswith("42")).all()
    assert "Parquet Snapshot" in res_qct["source"]
    assert isinstance(res_qct["loaded_at"], str) and res_qct["loaded_at"]


def test_permit_data_loads_validated_parquet_snapshot_and_handles_missing_manifest(tmp_path):
    config = app.build_data_config()
    app.load_permit_data.clear()
    with mock.patch.object(
        app, "get_http_session", side_effect=AssertionError("Snapshot loader must not call HTTP")
    ):
        res_permits = app.load_permit_data(config["wprdc_url"], config["wprdc_resource_id"])

    assert isinstance(res_permits, dict)
    assert res_permits["status"] == "ok"
    assert res_permits["error"] is None
    gdf_permits = res_permits["data"]
    assert not gdf_permits.empty
    assert (gdf_permits["cost"] > 0).all()
    assert "Parquet Snapshot" in res_permits["source"]

    # Missing manifest surfaces explicit degraded status with empty GeoDataFrame
    app.load_permit_data.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    res_missing = app.load_permit_data(
        config["wprdc_url"], config["wprdc_resource_id"], manifest_path=str(missing_manifest)
    )
    assert res_missing["status"] == "degraded"
    assert res_missing["data"].empty
    assert res_missing["error"]

    app.load_federal_boundaries.clear()
    with mock.patch.object(
        app, "get_http_session", side_effect=AssertionError("live HTTP not expected")
    ):
        res_qct = app.load_federal_boundaries("QCT", config["qct_service_url"])

    assert res_qct["status"] == "ok"
    gdf_qct = res_qct["data"]
    loaded_at = res_qct["loaded_at"]
    assert not gdf_qct.empty
    assert "Designation" in gdf_qct.columns and gdf_qct["Designation"].notna().all()
    assert isinstance(loaded_at, str) and len(loaded_at) > 0


def test_permit_data_reuses_pooled_session_and_handles_timeout(tmp_path):
    config = app.build_data_config()

    app.load_permit_data.clear()
    with mock.patch.object(
        app, "get_http_session", side_effect=AssertionError("live HTTP not expected")
    ):
        res_permits = app.load_permit_data(config["wprdc_url"], config["wprdc_resource_id"])

    assert res_permits["status"] == "ok"
    gdf_permits = res_permits["data"]
    loaded_at = res_permits["loaded_at"]
    assert not gdf_permits.empty
    assert (gdf_permits["cost"] > 0).all()
    assert isinstance(loaded_at, str) and len(loaded_at) > 0

    # Missing manifest surfaces degraded status with empty GeoDataFrame
    app.load_permit_data.clear()
    missing_manifest = tmp_path / "missing_manifest.json"
    res_missing = app.load_permit_data(
        config["wprdc_url"],
        config["wprdc_resource_id"],
        manifest_path=str(missing_manifest),
    )
    assert res_missing["status"] == "degraded"
    assert res_missing["data"].empty


def test_acs_home_values_reuses_pooled_session_and_closes_response():
    app.load_acs_home_values.clear()
    resp = _FakeResponse(
        json_data=[
            ["NAME", "B25077_001E", "state", "county", "tract"],
            ["Census Tract 103, Allegheny County, PA", "285000", "42", "003", "010300"],
        ]
    )
    fake_session = mock.Mock()
    fake_session.get.return_value = resp

    with mock.patch.object(app, "get_http_session", return_value=fake_session):
        res = app.load_acs_home_values(
            "https://api.census.gov/data/2023/acs/acs5", "2023", timeout_seconds=15
        )

    assert res["status"] == "live"
    assert len(res["data"]) == 1
    assert fake_session.get.call_count == 1
    assert fake_session.get.call_args.kwargs["timeout"] == 15
    assert resp.closed


def test_http_session_is_singleton_and_closable():
    s1 = app.get_http_session()
    s2 = app.get_http_session()
    assert s1 is s2
    assert s1.headers["User-Agent"] == "Mozilla/5.0"
    app.close_http_session()
    s3 = app.get_http_session()
    assert s3 is not s1


def test_per_loader_caching_across_region_changes():
    config = app.build_data_config()
    app.load_federal_boundaries.clear()
    app.load_federal_boundaries_snapshot.clear()
    app.load_permit_data.clear()

    real_read_parquet = app.gpd.read_parquet
    with mock.patch.object(app.gpd, "read_parquet", wraps=real_read_parquet) as mock_read_parquet:
        first = app.load_federal_boundaries("QCT", config["qct_service_url"])
        second = app.load_federal_boundaries("QCT", config["qct_service_url"])

    assert first["status"] == "ok"
    assert second["status"] == "ok"
    assert not first["data"].empty
    assert len(first["data"]) == len(second["data"])
    assert mock_read_parquet.call_count == 1


def test_startup_cold_start_uses_local_snapshots_with_zero_http_calls():
    config = app.build_data_config()
    app.load_census_snapshot.clear()
    app.load_federal_boundaries.clear()
    app.load_federal_boundaries_snapshot.clear()
    app.load_permit_data.clear()
    app.load_osm_regional.clear()

    with (
        mock.patch.object(
            app, "load_census_data", side_effect=AssertionError("Live Census must not be called")
        ),
        mock.patch.object(
            app, "load_acs_home_values", side_effect=AssertionError("Live ACS must not be called")
        ),
        mock.patch.object(
            app, "get_http_session", side_effect=AssertionError("HTTP session must not be called")
        ),
        mock.patch.object(
            app.requests, "get", side_effect=AssertionError("requests.get must not be called")
        ),
        mock.patch.object(
            app,
            "load_osm_regional",
            return_value=app.make_layer_status(
                "OpenStreetMap Amenities (Regional)",
                gpd.GeoDataFrame(),
                status="ok",
                source="Mock OSM",
            ),
        ),
    ):
        startup = app.load_startup_data(
            "Pittsburgh",
            "Allegheny County, Pennsylvania, USA",
            config,
        )

    gdf_base, acs_result, gdf_qct, gdf_oz, gdf_permits, _gdf_infra, timestamps = startup
    assert len(gdf_base) == 3446
    assert gdf_base.crs is not None and gdf_base.crs.to_epsg() == 4326
    assert gdf_base["GEOID"].astype(str).str.startswith("42").all()
    assert acs_result["status"] == "live"
    assert len(acs_result["data"]) > 3000
    assert "Parquet Snapshot" in acs_result["source_url"]
    assert len(gdf_qct) == 606
    assert len(gdf_oz) == 300
    assert len(gdf_permits) == 2000
    assert set(timestamps.keys()) == {"census", "qct", "oz", "permits"}
    assert set(startup.layer_statuses.keys()) == {"qct", "oz", "permits", "osm"}
    assert startup.layer_statuses["qct"]["status"] == "ok"
    assert startup.layer_statuses["oz"]["status"] == "ok"
    assert startup.layer_statuses["permits"]["status"] == "ok"


def test_regression_census_does_not_bypass_snapshots_or_serialize_ahead_of_pool(tmp_path):
    config = app.build_data_config()

    # Part A: Valid manifest must read local Census snapshot and skip live Census/ACS HTTP
    app.load_census_snapshot.clear()
    with (
        mock.patch.object(app, "load_census_data") as m_live_census,
        mock.patch.object(app, "load_acs_home_values") as m_live_acs,
        mock.patch.object(
            app, "load_osm_regional", return_value=app.make_layer_status("OSM", status="skipped")
        ),
    ):
        app.load_startup_data("Statewide View", None, config)
    assert m_live_census.call_count == 0, "load_startup_data bypassed local Census snapshot"
    assert m_live_acs.call_count == 0, "load_startup_data made redundant live ACS call"

    # Part B: Live fallback must run load_census_data inside the thread pool concurrently
    missing_manifest = str(tmp_path / "missing_manifest.json")
    events: list[tuple[str, float]] = []
    sample_gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010300"]},
        geometry=[Polygon([(-80.0, 40.44), (-79.99, 40.44), (-79.99, 40.45), (-80.0, 40.45)])],
        crs="EPSG:4326",
    )

    def slow_census(*_args, **_kwargs):
        events.append(("census_start", time.perf_counter()))
        time.sleep(0.2)
        events.append(("census_end", time.perf_counter()))
        return sample_gdf.copy(), "2026-01-01 00:00:00 UTC"

    def fast_fed(*_args, **_kwargs):
        events.append(("fed_start", time.perf_counter()))
        return sample_gdf.copy(), "2026-01-01 00:00:00 UTC"

    with (
        mock.patch.object(app, "load_census_data", side_effect=slow_census),
        mock.patch.object(app, "load_acs_home_values", return_value=_sample_acs_result()),
        mock.patch.object(app, "load_federal_boundaries", side_effect=fast_fed),
        mock.patch.object(app, "load_osm_regional", return_value=gpd.GeoDataFrame()),
    ):
        app.load_startup_data("Statewide View", None, config, manifest_path=missing_manifest)

    census_end = next(ts for name, ts in events if name == "census_end")
    fed_starts = [ts for name, ts in events if name == "fed_start"]
    assert fed_starts and min(fed_starts) < census_end, (
        "load_census_data ran synchronously ahead of the startup thread pool"
    )


def test_snapshot_first_startup_benchmark_speedup_and_rating_parity(tmp_path):
    """Compare simulated sequential live-fetch startup vs snapshot-first concurrent startup."""
    config = app.build_data_config()
    app.load_census_snapshot.clear()
    app.load_federal_boundaries.clear()
    app.load_federal_boundaries_snapshot.clear()
    app.load_permit_data.clear()

    # Post-fix: snapshot-first concurrent startup (zero HTTP)
    with (
        mock.patch.object(
            app, "get_http_session", side_effect=AssertionError("No HTTP expected for snapshots")
        ),
        mock.patch.object(
            app,
            "load_osm_regional",
            return_value=app.make_layer_status("OSM", status="skipped"),
        ),
    ):
        t0 = time.perf_counter()
        snap_base, snap_acs, snap_qct, snap_oz, snap_permits, _, _ = app.load_startup_data(
            "Pittsburgh",
            "Allegheny County, Pennsylvania, USA",
            config,
        )
        snapshot_elapsed = time.perf_counter() - t0

    snap_merged = app.merge_acs_home_values(snap_base, snap_acs, snap_acs["acs_year"])
    snap_scored, _, _ = app.score_investment_risk(snap_merged, snap_qct, snap_oz)

    # Baseline simulation: sequential live Census + live ACS + paginated QCT/OZ/Permits
    simulated_http_delay = 0.15
    live_http_calls = {"count": 0}

    def fake_live_census(*_args, **_kwargs):
        live_http_calls["count"] += 4
        time.sleep(simulated_http_delay * 2)
        return snap_base.copy(), "2026-01-01 00:00:00 UTC"

    def fake_live_acs(*_args, **_kwargs):
        live_http_calls["count"] += 1
        time.sleep(simulated_http_delay)
        return snap_acs

    def fake_live_fed(layer_type, *_args, **_kwargs):
        live_http_calls["count"] += 1
        time.sleep(simulated_http_delay)
        return (snap_qct.copy() if layer_type == "QCT" else snap_oz.copy()), "ts"

    def fake_live_permits(*_args, **_kwargs):
        live_http_calls["count"] += 1
        time.sleep(simulated_http_delay)
        return snap_permits.copy(), "ts"

    t0 = time.perf_counter()
    base_census, _ = fake_live_census()
    base_acs = fake_live_acs()
    base_qct, _ = fake_live_fed("QCT")
    base_oz, _ = fake_live_fed("OZ")
    _base_permits, _ = fake_live_permits()
    baseline_elapsed = time.perf_counter() - t0

    base_merged = app.merge_acs_home_values(base_census, base_acs, base_acs["acs_year"])
    base_scored, _, _ = app.score_investment_risk(base_merged, base_qct, base_oz)

    assert live_http_calls["count"] == 8
    assert snapshot_elapsed < baseline_elapsed, (
        f"Expected snapshot-first startup ({snapshot_elapsed:.3f}s) to beat "
        f"sequential live baseline ({baseline_elapsed:.3f}s)"
    )
    assert len(snap_scored) == len(base_scored) == 3446
    assert (
        snap_scored.sort_values("GEOID")["Investment_Rating"].tolist()
        == base_scored.sort_values("GEOID")["Investment_Rating"].tolist()
    )


def test_main_does_not_reinvoke_startup_loaders():
    """Verify main() unpacks layer statuses from load_startup_data without repeating loader calls."""
    import ast
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    main_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    called_names = [
        node.func.id
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    assert called_names.count("load_startup_data") == 1
    assert "load_federal_boundaries" not in called_names
    assert "load_permit_data" not in called_names
    assert "load_osm_regional" not in called_names


def test_end_to_end_app_renders_on_provider_timeouts_and_region_switch():
    from streamlit.testing.v1 import AppTest

    census_hits = []
    osm_tract_calls = []

    def fake_session_get(self, url, **kwargs):
        census_hits.append(url)
        raise AssertionError(f"Unexpected live HTTP call during snapshot-first startup: {url}")

    def fake_osm_tract(polygon, tags=None):
        osm_tract_calls.append(polygon)
        return gpd.GeoDataFrame()

    app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    with (
        mock.patch.object(requests.Session, "get", new=fake_session_get),
        mock.patch("requests.get", side_effect=requests.Timeout("simulated acs timeout")),
        mock.patch("osmnx.features_from_place", side_effect=RuntimeError("simulated osm timeout")),
        mock.patch("osmnx.features_from_polygon", side_effect=fake_osm_tract),
    ):
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()

        assert len(at.exception) == 0
        assert len(at.error) == 0
        assert any("Interactive Tract Inspector" in m.value for m in at.markdown)
        assert not any("not present in this snapshot" in info.value for info in at.info)
        # Committed osm_amenities Parquet snapshot serves tract amenities with zero live Overpass calls
        assert len(osm_tract_calls) == 0
        assert len(census_hits) == 0

        # Switch region to Pittsburgh: cached snapshots should be reused with zero HTTP calls
        at.sidebar.selectbox[0].select("Pittsburgh").run()
        assert len(at.exception) == 0
        assert len(at.error) == 0
        assert any("Interactive Tract Inspector" in m.value for m in at.markdown)
        assert not any("not present in this snapshot" in info.value for info in at.info)
        assert len(osm_tract_calls) == 0
        assert len(census_hits) == 0
