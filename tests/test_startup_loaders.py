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


def test_startup_loaders_run_concurrently_for_pittsburgh():
    delay = 0.2
    config = app.build_data_config()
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


def test_startup_skips_permits_outside_pittsburgh():
    config = app.build_data_config()
    sample_gdf = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[None], crs="EPSG:4326")
    with (
        mock.patch.object(app, "load_census_data", return_value=(sample_gdf, "ts")),
        mock.patch.object(app, "load_acs_home_values", return_value=_sample_acs_result()),
        mock.patch.object(app, "load_federal_boundaries", return_value=(sample_gdf, "ts")),
        mock.patch.object(app, "load_permit_data") as m_permits,
        mock.patch.object(app, "load_osm_regional", return_value=gpd.GeoDataFrame()) as m_osm,
    ):
        _, _, _, _, gdf_permits, gdf_infra, timestamps = app.load_startup_data(
            "Statewide View", None, config
        )

    m_permits.assert_not_called()
    m_osm.assert_called_once_with(None)
    assert gdf_permits.empty
    assert gdf_infra.empty
    assert "permits" not in timestamps


def test_startup_isolates_non_core_provider_failures():
    config = app.build_data_config()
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
        )

    assert len(gdf_base) == 1
    assert acs_result["status"] == "fallback"
    assert acs_result["data"].empty
    assert gdf_qct.empty
    assert gdf_oz.empty
    assert gdf_permits.empty
    assert gdf_infra.empty


def test_startup_propagates_core_census_failure():
    config = app.build_data_config()
    with (
        mock.patch.object(app, "load_census_data", side_effect=RuntimeError("census down")),
        mock.patch.object(app, "load_acs_home_values", return_value=_sample_acs_result()),
        mock.patch.object(app, "load_federal_boundaries", return_value=(gpd.GeoDataFrame(), "ts")),
        mock.patch.object(app, "load_osm_regional", return_value=gpd.GeoDataFrame()),
    ):
        with pytest.raises(RuntimeError, match="census down"):
            app.load_startup_data("Statewide View", None, config)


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
    app.load_permit_data.clear()

    with mock.patch.object(
        app.gpd, "read_parquet", wraps=app.gpd.read_parquet
    ) as mock_read_parquet:
    real_read_parquet = app.gpd.read_parquet
    with mock.patch.object(app.gpd, "read_parquet", wraps=real_read_parquet) as mock_read:
        first = app.load_federal_boundaries("QCT", config["qct_service_url"])
        second = app.load_federal_boundaries("QCT", config["qct_service_url"])

    assert first["status"] == "ok"
    assert second["status"] == "ok"
    assert len(first["data"]) == len(second["data"])
    assert len(first["data"]) > 0
    assert mock_read_parquet.call_count == 1
    assert not first["data"].empty
    assert len(first["data"]) == len(second["data"])
    assert mock_read.call_count == 1


def test_end_to_end_app_renders_on_provider_timeouts_and_region_switch():
    from streamlit.testing.v1 import AppTest

    payloads = _make_sample_census_payloads()
    census_hits = []
    osm_tract_calls = []

    def fake_session_get(self, url, **kwargs):
        for suffix, data in payloads.items():
            if url.endswith(suffix):
                census_hits.append(suffix)
                return _FakeResponse(content=data)
        if "api.census.gov" in url:
            raise requests.Timeout("simulated acs timeout")
        if "arcgis.com" in url:
            raise requests.Timeout("simulated arcgis timeout")
        if "wprdc.org" in url:
            raise requests.Timeout("simulated wprdc timeout")
        raise AssertionError(f"Unexpected URL: {url}")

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
        assert len(osm_tract_calls) == 1
        assert len(census_hits) == 4

        # Switch region to Pittsburgh: Census cache should be reused (no extra Census downloads)
        at.sidebar.selectbox[0].select("Pittsburgh").run()
        assert len(at.exception) == 0
        assert len(at.error) == 0
        assert any("Interactive Tract Inspector" in m.value for m in at.markdown)
        assert len(census_hits) == 4
