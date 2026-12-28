import ast
import gzip
import io
import os
import tempfile
import time
import types
import zipfile
from unittest import mock

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import Polygon


def _load_app_functions():
    """Load non-UI definitions (imports, constants, loader functions) from app.py."""
    app_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "app.py")
    with open(app_path, "r", encoding="utf-8") as f:
        source = f.read()

    tree = ast.parse(source, filename=app_path)
    allowed_assigns = {
        "STARTUP_MAX_WORKERS",
        "CENSUS_MAX_WORKERS",
        "_HTTP_SESSION",
        "_HTTP_SESSION_LOCK",
        "osm_tags",
        "REGIONS",
    }
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef)):
            selected_nodes.append(node)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in allowed_assigns for t in targets):
                selected_nodes.append(node)

    module_ast = ast.Module(body=selected_nodes, type_ignores=[])
    ast.fix_missing_locations(module_ast)
    mod = types.ModuleType("app_loaders")
    exec(compile(module_ast, app_path, "exec"), mod.__dict__)
    return mod


@pytest.fixture
def app_mod():
    mod = _load_app_functions()
    yield mod
    mod.close_http_session()


def _make_sample_census_payloads():
    """Build in-memory gzipped CSVs and a zipped shapefile matching Census schemas."""
    xwalk_csv = "tabblk2020,trct\n420030103001000,42003010300\n420030103001001,42003010300\n420030201001000,42003020100\n"
    wac_21_csv = "w_geocode,C000,CE03\n420030103001000,100,40\n420030103001001,50,20\n420030201001000,200,80\n"
    wac_16_csv = "w_geocode,C000,CE03\n420030103001000,80,30\n420030103001001,40,10\n420030201001000,250,90\n"

    xwalk_gz = gzip.compress(xwalk_csv.encode("utf-8"))
    wac_21_gz = gzip.compress(wac_21_csv.encode("utf-8"))
    wac_16_gz = gzip.compress(wac_16_csv.encode("utf-8"))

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
        shp_path = os.path.join(tmpdir, "tl_2021_42_tract.shp")
        gdf.to_file(shp_path)
        with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for fname in os.listdir(tmpdir):
                zf.write(os.path.join(tmpdir, fname), arcname=fname)
    return {
        "pa_xwalk.csv.gz": xwalk_gz,
        "pa_wac_S000_JT00_2021.csv.gz": wac_21_gz,
        "pa_wac_S000_JT00_2016.csv.gz": wac_16_gz,
        "tl_2021_42_tract.zip": zip_buf.getvalue(),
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


def test_startup_loaders_run_concurrently_for_pittsburgh(app_mod):
    delay = 0.2
    sample_gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010300"]},
        geometry=[Polygon([(-80.0, 40.44), (-79.99, 40.44), (-79.99, 40.45), (-80.0, 40.45)])],
        crs="EPSG:4326",
    )

    def slow_loader(*_args, **_kwargs):
        time.sleep(delay)
        return sample_gdf.copy()

    with (
        mock.patch.object(app_mod, "load_census_data", side_effect=slow_loader) as m_census,
        mock.patch.object(app_mod, "load_federal_boundaries", side_effect=slow_loader) as m_fed,
        mock.patch.object(app_mod, "load_permit_data", side_effect=slow_loader) as m_permits,
        mock.patch.object(app_mod, "load_osm_regional", side_effect=slow_loader) as m_osm,
    ):
        t0 = time.perf_counter()
        gdf_mapped, gdf_qct, gdf_oz, gdf_permits, gdf_infra = app_mod.load_startup_data(
            "Pittsburgh", "Allegheny County, Pennsylvania, USA"
        )
        elapsed = time.perf_counter() - t0

    assert elapsed < delay * 2.5, f"Expected concurrent execution (~{delay}s), got {elapsed:.3f}s"
    assert m_census.call_count == 1
    assert m_fed.call_count == 2
    assert m_permits.call_count == 1
    assert m_osm.call_count == 1
    for gdf in (gdf_mapped, gdf_qct, gdf_oz, gdf_permits, gdf_infra):
        assert len(gdf) == 1


def test_startup_skips_permits_outside_pittsburgh(app_mod):
    sample_gdf = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[None], crs="EPSG:4326")
    with (
        mock.patch.object(app_mod, "load_census_data", return_value=sample_gdf),
        mock.patch.object(app_mod, "load_federal_boundaries", return_value=sample_gdf),
        mock.patch.object(app_mod, "load_permit_data") as m_permits,
        mock.patch.object(app_mod, "load_osm_regional", return_value=gpd.GeoDataFrame()) as m_osm,
    ):
        _, _, _, gdf_permits, gdf_infra = app_mod.load_startup_data("Statewide View", None)

    m_permits.assert_not_called()
    m_osm.assert_called_once_with(None)
    assert gdf_permits.empty
    assert gdf_infra.empty


def test_startup_isolates_non_core_provider_failures(app_mod):
    sample_census = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[None], crs="EPSG:4326")
    with (
        mock.patch.object(app_mod, "load_census_data", return_value=sample_census),
        mock.patch.object(app_mod, "load_federal_boundaries", side_effect=requests.Timeout("arcgis timeout")),
        mock.patch.object(app_mod, "load_permit_data", side_effect=requests.Timeout("wprdc timeout")),
        mock.patch.object(app_mod, "load_osm_regional", side_effect=RuntimeError("osm timeout")),
    ):
        gdf_mapped, gdf_qct, gdf_oz, gdf_permits, gdf_infra = app_mod.load_startup_data(
            "Pittsburgh", "Allegheny County, Pennsylvania, USA"
        )

    assert len(gdf_mapped) == 1
    assert gdf_qct.empty
    assert gdf_oz.empty
    assert gdf_permits.empty
    assert gdf_infra.empty


def test_startup_propagates_core_census_failure(app_mod):
    with (
        mock.patch.object(app_mod, "load_census_data", side_effect=RuntimeError("census down")),
        mock.patch.object(app_mod, "load_federal_boundaries", return_value=gpd.GeoDataFrame()),
        mock.patch.object(app_mod, "load_osm_regional", return_value=gpd.GeoDataFrame()),
    ):
        with pytest.raises(RuntimeError, match="census down"):
            app_mod.load_startup_data("Statewide View", None)


def test_census_data_downloads_concurrently_and_preserves_schema(app_mod):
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

    app_mod.load_census_data.clear()
    with mock.patch.object(app_mod, "get_http_session", return_value=fake_session):
        t0 = time.perf_counter()
        gdf_mapped = app_mod.load_census_data()
        elapsed = time.perf_counter() - t0

    assert elapsed < delay * 2.5, f"Expected 4 concurrent Census downloads (~{delay}s), got {elapsed:.3f}s"
    assert len(responses) == 4
    assert all(r.closed for r in responses)

    expected_cols = {"GEOID", "geometry", "C000_21", "job_growth", "high_wage_growth", "baseline_home_value"}
    assert expected_cols.issubset(set(gdf_mapped.columns))

    row1 = gdf_mapped.loc[gdf_mapped["GEOID"] == "42003010300"].iloc[0]
    assert row1["C000_21"] == 150
    assert row1["job_growth"] == 30  # 150 - 120
    assert row1["high_wage_growth"] == 20  # 60 - 40
    assert row1["baseline_home_value"] == 180000 + (20 * 1200) + (150 * 45)

    row2 = gdf_mapped.loc[gdf_mapped["GEOID"] == "42003020100"].iloc[0]
    assert row2["C000_21"] == 200
    assert row2["job_growth"] == -50
    assert row2["high_wage_growth"] == -10

    row3 = gdf_mapped.loc[gdf_mapped["GEOID"] == "42003030100"].iloc[0]
    assert row3["C000_21"] == 0
    assert row3["job_growth"] == 0
    assert row3["high_wage_growth"] == 0
    assert row3["baseline_home_value"] == 180000


def test_federal_boundaries_reuses_pooled_session_and_closes_responses(app_mod):
    page1_features = [
        {
            "type": "Feature",
            "properties": {"GEOID": f"42003{i:06d}", "TRACT": f"{i:06d}", "NAME": f"Tract {i}"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-80.0, 40.44], [-79.99, 40.44], [-79.99, 40.45], [-80.0, 40.45], [-80.0, 40.44]]],
            },
        }
        for i in range(1000)
    ]
    page2_features = [
        {
            "type": "Feature",
            "properties": {"GEOID": "42003999999", "TRACT": "999999", "NAME": "Tract Last"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-80.0, 40.44], [-79.99, 40.44], [-79.99, 40.45], [-80.0, 40.45], [-80.0, 40.44]]],
            },
        }
    ]

    resp1 = _FakeResponse(json_data={"features": page1_features})
    resp2 = _FakeResponse(json_data={"features": page2_features})
    fake_session = mock.Mock()
    fake_session.get.side_effect = [resp1, resp2]

    app_mod.load_federal_boundaries.clear()
    with mock.patch.object(app_mod, "get_http_session", return_value=fake_session):
        gdf_qct = app_mod.load_federal_boundaries("QCT")

    assert len(gdf_qct) == 1001
    assert (gdf_qct["Designation"] == "HUD Distressed Area (QCT)").all()
    assert fake_session.get.call_count == 2
    assert fake_session.get.call_args_list[0].kwargs["timeout"] == 15
    assert fake_session.get.call_args_list[0].kwargs["params"]["resultOffset"] == 0
    assert fake_session.get.call_args_list[1].kwargs["params"]["resultOffset"] == 1000
    assert resp1.closed and resp2.closed


def test_permit_data_reuses_pooled_session_and_handles_timeout(app_mod):
    resp = _FakeResponse(
        json_data={
            "result": {
                "records": [
                    {"estimated_cost": "250000", "latitude": 40.4406, "longitude": -79.9959},
                    {"estimated_cost": "0", "latitude": 40.4410, "longitude": -79.9950},
                ]
            }
        }
    )
    fake_session = mock.Mock()
    fake_session.get.return_value = resp

    app_mod.load_permit_data.clear()
    with mock.patch.object(app_mod, "get_http_session", return_value=fake_session):
        gdf_permits = app_mod.load_permit_data()

    assert len(gdf_permits) == 1
    assert gdf_permits.iloc[0]["cost"] == 250000
    assert fake_session.get.call_args.kwargs["timeout"] == 10
    assert resp.closed

    # Timeout returns empty GeoDataFrame without raising
    app_mod.load_permit_data.clear()
    fake_session.get.side_effect = requests.Timeout("wprdc timeout")
    with mock.patch.object(app_mod, "get_http_session", return_value=fake_session):
        gdf_timeout = app_mod.load_permit_data()
    assert gdf_timeout.empty


def test_http_session_is_singleton_and_closable(app_mod):
    s1 = app_mod.get_http_session()
    s2 = app_mod.get_http_session()
    assert s1 is s2
    assert s1.headers["User-Agent"] == "Mozilla/5.0"
    app_mod.close_http_session()
    s3 = app_mod.get_http_session()
    assert s3 is not s1


def test_per_loader_caching_across_region_changes(app_mod):
    app_mod.load_federal_boundaries.clear()
    app_mod.load_permit_data.clear()

    qct_resp = _FakeResponse(
        json_data={
            "features": [
                {
                    "type": "Feature",
                    "properties": {"GEOID": "42003010300", "TRACT": "010300", "NAME": "Tract"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[[-80.0, 40.44], [-79.99, 40.44], [-79.99, 40.45], [-80.0, 40.45], [-80.0, 40.44]]],
                    },
                }
            ]
        }
    )
    fake_session = mock.Mock()
    fake_session.get.return_value = qct_resp

    with mock.patch.object(app_mod, "get_http_session", return_value=fake_session):
        first = app_mod.load_federal_boundaries("QCT")
        second = app_mod.load_federal_boundaries("QCT")

    assert len(first) == 1
    assert len(second) == 1
    assert fake_session.get.call_count == 1


def test_end_to_end_app_renders_on_provider_timeouts_and_region_switch():
    from streamlit.testing.v1 import AppTest

    payloads = _make_sample_census_payloads()
    census_hits = []
    osm_tract_calls = []

    def fake_get(self, url, **kwargs):
        for suffix, data in payloads.items():
            if url.endswith(suffix):
                census_hits.append(suffix)
                return _FakeResponse(content=data)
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
        mock.patch.object(requests.Session, "get", new=fake_get),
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

