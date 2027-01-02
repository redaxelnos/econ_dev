from __future__ import annotations

import ast
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import refresh_data  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
APP_PATH = REPO_ROOT / "app.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "data-refresh.yml"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"


def _sample_poly() -> Polygon:
    return Polygon([(-80.0, 40.4), (-79.9, 40.4), (-79.9, 40.5), (-80.0, 40.5)])


def test_clean_acs_home_values_handles_suppressions():
    raw = pd.Series(["250000", "-666666666", "-999999999", "-", "**", None, "0", "412500"])
    cleaned = refresh_data.clean_acs_home_values(raw)
    assert cleaned.iloc[0] == 250000.0
    assert pd.isna(cleaned.iloc[1])
    assert pd.isna(cleaned.iloc[2])
    assert pd.isna(cleaned.iloc[3])
    assert pd.isna(cleaned.iloc[4])
    assert pd.isna(cleaned.iloc[5])
    assert pd.isna(cleaned.iloc[6])
    assert cleaned.iloc[7] == 412500.0


def test_validate_geodataframe_rejects_non_pa_geoid():
    gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010301", "36061000100"], "geometry": [_sample_poly(), _sample_poly()]},
        crs="EPSG:4326",
    )
    with pytest.raises(refresh_data.ValidationError, match="without PA prefix '42'"):
        refresh_data.validate_geodataframe(gdf, "test_layer", ["GEOID", "geometry"])


def test_validate_geodataframe_rejects_empty_and_missing_columns():
    empty_gdf = gpd.GeoDataFrame({"GEOID": [], "geometry": []}, crs="EPSG:4326")
    with pytest.raises(refresh_data.ValidationError, match="empty"):
        refresh_data.validate_geodataframe(empty_gdf, "empty_layer", ["GEOID", "geometry"])

    missing_col_gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010301"], "geometry": [_sample_poly()]}, crs="EPSG:4326"
    )
    with pytest.raises(refresh_data.ValidationError, match="missing required columns"):
        refresh_data.validate_geodataframe(
            missing_col_gdf, "bad_schema", ["GEOID", "TRACT", "geometry"]
        )


def _valid_tracts_row(**overrides) -> dict[str, list]:
    base: dict[str, list] = {
        "GEOID": ["42003010301"],
        "baseline_jobs": [100],
        "start_jobs": [80],
        "baseline_high_wage_jobs": [40],
        "job_growth": [20],
        "high_wage_growth": [10],
        "median_home_value": [240000.0],
        "median_household_income": [72000.0],
        "total_population": [3100.0],
        "geometry": [_sample_poly()],
    }
    for col in refresh_data.EXPANDED_PROFILE_COLUMNS:
        base[col] = [10]
        base[f"{col}_change"] = [2]
    base.update(overrides)
    return base


def test_validate_tracts_snapshot_rejects_negative_acs():
    gdf = gpd.GeoDataFrame(
        _valid_tracts_row(median_home_value=[-666666666.0]),
        crs="EPSG:4326",
    )
    with pytest.raises(refresh_data.ValidationError, match="non-positive"):
        refresh_data.validate_tracts_snapshot(gdf)


def test_refresh_failure_preserves_existing_snapshots(tmp_path: Path):
    existing_manifest = tmp_path / "data_manifest.json"
    existing_parquet = tmp_path / "pa_tracts_lodes8_acs_existing.parquet"
    existing_manifest.write_text('{"snapshot_id": "existing"}\n', encoding="utf-8")
    existing_parquet.write_bytes(b"existing-parquet-bytes")

    with mock.patch.object(
        refresh_data,
        "discover_latest_lodes_years",
        side_effect=RuntimeError("Simulated upstream outage"),
    ):
        exit_code = refresh_data.main(["--output-dir", str(tmp_path)])

    assert exit_code == 1
    assert json.loads(existing_manifest.read_text(encoding="utf-8")) == {"snapshot_id": "existing"}
    assert existing_parquet.read_bytes() == b"existing-parquet-bytes"


def test_generated_manifest_and_parquet_snapshots_valid():
    assert MANIFEST_PATH.exists(), "data/data_manifest.json must exist"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    assert manifest["snapshot_id"]
    assert manifest["refreshed_at_utc"].endswith("Z")
    datasets = manifest["datasets"]
    expected_keys = {
        "lodes8",
        "tiger_tracts",
        "acs_b25077",
        "hud_qct",
        "opportunity_zones",
        "wprdc_permits",
        "osm_amenities",
    }
    assert expected_keys.issubset(set(datasets.keys()))

    for key in expected_keys:
        meta = datasets[key]
        for field in (
            "vintage",
            "source_agency",
            "upstream_endpoint",
            "record_count",
            "refreshed_at_utc",
            "file",
        ):
            assert meta.get(field), f"{key} missing {field}"
        assert meta["record_count"] > 0
        assert (DATA_DIR / meta["file"]).exists(), f"Missing snapshot file for {key}"

    gdf_tracts = gpd.read_parquet(DATA_DIR / datasets["tiger_tracts"]["file"])
    refresh_data.validate_tracts_snapshot(gdf_tracts)
    assert gdf_tracts["median_home_value"].notna().sum() > 3000
    assert gdf_tracts["median_home_value"].isna().sum() > 0  # suppressed tracts preserved as NaN

    gdf_qct = gpd.read_parquet(DATA_DIR / datasets["hud_qct"]["file"])
    refresh_data.validate_geodataframe(
        gdf_qct, "hud_qct", ["GEOID", "TRACT", "NAME", "Designation", "geometry"]
    )

    gdf_oz = gpd.read_parquet(DATA_DIR / datasets["opportunity_zones"]["file"])
    refresh_data.validate_geodataframe(
        gdf_oz, "opportunity_zones", ["GEOID", "TRACT", "STATE_NAME", "Designation", "geometry"]
    )

    gdf_permits = gpd.read_parquet(DATA_DIR / datasets["wprdc_permits"]["file"])
    refresh_data.validate_permits_snapshot(gdf_permits)

    gdf_osm = gpd.read_parquet(DATA_DIR / datasets["osm_amenities"]["file"])
    refresh_data.validate_osm_snapshot(gdf_osm)


def test_app_contracts_no_synthetic_formula_and_bounded_live_caches():
    src = APP_PATH.read_text(encoding="utf-8")
    assert "np.random.seed(42)" not in src
    assert "pa_wac_S000_JT00_2021" not in src
    assert "tl_2021_42_tract.zip" not in src
    assert "Data Sources and Assumptions" in src

    tree = ast.parse(src)
    live_loaders = {"load_permit_data", "load_osm_regional", "load_osm_tract"}
    found_ttl = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in live_loaders:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    for kw in dec.keywords:
                        if kw.arg == "ttl" and isinstance(kw.value, ast.Constant):
                            found_ttl[node.name] = kw.value.value
    assert found_ttl == {
        "load_permit_data": 86400,
        "load_osm_regional": 86400,
        "load_osm_tract": 86400,
    }


def test_requirements_and_workflow_configured():
    reqs = [
        line.strip().lower() for line in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines()
    ]
    assert any(r.startswith("pyarrow") for r in reqs)

    wf = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "cron:" in wf
    assert "workflow_dispatch:" in wf
    assert "scripts/refresh_data.py" in wf
    assert "secrets.CENSUS_API_KEY" in wf


def test_data_refresh_workflow_uses_github_app_token():
    import re

    import yaml

    parsed_wf = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    job = parsed_wf["jobs"]["refresh-datasets"]
    assert job["permissions"] == {"contents": "read"}

    steps = job["steps"]
    token_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("actions/create-github-app-token@")
    )
    pr_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("peter-evans/create-pull-request@")
    )
    assert token_idx < pr_idx

    sha_pattern = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")
    token_step = steps[token_idx]
    pr_step = steps[pr_idx]
    assert sha_pattern.match(token_step["uses"])
    assert token_step["id"] == "app-token"
    assert token_step["with"]["client-id"] == "${{ vars.DATA_REFRESH_APP_ID }}"
    assert token_step["with"]["private-key"] == "${{ secrets.DATA_REFRESH_APP_PRIVATE_KEY }}"
    assert token_step["with"]["permission-contents"] == "write"
    assert token_step["with"]["permission-pull-requests"] == "write"

    assert pr_step["uses"] == (
        "peter-evans/create-pull-request@e5b5aa8e18f676760a46ca8f5678522165749f77"
    )
    assert pr_step["with"]["token"] == "${{ steps.app-token.outputs.token }}"


def test_data_refresh_workflow_has_pr_failure_annotation_and_artifact_fallback():
    import yaml

    parsed_wf = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    steps = parsed_wf["jobs"]["refresh-datasets"]["steps"]

    pr_idx = next(
        i
        for i, step in enumerate(steps)
        if str(step.get("uses", "")).startswith("peter-evans/create-pull-request@")
    )
    assert steps[pr_idx].get("id") == "create-pr"

    trailing_steps = steps[pr_idx + 1 :]
    annotation_step = next(
        step
        for step in trailing_steps
        if "Allow GitHub Actions to create and approve pull requests" in str(step.get("run", ""))
    )
    assert "::error" in annotation_step["run"]
    assert "failure()" in str(annotation_step.get("if", ""))
    assert "steps.create-pr.outcome == 'failure'" in str(annotation_step.get("if", ""))

    upload_step = next(
        step
        for step in trailing_steps
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    )
    assert upload_step["uses"] == (
        "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    )
    assert "failure()" in str(upload_step.get("if", ""))
    assert upload_step["with"]["retention-days"] == 7
    assert upload_step["with"]["path"] == "data/"


def test_redact_secrets_masks_raw_encoded_and_query_keys():
    raw_key = "TEST_KEY_a&b+c/d=e f"
    msg = (
        "500 Server Error for url: "
        "https://api.census.gov/data/2023/acs/acs5"
        "?get=B25077_001E&key=TEST_KEY_a%26b%2Bc%2Fd%3De+f&other=1 "
        f"(raw={raw_key})"
    )
    redacted = refresh_data.redact_secrets(msg, api_key=raw_key)
    assert raw_key not in redacted
    assert "TEST_KEY_a%26b%2Bc%2Fd%3De+f" not in redacted
    assert "[REDACTED]" in redacted
    assert "other=1" in redacted

    query_only = refresh_data.redact_secrets(
        "Failed for https://api.census.gov/data/2023/acs/acs5?get=B25077_001E&key=INERT_SECRET_999"
    )
    assert "INERT_SECRET_999" not in query_only
    assert "&key=[REDACTED]" in query_only


def test_fetch_acs_b25077_redacts_api_key_on_http_500_and_connection_error():
    marker = "TEST_MARKER_CENSUS_KEY_001&special=1"

    http_resp = requests.Response()
    http_resp.status_code = 500
    http_resp.url = (
        f"{refresh_data.ACS_API_BASE_URL}/2023/acs/acs5"
        f"?get=B25077_001E&for=tract%3A%2A&in=state%3A42&in=county%3A%2A&key={marker}"
    )

    session = mock.MagicMock(spec=requests.Session)
    session.get.return_value = http_resp

    with pytest.raises(RuntimeError) as exc_info:
        refresh_data.fetch_acs_b25077(session, 2023, "api", api_key=marker)

    assert "HTTP 500" in str(exc_info.value)
    assert marker not in str(exc_info.value)
    assert "key=" not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__suppress_context__ is True

    _, kwargs = session.get.call_args
    assert "params" in kwargs
    assert ("key", marker) in kwargs["params"]

    session_conn = mock.MagicMock(spec=requests.Session)
    session_conn.get.side_effect = requests.ConnectionError(
        f"Connection refused for https://api.census.gov/data/2023/acs/acs5?key={marker}"
    )

    with pytest.raises(RuntimeError) as conn_exc_info:
        refresh_data.fetch_acs_b25077(session_conn, 2023, "api", api_key=marker)

    assert "ConnectionError" in str(conn_exc_info.value)
    assert marker not in str(conn_exc_info.value)
    assert "key=" not in str(conn_exc_info.value)
    assert conn_exc_info.value.__cause__ is None
    assert conn_exc_info.value.__suppress_context__ is True


def test_discover_latest_acs_year_uses_params_and_falls_back_to_summary_file():
    marker = "TEST_MARKER_DISCOVER_KEY"
    session = mock.MagicMock(spec=requests.Session)
    session.get.side_effect = requests.ConnectionError(f"Failed with key={marker}")
    head_resp = mock.MagicMock()
    head_resp.status_code = 200
    session.head.return_value = head_resp

    year, mode = refresh_data.discover_latest_acs_year(
        session, api_key=marker, max_year=2023, min_year=2023
    )
    assert (year, mode) == (2023, "summary_file")
    call_args, call_kwargs = session.get.call_args
    assert marker not in call_args[0]
    assert ("key", marker) in call_kwargs["params"]


def test_main_redacts_census_api_key_in_stderr_on_http_500_and_connection_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    marker = "TEST_MARKER_MAIN_CENSUS_KEY_001"
    monkeypatch.setenv("CENSUS_API_KEY", marker)

    class _FailHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"upstream failure")

        def log_message(self, _fmt, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _FailHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.setattr(refresh_data, "ACS_API_BASE_URL", f"http://127.0.0.1:{port}")
        with (
            mock.patch.object(
                refresh_data, "discover_latest_lodes_years", return_value=(2018, 2023)
            ),
            mock.patch.object(refresh_data, "discover_latest_tiger_year", return_value=2023),
            mock.patch.object(refresh_data, "discover_latest_acs_year", return_value=(2023, "api")),
            mock.patch.object(
                refresh_data,
                "fetch_lodes8",
                return_value=(pd.DataFrame({"GEOID": ["42003010301"]}), "lodes"),
            ),
            mock.patch.object(
                refresh_data,
                "fetch_tiger_tracts",
                return_value=(
                    gpd.GeoDataFrame(
                        {"GEOID": ["42003010301"], "geometry": [_sample_poly()]},
                        crs="EPSG:4326",
                    ),
                    "tiger",
                ),
            ),
        ):
            exit_code = refresh_data.main(["--output-dir", str(tmp_path)])
    finally:
        server.shutdown()
        server.server_close()

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "HTTP 500" in captured.err
    assert marker not in captured.err
    assert "key=" not in captured.err

    # Also verify defense-in-depth redaction in main() for unexpected raw exceptions
    raw_exc = requests.ConnectionError(
        f"Failed connecting to https://api.census.gov/data/2023/acs/acs5?get=B25077_001E&key={marker}"
    )
    with mock.patch.object(refresh_data, "build_and_write_snapshots", side_effect=raw_exc):
        exit_code_conn = refresh_data.main(["--output-dir", str(tmp_path)])

    captured_conn = capsys.readouterr()
    assert exit_code_conn == 1
    assert marker not in captured_conn.err
    assert "&key=[REDACTED]" in captured_conn.err


def test_fetch_acs_b25077_api_and_summary_file_parse_income_and_population():
    # API mode
    api_resp = mock.MagicMock()
    api_resp.raise_for_status.return_value = None
    api_resp.json.return_value = [
        ["B25077_001E", "B19013_001E", "B01003_001E", "state", "county", "tract"],
        ["265000", "71500", "4120", "42", "003", "010300"],
        ["-666666666", "-666666666", "0", "42", "003", "980000"],
        ["190000", "-", "-999999999", "42", "003", "010400"],
    ]
    api_session = mock.MagicMock(spec=requests.Session)
    api_session.get.return_value = api_resp

    df_api, endpoint_api = refresh_data.fetch_acs_b25077(api_session, 2024, "api")
    assert "B19013_001E" in endpoint_api
    assert "B01003_001E" in endpoint_api
    r0 = df_api[df_api["GEOID"] == "42003010300"].iloc[0]
    r1 = df_api[df_api["GEOID"] == "42003980000"].iloc[0]
    r2 = df_api[df_api["GEOID"] == "42003010400"].iloc[0]
    assert r0["median_home_value"] == 265000.0
    assert r0["median_household_income"] == 71500.0
    assert r0["total_population"] == 4120.0
    assert pd.isna(r1["median_home_value"])
    assert pd.isna(r1["median_household_income"])
    assert r1["total_population"] == 0.0
    assert r2["median_home_value"] == 190000.0
    assert pd.isna(r2["median_household_income"])
    assert pd.isna(r2["total_population"])

    # Summary file mode
    b25077_text = (
        "GEO_ID|B25077_E001\n1400000US42003010300|265000\n1400000US42003980000|-666666666\n"
    )
    b19013_text = (
        "GEO_ID|B19013_E001\n1400000US42003010300|71500\n1400000US42003980000|-666666666\n"
    )
    b01003_text = "GEO_ID|B01003_E001\n1400000US42003010300|4120\n1400000US42003980000|0\n"

    def _fake_sf_get(url, timeout=None):
        resp = mock.MagicMock()
        resp.raise_for_status.return_value = None
        if "b25077" in url:
            resp.text = b25077_text
        elif "b19013" in url:
            resp.text = b19013_text
        elif "b01003" in url:
            resp.text = b01003_text
        else:
            raise AssertionError(f"Unexpected summary file URL: {url}")
        return resp

    sf_session = mock.MagicMock(spec=requests.Session)
    sf_session.get.side_effect = _fake_sf_get
    df_sf, _ = refresh_data.fetch_acs_b25077(sf_session, 2024, "summary_file")
    sf0 = df_sf[df_sf["GEOID"] == "42003010300"].iloc[0]
    sf1 = df_sf[df_sf["GEOID"] == "42003980000"].iloc[0]
    assert sf0["median_home_value"] == 265000.0
    assert sf0["median_household_income"] == 71500.0
    assert sf0["total_population"] == 4120.0
    assert pd.isna(sf1["median_household_income"])
    assert sf1["total_population"] == 0.0


def test_fetch_lodes8_aggregates_expanded_naics_and_workforce_columns():
    xwalk_df = pd.DataFrame(
        {
            "tabblk2020": ["420030103001000", "420030103001001"],
            "trct": ["42003010300", "42003010300"],
        }
    )
    end_wac = pd.DataFrame(
        {
            "w_geocode": ["420030103001000", "420030103001001"],
            "C000": [100, 50],
            "CE01": [20, 10],
            "CE02": [30, 20],
            "CE03": [50, 20],
            "CA01": [25, 10],
            "CA02": [55, 25],
            "CA03": [20, 15],
            "CD01": [5, 5],
            "CD02": [20, 10],
            "CD03": [25, 10],
            "CD04": [50, 25],
            "CNS05": [40, 10],
            "CNS16": [60, 40],
        }
    )
    start_wac = pd.DataFrame(
        {
            "w_geocode": ["420030103001000"],
            "C000": [110],
            "CE01": [25],
            "CE02": [35],
            "CE03": [50],
            "CA01": [30],
            "CA02": [60],
            "CA03": [20],
            "CD01": [10],
            "CD02": [20],
            "CD03": [30],
            "CD04": [50],
            "CNS05": [60],
            "CNS16": [50],
        }
    )

    def _fake_read_csv(url, **kwargs):
        if "xwalk" in str(url):
            return xwalk_df
        if "2024" in str(url):
            return [end_wac]
        if "2019" in str(url):
            return [start_wac]
        raise AssertionError(f"Unexpected URL: {url}")

    with mock.patch.object(refresh_data.pd, "read_csv", side_effect=_fake_read_csv):
        df_jobs, _ = refresh_data.fetch_lodes8(2019, 2024)

    row = df_jobs.loc[df_jobs["GEOID"] == "42003010300"].iloc[0]
    assert row["baseline_jobs"] == 150
    assert row["job_growth"] == 40
    assert row["high_wage_growth"] == 20
    assert row["CNS16"] == 100
    assert row["CNS16_change"] == 50
    assert row["CNS05"] == 50
    assert row["CNS05_change"] == -10
    assert row["CE01"] == 30
    assert row["CE02"] == 50
    assert row["CE03"] == 70
    assert row["CD04"] == 75
    assert row["CNS01"] == 0


def test_discover_latest_acs_year_requires_all_summary_tables():
    session = mock.MagicMock(spec=requests.Session)

    def _head_side_effect(url: str, **_kwargs):
        resp = mock.MagicMock()
        # Simulate 2025 having b25077 available (200) but b19013/b01003 unauthorized (401),
        # while 2024 has all three tables available.
        if "2025" in url and "b25077" not in url:
            resp.status_code = 401
        else:
            resp.status_code = 200
        return resp

    session.head.side_effect = _head_side_effect
    year, mode = refresh_data.discover_latest_acs_year(
        session, api_key=None, max_year=2025, min_year=2024
    )
    assert (year, mode) == (2024, "summary_file")


def test_validate_tracts_snapshot_checks_expanded_acs_and_lodes_columns():
    base = _valid_tracts_row(CNS16=[45], CE01=[20], CD04=[50])
    refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(base, crs="EPSG:4326"))

    for required_col in ("median_household_income", "total_population", "CNS16", "CNS16_change"):
        missing = dict(base)
        missing.pop(required_col)
        with pytest.raises(refresh_data.ValidationError, match="missing required columns"):
            refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(missing, crs="EPSG:4326"))

    bad_income = dict(base, median_household_income=[-666666666.0])
    with pytest.raises(refresh_data.ValidationError, match="B19013_001E"):
        refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(bad_income, crs="EPSG:4326"))

    all_nan_income = dict(base, median_household_income=[float("nan")])
    with pytest.raises(refresh_data.ValidationError, match="B19013_001E"):
        refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(all_nan_income, crs="EPSG:4326"))

    bad_pop = dict(base, total_population=[-666666666.0])
    with pytest.raises(refresh_data.ValidationError, match="B01003_001E"):
        refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(bad_pop, crs="EPSG:4326"))

    all_nan_pop = dict(base, total_population=[float("nan")])
    with pytest.raises(refresh_data.ValidationError, match="B01003_001E"):
        refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(all_nan_pop, crs="EPSG:4326"))

    bad_lodes = dict(base, CNS16=[-5])
    with pytest.raises(refresh_data.ValidationError, match="CNS16"):
        refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(bad_lodes, crs="EPSG:4326"))

    bad_change = dict(base, CNS16_change=[float("nan")])
    with pytest.raises(refresh_data.ValidationError, match="CNS16_change"):
        refresh_data.validate_tracts_snapshot(gpd.GeoDataFrame(bad_change, crs="EPSG:4326"))


def test_parse_overpass_elements_dedupes_and_filters_tags_and_bounds():
    elements = [
        {
            "type": "node",
            "id": 101,
            "lat": 40.4406,
            "lon": -79.9959,
            "tags": {"amenity": "hospital", "healthcare": "hospital"},
        },
        # Duplicate of node 101 from adjacent tile
        {
            "type": "node",
            "id": 101,
            "lat": 40.4406,
            "lon": -79.9959,
            "tags": {"amenity": "hospital"},
        },
        # Way with center coordinates and shop tag
        {
            "type": "way",
            "id": 202,
            "center": {"lat": 40.45, "lon": -79.95},
            "tags": {"shop": "supermarket"},
        },
        # Out-of-PA coordinates (NYC) should be excluded
        {
            "type": "node",
            "id": 303,
            "lat": 40.7128,
            "lon": -74.0060,
            "tags": {"amenity": "bank"},
        },
        # Unrecognized tag value should be excluded
        {
            "type": "node",
            "id": 404,
            "lat": 40.44,
            "lon": -79.99,
            "tags": {"amenity": "bench"},
        },
    ]
    gdf = refresh_data.parse_overpass_elements(elements)
    assert len(gdf) == 2
    assert list(gdf.columns) == ["amenity", "shop", "healthcare", "geometry"]
    assert set(gdf["amenity"].dropna()) == {"hospital"}
    assert set(gdf["shop"].dropna()) == {"supermarket"}
    refresh_data.validate_osm_snapshot(gdf)


def test_validate_osm_snapshot_rejects_empty_and_tagless_rows():
    empty = gpd.GeoDataFrame(
        columns=["amenity", "shop", "healthcare", "geometry"],
        geometry="geometry",
        crs="EPSG:4326",
    )
    with pytest.raises(refresh_data.ValidationError, match="empty"):
        refresh_data.validate_osm_snapshot(empty)

    tagless = gpd.GeoDataFrame(
        {"amenity": [None], "shop": [None], "healthcare": [None]},
        geometry=gpd.points_from_xy([-79.99], [40.44]),
        crs="EPSG:4326",
    )
    with pytest.raises(refresh_data.ValidationError, match="non-null amenity"):
        refresh_data.validate_osm_snapshot(tagless)


def test_fetch_pa_osm_amenities_rotates_mirrors_and_clips_to_tracts():
    gdf_tiger = gpd.GeoDataFrame(
        {"GEOID": ["42003020100"], "geometry": [_sample_poly()]},
        crs="EPSG:4326",
    )

    ok_resp = mock.MagicMock()
    ok_resp.raise_for_status.return_value = None
    ok_resp.json.return_value = {
        "elements": [
            {
                "type": "node",
                "id": 1,
                "lat": 40.45,
                "lon": -79.95,
                "tags": {"amenity": "bank"},
            },
            # Inside PA bbox, outside sample tract polygon
            {
                "type": "node",
                "id": 2,
                "lat": 41.5,
                "lon": -76.0,
                "tags": {"shop": "supermarket"},
            },
        ]
    }

    session = mock.MagicMock(spec=requests.Session)
    session.post.side_effect = [requests.ConnectionError("Primary mirror down"), ok_resp]

    gdf_osm, endpoint, vintage = refresh_data.fetch_pa_osm_amenities(
        session,
        gdf_tiger=gdf_tiger,
        endpoints=("https://mirror1.invalid/api", "https://mirror2.valid/api"),
        tiles=((39.7, -80.6, 42.3, -74.6),),
        tile_delay_seconds=0.0,
    )
    assert endpoint == "https://mirror2.valid/api"
    assert "OpenStreetMap Overpass Extract" in vintage
    assert len(gdf_osm) == 1
    assert gdf_osm.iloc[0]["GEOID"] == "42003020100"
    assert gdf_osm.iloc[0]["amenity"] == "bank"
    refresh_data.validate_osm_snapshot(gdf_osm)
