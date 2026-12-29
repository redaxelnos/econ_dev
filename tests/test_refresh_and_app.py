from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from unittest import mock

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import refresh_data  # noqa: E402

DATA_DIR = REPO_ROOT / "data"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
APP_PATH = REPO_ROOT / "app.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "refresh_data.yml"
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


def test_validate_tracts_snapshot_rejects_negative_acs():
    gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010301"],
            "baseline_jobs": [100],
            "start_jobs": [80],
            "baseline_high_wage_jobs": [40],
            "job_growth": [20],
            "high_wage_growth": [10],
            "median_home_value": [-666666666.0],
            "geometry": [_sample_poly()],
        },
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
    expected_keys = {"lodes8", "tiger_tracts", "acs_b25077", "hud_qct", "opportunity_zones"}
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


def test_app_contracts_no_synthetic_formula_and_bounded_live_caches():
    src = APP_PATH.read_text(encoding="utf-8")
    assert "np.random.seed(42)" not in src
    assert "baseline_home_value" not in src
    assert "pa_wac_S000_JT00_2021" not in src
    assert "tl_2021_42_tract.zip" not in src
    assert "Qualified_Census_Tracts_2025" not in src
    assert "Unavailable (ACS Suppressed)" in src
    assert "Data Sources & I-O Methodology Disclosures" in src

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
