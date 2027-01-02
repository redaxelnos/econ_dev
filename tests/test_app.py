import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
from shapely.geometry import Point

import app

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_all_cache_data_decorators_have_24h_ttl():
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    cache_decorators = []

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "cache_data"
                ):
                    ttl_kw = next((kw for kw in dec.keywords if kw.arg == "ttl"), None)
                    assert ttl_kw is not None, f"@st.cache_data on {node.name} is missing ttl"
                    assert isinstance(ttl_kw.value, ast.Constant) and ttl_kw.value.value == 86400, (
                        f"@st.cache_data on {node.name} must set ttl=86400"
                    )
                    cache_decorators.append(node.name)
                elif isinstance(dec, ast.Attribute) and dec.attr == "cache_data":
                    pytest.fail(f"Bare @st.cache_data without ttl found on {node.name}")

    expected_loaders = {
        "load_census_data",
        "load_acs_home_values",
        "load_permit_data",
        "load_osm_regional",
        "load_osm_tract",
        "load_federal_boundaries",
    }
    assert expected_loaders.issubset(set(cache_decorators))


def test_unused_random_seed_removed():
    source = APP_PATH.read_text(encoding="utf-8")
    assert "np.random.seed" not in source


def test_build_data_config_defaults_and_env_overrides(monkeypatch):
    for key in [
        "LODES_BASE_URL",
        "LODES_START_YEAR",
        "LODES_END_YEAR",
        "LODES_XWALK_URL",
        "LODES_START_WAC_URL",
        "LODES_END_WAC_URL",
        "TIGER_YEAR",
        "TIGER_TRACT_URL",
        "ACS_YEAR",
        "ACS_API_URL",
        "ACS_TIMEOUT_SECONDS",
        "CENSUS_API_KEY",
        "QCT_VINTAGE",
        "QCT_SERVICE_URL",
        "OZ_SERVICE_URL",
    ]:
        monkeypatch.delenv(key, raising=False)

    defaults = app.build_data_config()
    assert defaults["cache_ttl_seconds"] == 86400
    assert defaults["lodes_start_year"] == "2018"
    assert defaults["lodes_end_year"] == "2023"
    assert defaults["tiger_year"] == "2024"
    assert defaults["acs_year"] == "2023"
    assert defaults["qct_vintage"] == "2025"
    assert defaults["census_api_key"] == ""
    assert "pa_wac_S000_JT00_2023.csv.gz" in defaults["lodes_end_wac_url"]
    assert "tl_2024_42_tract.zip" in defaults["tiger_tract_url"]
    assert "2023/acs/acs5" in defaults["acs_api_url"]
    assert "Qualified_Census_Tracts_2025" in defaults["qct_service_url"]

    monkeypatch.setenv("LODES_START_YEAR", "2016")
    monkeypatch.setenv("LODES_END_YEAR", "2022")
    monkeypatch.setenv("TIGER_YEAR", "2022")
    monkeypatch.setenv("ACS_YEAR", "2022")
    monkeypatch.setenv("QCT_VINTAGE", "2026")
    monkeypatch.setenv("OZ_SERVICE_URL", "https://example.org/oz/query")
    monkeypatch.setenv("CENSUS_API_KEY", "test-secret-key")
    monkeypatch.setenv("ACS_TIMEOUT_SECONDS", "25")

    overridden = app.build_data_config()
    assert overridden["lodes_start_year"] == "2016"
    assert overridden["lodes_end_year"] == "2022"
    assert "pa_wac_S000_JT00_2016.csv.gz" in overridden["lodes_start_wac_url"]
    assert "pa_wac_S000_JT00_2022.csv.gz" in overridden["lodes_end_wac_url"]
    assert "tl_2022_42_tract.zip" in overridden["tiger_tract_url"]
    assert "2022/acs/acs5" in overridden["acs_api_url"]
    assert "Qualified_Census_Tracts_2026" in overridden["qct_service_url"]
    assert overridden["oz_service_url"] == "https://example.org/oz/query"
    assert overridden["census_api_key"] == "test-secret-key"
    assert overridden["acs_timeout_seconds"] == 25


def test_load_acs_home_values_success_and_sentinel_filtering():
    app.load_acs_home_values.clear()
    mock_resp = MagicMock()
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = [
        ["NAME", "B25077_001E", "B19013_001E", "B01003_001E", "state", "county", "tract"],
        [
            "Census Tract 103, Allegheny County, PA",
            "285000",
            "74200",
            "3450",
            "42",
            "003",
            "010300",
        ],
        [
            "Census Tract 9800, Allegheny County, PA",
            "-666666666",
            "-666666666",
            "0",
            "42",
            "003",
            "980000",
        ],
        [
            "Census Tract 104, Allegheny County, PA",
            None,
            "-999999999",
            "-666666666",
            "42",
            "003",
            "010400",
        ],
    ]
    mock_session = MagicMock()
    mock_session.get.return_value = mock_resp

    with patch.object(app, "get_http_session", return_value=mock_session):
        res = app.load_acs_home_values(
            "https://api.census.gov/data/2023/acs/acs5",
            "2023",
            timeout_seconds=12,
            has_api_key=True,
            _api_key="my-key",
        )

    assert res["status"] == "live"
    assert res["error"] is None
    df = res["data"]
    assert len(df) == 3
    row_valid = df[df["GEOID"] == "42003010300"].iloc[0]
    row_sentinel = df[df["GEOID"] == "42003980000"].iloc[0]
    row_null = df[df["GEOID"] == "42003010400"].iloc[0]
    assert row_valid["acs_home_value"] == 285000.0
    assert row_valid["acs_median_household_income"] == 74200.0
    assert row_valid["acs_total_population"] == 3450.0
    assert pd.isna(row_sentinel["acs_home_value"])
    assert pd.isna(row_sentinel["acs_median_household_income"])
    assert row_sentinel["acs_total_population"] == 0.0
    assert pd.isna(row_null["acs_home_value"])
    assert pd.isna(row_null["acs_median_household_income"])
    assert pd.isna(row_null["acs_total_population"])

    _, kwargs = mock_session.get.call_args
    assert kwargs["timeout"] == 12
    assert kwargs["params"]["key"] == "my-key"
    assert kwargs["params"]["in"] == "state:42"
    assert kwargs["params"]["get"] == "NAME,B25077_001E,B19013_001E,B01003_001E"
    mock_resp.__exit__.assert_called_once()


def test_load_acs_home_values_handles_timeout_http_error_and_html_missing_key():
    app.load_acs_home_values.clear()
    mock_session = MagicMock()
    mock_session.get.side_effect = requests.Timeout("timed out")
    with patch.object(app, "get_http_session", return_value=mock_session):
        res_timeout = app.load_acs_home_values(
            "https://api.census.gov/data/2023/acs/acs5", "2023", timeout_seconds=5
        )
    assert res_timeout["status"] == "fallback"
    assert "timed out" in res_timeout["error"].lower()
    assert res_timeout["data"].empty

    app.load_acs_home_values.clear()
    mock_html = MagicMock()
    mock_html.__enter__.return_value = mock_html
    mock_html.__exit__.return_value = False
    mock_html.raise_for_status.return_value = None
    mock_html.json.side_effect = ValueError("not json")
    mock_html.text = "<html><head><title>Missing Key</title></head></html>"
    mock_session_html = MagicMock()
    mock_session_html.get.return_value = mock_html
    with patch.object(app, "get_http_session", return_value=mock_session_html):
        res_html = app.load_acs_home_values("https://api.census.gov/data/2023/acs/acs5", "2023")
    assert res_html["status"] == "fallback"
    assert "CENSUS_API_KEY" in res_html["error"]
    assert res_html["data"].empty
    mock_html.__exit__.assert_called_once()

    app.load_acs_home_values.clear()
    mock_http_err = MagicMock()
    mock_http_err.__enter__.return_value = mock_http_err
    mock_http_err.__exit__.return_value = False
    mock_http_err.raise_for_status.side_effect = requests.HTTPError("503 Service Unavailable")
    mock_session_err = MagicMock()
    mock_session_err.get.return_value = mock_http_err
    with patch.object(app, "get_http_session", return_value=mock_session_err):
        res_http = app.load_acs_home_values("https://api.census.gov/data/2023/acs/acs5", "2023")
    assert res_http["status"] == "fallback"
    assert res_http["error"] is not None
    assert res_http["data"].empty
    mock_http_err.__exit__.assert_called_once()


def test_merge_acs_home_values_live_partial_and_full_fallback():
    base_gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300", "42003980000"],
            "high_wage_growth": [10.0, 20.0],
            "baseline_jobs": [1000.0, 2000.0],
        },
        geometry=[Point(-79.99, 40.44), Point(-79.98, 40.45)],
        crs="EPSG:4326",
    )

    live_acs = {
        "status": "live",
        "data": pd.DataFrame(
            {"GEOID": ["42003010300", "42003980000"], "acs_home_value": [310000.0, np.nan]}
        ),
    }
    merged_live = app.merge_acs_home_values(base_gdf, live_acs, "2023")
    r0 = merged_live[merged_live["GEOID"] == "42003010300"].iloc[0]
    r1 = merged_live[merged_live["GEOID"] == "42003980000"].iloc[0]

    assert r0["baseline_home_value"] == 310000.0
    assert bool(r0["home_value_is_verified"]) is True
    assert "ACS 2023" in r0["home_value_display"]

    expected_modeled_r1 = float(
        app.compute_modeled_home_value(pd.Series([20.0]), pd.Series([2000.0])).iloc[0]
    )
    assert r1["baseline_home_value"] == expected_modeled_r1
    assert bool(r1["home_value_is_verified"]) is False
    assert "Modeled Home Value Estimate" in r1["home_value_display"]

    fallback_acs = {"status": "fallback", "data": pd.DataFrame(columns=["GEOID", "acs_home_value"])}
    merged_fallback = app.merge_acs_home_values(base_gdf, fallback_acs, "2023")
    assert not merged_fallback["home_value_is_verified"].any()
    assert all("Modeled Home Value Estimate" in s for s in merged_fallback["home_value_display"])


def test_dynamic_labels_and_io_matrix_constants():
    assert app.get_job_growth_label("2018", "2023") == "Job Growth (2018-2023)"
    assert app.get_job_growth_label("2016", "2021") == "Job Growth (2016-2021)"

    assert "ACS 2023" in app.get_home_value_tooltip_alias(True, "2023")
    assert app.get_home_value_tooltip_alias(False, "2023") == "Modeled Home Value Estimate:"

    assert "ACS 2023" in app.get_tab1_home_value_label(True, "2023")
    assert "Modeled Home Value Estimate" in app.get_tab1_home_value_label(False, "2023")

    assert len(app.IO_MATRIX) == 29
    assert app.TOD_SYNERGY_MULTIPLIER == 1.25
    assert app.LOCAL_CAPTURE_SHARE == 0.40
    assert app.HALO_CAPTURE_SHARE == 0.60
    assert app.HALO_TAX_FACTOR == 0.35
    assert app.HALO_HOUSING_FACTOR == 0.35


def test_feature_options_match_io_matrix_catalog():
    """FEATURE_OPTIONS and IO_MATRIX keys must remain in exact catalog parity."""
    assert set(app.FEATURE_OPTIONS) == set(app.IO_MATRIX.keys())


def test_requirements_txt_excludes_unused_scikit_learn():
    req_path = Path(__file__).resolve().parent.parent / "requirements.txt"
    req_text = req_path.read_text(encoding="utf-8").lower()
    assert "scikit-learn" not in req_text
    assert "sklearn" not in req_text


def test_regions_have_county_fips_and_resolve_within_county():
    from shapely.geometry import Polygon

    expected_counties = {
        "Pittsburgh": "003",
        "Philadelphia": "101",
        "Harrisburg": "043",
        "Allentown": "077",
        "Erie": "049",
        "Scranton": "069",
        "Lancaster": "071",
    }
    assert app.REGIONS["Statewide View"]["county_fp"] is None

    rows = []
    geoms = []
    for city, cfp in expected_counties.items():
        cfg = app.REGIONS[city]
        assert cfg["county_fp"] == cfp
        assert cfg["county_name"] == app.PA_COUNTY_NAMES[cfp]
        lat, lon = cfg["coords"]
        rows.append(
            {
                "GEOID": f"42{cfp}000100",
                "COUNTYFP": cfp,
                "NAMELSAD": "Census Tract 1",
            }
        )
        geoms.append(
            Polygon(
                [
                    (lon - 0.02, lat - 0.02),
                    (lon + 0.02, lat - 0.02),
                    (lon + 0.02, lat + 0.02),
                    (lon - 0.02, lat + 0.02),
                ]
            )
        )

    gdf = gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")
    for city, cfp in expected_counties.items():
        resolved = app.resolve_geoid_for_region(gdf, app.REGIONS[city])
        assert resolved == f"42{cfp}000100"
        assert app.tract_matches_region(resolved, app.REGIONS[city]) is True
        assert app.tract_matches_region(resolved, app.REGIONS["Statewide View"]) is False

    # Cross-county tract does not match Pittsburgh's regional OSM query
    assert app.tract_matches_region("42101000100", app.REGIONS["Pittsburgh"]) is False


def test_add_tract_display_columns_uses_tiger_names_and_county_fips():
    gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010301", "42101000600"],
            "COUNTYFP": ["003", "101"],
            "NAMELSAD": ["Census Tract 103.01", "Census Tract 6"],
        },
        geometry=[Point(-79.99, 40.44), Point(-75.16, 39.95)],
        crs="EPSG:4326",
    )
    enriched = app.add_tract_display_columns(gdf)
    assert list(enriched["county_name"]) == ["Allegheny County", "Philadelphia County"]
    assert list(enriched["tract_display_name"]) == [
        "Census Tract 103.01, Allegheny County",
        "Census Tract 6, Philadelphia County",
    ]
    assert list(enriched["tract_tooltip_label"]) == [
        "Census Tract 103.01, Allegheny County (GEOID: 42003010301)",
        "Census Tract 6, Philadelphia County (GEOID: 42101000600)",
    ]


def test_single_layer_control_and_plain_language_ui_guardrails():
    source = APP_PATH.read_text(encoding="utf-8")
    assert "folium.LayerControl" not in source
    assert "Compiling Spatial Matrices" not in source
    assert "Overlay Capital Investment Heatmap (WPRDC)" not in source
    assert "Distressed Areas (HUD QCT)" not in source
    assert "Opportunity Zones (OZ)" not in source
    assert "disabled=True" in source
    assert "Pittsburgh (Allegheny County) only" in source
    assert "Data Sources and Assumptions" in source


def test_merge_acs_home_values_preserves_income_population_without_synthetic_proxies():
    base_gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300", "42003980000"],
            "high_wage_growth": [15.0, 5.0],
            "baseline_jobs": [900.0, 100.0],
        },
        geometry=[Point(-79.99, 40.44), Point(-79.98, 40.45)],
        crs="EPSG:4326",
    )
    live_acs = {
        "status": "live",
        "data": pd.DataFrame(
            {
                "GEOID": ["42003010300", "42003980000"],
                "acs_home_value": [310000.0, np.nan],
                "acs_median_household_income": [82500.0, -666666666.0],
                "acs_total_population": [3800.0, np.nan],
            }
        ),
    }
    merged = app.merge_acs_home_values(base_gdf, live_acs, "2024")
    r0 = merged[merged["GEOID"] == "42003010300"].iloc[0]
    r1 = merged[merged["GEOID"] == "42003980000"].iloc[0]

    assert r0["median_household_income"] == 82500.0
    assert r0["total_population"] == 3800.0
    assert pd.isna(r1["median_household_income"])
    assert pd.isna(r1["total_population"])


def test_load_census_snapshot_supports_expanded_and_legacy_schemas(tmp_path):
    # Legacy snapshot without NAICS/earnings/education/income/population
    legacy_gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300"],
            "baseline_jobs": [500],
            "job_growth": [25],
            "high_wage_growth": [10],
            "median_home_value": [250000.0],
        },
        geometry=[Point(-79.99, 40.44)],
        crs="EPSG:4326",
    )
    legacy_file = tmp_path / "legacy.parquet"
    legacy_gdf.to_parquet(legacy_file, index=False)

    # Expanded snapshot with LODES8 and ACS income/population
    expanded_gdf = gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300"],
            "baseline_jobs": [500],
            "job_growth": [25],
            "high_wage_growth": [10],
            "median_home_value": [250000.0],
            "median_household_income": [76000.0],
            "total_population": [3200.0],
            "CNS16": [180],
            "CNS16_change": [30],
            "CE01": [100],
            "CE02": [150],
            "CE03": [250],
            "CD04": [220],
        },
        geometry=[Point(-79.99, 40.44)],
        crs="EPSG:4326",
    )
    expanded_file = tmp_path / "expanded.parquet"
    expanded_gdf.to_parquet(expanded_file, index=False)

    with patch.object(app, "DATA_DIR", tmp_path):
        app.load_census_snapshot.clear()
        loaded_legacy, _ = app.load_census_snapshot("snap-legacy", "legacy.parquet")
        assert pd.isna(loaded_legacy["median_household_income"].iloc[0])
        assert pd.isna(loaded_legacy["total_population"].iloc[0])
        assert "CNS16" not in loaded_legacy.columns

        app.load_census_snapshot.clear()
        loaded_expanded, _ = app.load_census_snapshot("snap-expanded", "expanded.parquet")
        assert loaded_expanded["median_household_income"].iloc[0] == 76000.0
        assert loaded_expanded["total_population"].iloc[0] == 3200.0
        assert loaded_expanded["CNS16"].iloc[0] == 180
        assert loaded_expanded["CNS16_change"].iloc[0] == 30


def test_render_tract_industry_workforce_profile_renders_tables_and_empty_states():
    config = {"lodes_start_year": "2019", "lodes_end_year": "2024", "acs_year": "2024"}
    valid_row = {
        "baseline_jobs": 600,
        "median_household_income": 81000.0,
        "total_population": 2950.0,
        "CNS16": 240,
        "CNS16_change": 40,
        "CNS12": 180,
        "CNS12_change": -10,
        "CE01": 100,
        "CE02": 200,
        "CE03": 300,
        "CD01": 40,
        "CD02": 120,
        "CD03": 140,
        "CD04": 300,
    }
    with (
        patch.object(app, "render_heading") as mock_heading,
        patch.object(app, "render_semantic_list") as mock_list,
        patch.object(app, "render_accessible_table") as mock_table,
        patch.object(app.st, "caption") as mock_caption,
        patch.object(app.st, "info") as mock_info,
    ):
        profile = app.render_tract_industry_workforce_profile(valid_row, config, "42003010300")
        assert profile["median_household_income_display"] == "$81,000"
        assert profile["total_population_display"] == "2,950"
        assert mock_heading.call_count == 4
        assert mock_table.call_count == 3
        mock_list.assert_called_once()
        single_bullets = mock_list.call_args.args[0]
        assert all(
            "B19013_001E" not in item and "B01003_001E" not in item for item in single_bullets
        )
        mock_caption.assert_called_once()
        mock_info.assert_not_called()

    zero_row = {
        "baseline_jobs": 0,
        "median_household_income": np.nan,
        "total_population": np.nan,
        "CNS16": 0,
        "CE01": 0,
        "CD01": 0,
    }
    with (
        patch.object(app, "render_heading"),
        patch.object(app, "render_semantic_list"),
        patch.object(app, "render_accessible_table") as mock_table_empty,
        patch.object(app.st, "caption"),
        patch.object(app.st, "info") as mock_info_empty,
    ):
        empty_profile = app.render_tract_industry_workforce_profile(zero_row, config, "42003980000")
        assert empty_profile["top_sectors"] == []
        mock_table_empty.assert_not_called()
        assert mock_info_empty.call_count == 3

    catchment_profile = app.build_catchment_industry_workforce_profile(
        pd.DataFrame([valid_row, zero_row]),
        lodes_start_year="2019",
        lodes_end_year="2024",
        acs_year="2024",
        scope_label="3-Mile Ring",
        radius_miles=3,
    )
    with (
        patch.object(app, "render_heading") as mock_c_heading,
        patch.object(app, "render_semantic_list") as mock_c_list,
        patch.object(app, "render_accessible_table") as mock_c_table,
        patch.object(app.st, "caption") as mock_c_caption,
        patch.object(app.st, "info") as mock_c_info,
    ):
        rendered_catchment = app.render_tract_industry_workforce_profile(
            valid_row, config, "42003010300", profile=catchment_profile
        )
        assert rendered_catchment["is_catchment"] is True
        assert rendered_catchment["tract_count"] == 2
        assert "3-Mile Ring" in mock_c_heading.call_args_list[0].args[0]
        assert "2 intersecting tracts" in mock_c_caption.call_args.args[0]
        bullets = mock_c_list.call_args.args[0]
        assert any("1 of 2 tracts verified, 1 excluded" in item for item in bullets)
        assert all("B19013_001E" not in item and "B01003_001E" not in item for item in bullets)
        assert mock_c_table.call_count == 3
        assert "3-Mile Ring" in mock_c_table.call_args_list[0].kwargs["region_label"]
        mock_c_info.assert_not_called()


def test_render_tract_industry_workforce_profile_legacy_snapshot_compact_fallback():
    config = {"lodes_start_year": "2019", "lodes_end_year": "2024", "acs_year": "2024"}
    legacy_11_col_row = {
        "GEOID": "42003010300",
        "NAME": "103",
        "NAMELSAD": "Census Tract 103",
        "baseline_jobs": 420,
        "baseline_high_wage_jobs": 180,
        "start_jobs": 390,
        "start_high_wage_jobs": 150,
        "job_growth": 30,
        "high_wage_growth": 30,
        "median_home_value": 245000.0,
    }
    with (
        patch.object(app, "render_heading") as mock_heading,
        patch.object(app, "render_semantic_list") as mock_list,
        patch.object(app, "render_accessible_table") as mock_table,
        patch.object(app.st, "caption") as mock_caption,
        patch.object(app.st, "info") as mock_info,
    ):
        profile = app.render_tract_industry_workforce_profile(
            legacy_11_col_row, config, "42003010300"
        )

    assert profile["has_naics_data"] is False
    assert profile["has_earnings_data"] is False
    assert profile["has_education_data"] is False
    assert mock_heading.call_count == 1
    mock_caption.assert_called_once()
    mock_table.assert_not_called()
    mock_list.assert_called_once()
    bullets = mock_list.call_args.args[0]
    assert all("B19013_001E" not in item and "B01003_001E" not in item for item in bullets)
    assert all("not loaded" not in item.lower() for item in bullets)
    assert mock_info.call_count == 1
    banner_msg = mock_info.call_args.args[0]
    assert "scripts/refresh_data.py" in banner_msg


def test_main_download_buttons_defer_exports_via_callables():
    """Ensure main() never eagerly calls Excel/CSV export serializers on rerun."""
    tree = ast.parse(APP_PATH.read_text(encoding="utf-8"))
    main_fn = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    eager_export_names = {
        "export_shortlist_decision_pack_xlsx",
        "export_shortlist_decision_pack_zip",
        "export_shortlist_csv",
        "export_county_summary_csv",
        "export_io_scenario_xlsx",
    }
    eager_calls_in_main = []
    for node in ast.walk(main_fn):
        if isinstance(node, ast.Call):
            fn = node.func
            name = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", None)
            if name in eager_export_names:
                eager_calls_in_main.append((name, node.lineno))
    assert eager_calls_in_main == [], (
        f"Found eager export calls inside main(): {eager_calls_in_main}"
    )

    # Confirm the two rollup cache helpers specify both ttl=86400 and max_entries=32
    cached_helpers = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in {
            "get_cached_shortlist_dataframe",
            "get_cached_county_summary_dataframe",
        }:
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and getattr(dec.func, "attr", None) == "cache_data":
                    kw_map = {
                        kw.arg: kw.value.value
                        for kw in dec.keywords
                        if isinstance(kw.value, ast.Constant)
                    }
                    cached_helpers[node.name] = kw_map
    assert set(cached_helpers) == {
        "get_cached_shortlist_dataframe",
        "get_cached_county_summary_dataframe",
    }
    for fn_name, kw_map in cached_helpers.items():
        assert kw_map.get("ttl") == 86400, f"{fn_name} must set ttl=86400"
        assert kw_map.get("max_entries") == 32, f"{fn_name} must set max_entries=32"


def test_cached_rollups_and_deferred_download_loaders_reuse_shortlist():
    import io
    import zipfile

    import openpyxl

    import tract_screener as ts

    app.get_cached_shortlist_dataframe.clear()
    app.get_cached_county_summary_dataframe.clear()

    df = pd.DataFrame(
        [
            {
                "GEOID": "42003010100",
                "COUNTYFP": "003",
                "county_name": "Allegheny County",
                "tract_display_name": "Census Tract 101, Allegheny County",
                "job_growth": 120.0,
                "high_wage_growth": 90.0,
                "baseline_jobs": 600.0,
                "median_home_value": 200000.0,
                "home_value_display": "$200,000",
                "Investment_Rating": "High Opportunity Hub",
                "is_qct": False,
                "is_oz": False,
                "is_high_opp": True,
                "is_high_risk": False,
            },
            {
                "GEOID": "42101020100",
                "COUNTYFP": "101",
                "county_name": "Philadelphia County",
                "tract_display_name": "Census Tract 201, Philadelphia County",
                "job_growth": -20.0,
                "high_wage_growth": -10.0,
                "baseline_jobs": 150.0,
                "median_home_value": 150000.0,
                "home_value_display": "$150,000",
                "Investment_Rating": "High-Risk / Caution",
                "is_qct": True,
                "is_oz": True,
                "is_high_opp": False,
                "is_high_risk": True,
            },
        ]
    )
    scored = ts.score_and_rank_tracts(df).sort_values("suitability_rank")
    data_config = app.build_data_config()
    load_timestamps = {"census": "2027-01-01 00:00 UTC"}
    vintage_sig = app._build_export_data_vintage_signature(data_config, load_timestamps)
    cache_key = "test-screener-key"
    vintages = {"lodes8": "2018-2023"}

    with (
        patch.object(
            app, "build_shortlist_dataframe", wraps=ts.build_shortlist_dataframe
        ) as mock_app_shortlist,
        patch.object(
            ts, "build_shortlist_dataframe", wraps=ts.build_shortlist_dataframe
        ) as mock_ts_shortlist,
        patch.object(
            app,
            "export_shortlist_decision_pack_xlsx",
            wraps=ts.export_shortlist_decision_pack_xlsx,
        ) as mock_xlsx,
        patch.object(
            app,
            "export_shortlist_decision_pack_zip",
            wraps=ts.export_shortlist_decision_pack_zip,
        ) as mock_zip,
        patch.object(
            app, "export_shortlist_csv", wraps=ts.export_shortlist_csv
        ) as mock_shortlist_csv,
        patch.object(
            app, "export_county_summary_csv", wraps=ts.export_county_summary_csv
        ) as mock_county_csv,
    ):
        # 1. Constructing deferred download loaders triggers ZERO export or shortlist builds
        xlsx_loader = app._make_decision_pack_xlsx_loader(
            scored,
            screener_cache_key=cache_key,
            data_vintage_sig=vintage_sig,
            table_search="",
            sort_col="suitability_score",
            sort_ascending=False,
            active_filters_summary="Region: Statewide | 2 tracts",
            data_vintages=vintages,
        )
        zip_loader = app._make_decision_pack_zip_loader(
            scored,
            screener_cache_key=cache_key,
            data_vintage_sig=vintage_sig,
            table_search="",
            sort_col="suitability_score",
            sort_ascending=False,
            active_filters_summary="Region: Statewide | 2 tracts",
            data_vintages=vintages,
        )
        csv_loader = app._make_shortlist_csv_loader(
            scored,
            screener_cache_key=cache_key,
            data_vintage_sig=vintage_sig,
            table_search="",
            sort_col="suitability_score",
            sort_ascending=False,
        )
        county_csv_loader = app._make_county_summary_csv_loader(
            scored,
            screener_cache_key=cache_key,
            data_vintage_sig=vintage_sig,
            table_search="",
            sort_col="suitability_score",
            sort_ascending=False,
        )
        assert mock_xlsx.call_count == 0
        assert mock_zip.call_count == 0
        assert mock_shortlist_csv.call_count == 0
        assert mock_county_csv.call_count == 0
        assert mock_app_shortlist.call_count == 0
        assert mock_ts_shortlist.call_count == 0

        # 2. Tab 5 county summary rollup runs once and is cached on repeated calls
        membership_digest = app._build_tract_membership_digest(scored)
        county_a = app.get_cached_county_summary_dataframe(
            scored,
            screener_cache_key=cache_key,
            data_vintage_sig=vintage_sig,
            tract_membership_digest=membership_digest,
            table_search="",
            sort_col="suitability_score",
            sort_ascending=False,
        )
        county_b = app.get_cached_county_summary_dataframe(
            scored,
            screener_cache_key=cache_key,
            data_vintage_sig=vintage_sig,
            tract_membership_digest=membership_digest,
            table_search="",
            sort_col="suitability_score",
            sort_ascending=False,
        )
        pd.testing.assert_frame_equal(county_a, county_b)
        assert mock_app_shortlist.call_count == 1
        assert mock_ts_shortlist.call_count == 0

        # 3. Invoking all 4 deferred loaders reuses cached rollups (no extra shortlist rebuilds)
        xlsx_bytes = xlsx_loader()
        zip_bytes = zip_loader()
        csv_bytes = csv_loader()
        county_csv_bytes = county_csv_loader()

        assert mock_app_shortlist.call_count == 1
        assert mock_ts_shortlist.call_count == 0
        assert mock_xlsx.call_count == 1
        assert mock_zip.call_count == 1
        assert mock_shortlist_csv.call_count == 1
        assert mock_county_csv.call_count == 1

        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
        assert wb.sheetnames == [
            "Executive_Overview",
            "County_Action_Summary",
            "Screened_Tracts",
            "Score_&_Data_Guide",
        ]
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            assert zf.read("pa_screened_tract_shortlist_clean.csv") == csv_bytes
            assert zf.read("pa_county_action_summary.csv") == county_csv_bytes
        assert csv_bytes.startswith(b"\xef\xbb\xbf")
        assert county_csv_bytes.startswith(b"\xef\xbb\xbf")

    # Empty shortlist zip loader returns b"" without error
    empty_zip_loader = app._make_decision_pack_zip_loader(
        pd.DataFrame(),
        screener_cache_key=cache_key,
        data_vintage_sig=vintage_sig,
        table_search="",
        sort_col="",
        sort_ascending=False,
        active_filters_summary="Empty",
        data_vintages=vintages,
    )
    assert empty_zip_loader() == b""


def test_io_scenario_xlsx_loader_defers_and_snapshots_inputs():
    import io

    import openpyxl

    import tract_screener as ts

    records = [
        {
            "geoid": "42003010100",
            "interventions": "Advanced Manufacturing Plant",
            "direct_jobs": 250,
            "local_indirect_jobs": 120,
            "local_induced_jobs": 90,
            "local_retail_jobs": 40,
            "halo_jobs": 110,
            "total_capex_m": 50,
            "total_multi_tier_tax": 1200000,
        }
    ]
    names = {"42003010100": "Census Tract 101, Allegheny County"}
    prov = {"lodes_years": "2018 & 2023", "acs_year": "2023", "tiger_year": "2024"}

    with patch.object(
        app, "export_io_scenario_xlsx", wraps=ts.export_io_scenario_xlsx
    ) as mock_io_xlsx:
        loader = app._make_io_scenario_xlsx_loader(
            records,
            tract_display_names=names,
            data_provenance=prov,
            selected_region="Pittsburgh Metro",
            scope="active",
        )
        assert mock_io_xlsx.call_count == 0

        # Mutate caller objects after loader creation to confirm snapshot isolation
        records[0]["direct_jobs"] = 999999
        names["42003010100"] = "Mutated Tract"

        xlsx_bytes = loader()
        assert mock_io_xlsx.call_count == 1
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
        assert len(wb.sheetnames) == 4
        # Confirm snapshot preserved original name, not mutated name
        sheet_text = " ".join(
            str(cell.value)
            for ws in wb.worksheets
            for row in ws.iter_rows()
            for cell in row
            if cell.value is not None
        )
        assert "Census Tract 101, Allegheny County" in sheet_text
        assert "Mutated Tract" not in sheet_text


def test_render_data_and_score_guide_tab_reuses_cached_county_summary():
    import tract_screener as ts

    app.get_cached_shortlist_dataframe.clear()
    app.get_cached_county_summary_dataframe.clear()

    df = pd.DataFrame(
        [
            {
                "GEOID": "42003010100",
                "COUNTYFP": "003",
                "county_name": "Allegheny County",
                "tract_display_name": "Census Tract 101, Allegheny County",
                "job_growth": 120.0,
                "high_wage_growth": 90.0,
                "baseline_jobs": 600.0,
                "median_home_value": 200000.0,
                "home_value_display": "$200,000",
                "Investment_Rating": "High Opportunity Hub",
                "is_qct": False,
                "is_oz": False,
                "is_high_opp": True,
                "is_high_risk": False,
            }
        ]
    )
    scored = ts.score_and_rank_tracts(df)
    data_config = app.build_data_config()
    load_timestamps = {"census": "2027-01-01 00:00 UTC"}
    acs_result = {"status": "live", "vintage": "2023", "source": "Census ACS"}
    layer_statuses = {}

    cols_mock = [MagicMock() for _ in range(4)]
    with (
        patch.object(app, "render_heading"),
        patch.object(app.st, "markdown"),
        patch.object(app.st, "columns", return_value=cols_mock),
        patch.object(app.st, "info"),
        patch.object(app.st, "caption"),
        patch.object(app.st, "dataframe"),
        patch.object(
            app, "build_county_summary_dataframe", wraps=ts.build_county_summary_dataframe
        ) as mock_county_summary,
    ):
        app.render_data_and_score_guide_tab(
            filtered_tracts=scored,
            gdf_mapped=scored,
            data_config=data_config,
            load_timestamps=load_timestamps,
            acs_result=acs_result,
            layer_statuses=layer_statuses,
            screener_weights=ts.DEFAULT_WEIGHTS,
            screener_directions=ts.DEFAULT_DIRECTIONS,
            screener_cache_key="tab5-cache-key",
        )
        app.render_data_and_score_guide_tab(
            filtered_tracts=scored,
            gdf_mapped=scored,
            data_config=data_config,
            load_timestamps=load_timestamps,
            acs_result=acs_result,
            layer_statuses=layer_statuses,
            screener_weights=ts.DEFAULT_WEIGHTS,
            screener_directions=ts.DEFAULT_DIRECTIONS,
            screener_cache_key="tab5-cache-key",
        )
        assert mock_county_summary.call_count == 1


def test_impact_tabs_use_halo_scope_and_omit_duplicate_dataframes():
    """Tab 2 must build halo-scoped indicators and omit duplicate st.dataframe tables."""
    import ast
    from pathlib import Path

    source = Path(app.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Confirm Tab 2 calls build_economic_indicator_summary_df(projection, scope="halo")
    halo_scope_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "build_economic_indicator_summary_df"
        and any(
            kw.arg == "scope" and isinstance(kw.value, ast.Constant) and kw.value.value == "halo"
            for kw in node.keywords
        )
    ]
    assert len(halo_scope_calls) == 1

    # Confirm none of the four accessible chart panels are immediately followed by st.dataframe
    target_prefixes = {
        "econ_fiscal_summary_t1",
        "econ_indicator_summary_t1",
        "econ_indicator_summary_t2",
        "econ_fiscal_summary_t2",
    }
    found_prefixes: set[str] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        for idx, stmt in enumerate(body):
            if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
                continue
            call = stmt.value
            if not (isinstance(call.func, ast.Name) and call.func.id == "render_accessible_chart"):
                continue
            prefix_kw = next(
                (
                    kw.value.value
                    for kw in call.keywords
                    if kw.arg == "key_prefix" and isinstance(kw.value, ast.Constant)
                ),
                None,
            )
            if prefix_kw not in target_prefixes:
                continue
            found_prefixes.add(prefix_kw)
            if idx + 1 < len(body):
                next_stmt = body[idx + 1]
                is_dataframe_call = (
                    isinstance(next_stmt, ast.Expr)
                    and isinstance(next_stmt.value, ast.Call)
                    and isinstance(next_stmt.value.func, ast.Attribute)
                    and next_stmt.value.func.attr == "dataframe"
                )
                assert not is_dataframe_call, (
                    f"Duplicate st.dataframe found immediately after render_accessible_chart({prefix_kw!r})"
                )

    assert found_prefixes == target_prefixes


def test_build_tract_membership_digest_determinism_order_and_fallbacks():
    df_a = pd.DataFrame({"GEOID": ["42003010100", "42101020100"]})
    df_a_copy = pd.DataFrame({"GEOID": ["42003010100", "42101020100"]})
    df_reordered = pd.DataFrame({"GEOID": ["42101020100", "42003010100"]})
    df_subset = pd.DataFrame({"GEOID": ["42003010100"]})

    digest_a = app._build_tract_membership_digest(df_a)
    assert len(digest_a) == 16
    assert digest_a == app._build_tract_membership_digest(df_a_copy)
    assert digest_a != app._build_tract_membership_digest(df_reordered)
    assert digest_a != app._build_tract_membership_digest(df_subset)

    # Empty and None inputs return a consistent deterministic digest without raising
    empty_digest = app._build_tract_membership_digest(pd.DataFrame())
    assert empty_digest == app._build_tract_membership_digest(None)
    assert empty_digest == app._build_tract_membership_digest(pd.DataFrame(columns=["GEOID"]))
    assert empty_digest != digest_a

    # Index fallback when GEOID column is absent
    idx_df_1 = pd.DataFrame({"job_growth": [10, 20]}, index=["row_a", "row_b"])
    idx_df_2 = pd.DataFrame({"job_growth": [10, 20]}, index=["row_b", "row_a"])
    idx_digest_1 = app._build_tract_membership_digest(idx_df_1)
    assert idx_digest_1 == app._build_tract_membership_digest(idx_df_1.copy())
    assert idx_digest_1 != app._build_tract_membership_digest(idx_df_2)
    assert idx_digest_1 != empty_digest


def test_rollup_caches_invalidate_across_subsets_and_preserve_screener_and_vintage_keys():
    import tract_screener as ts

    app.get_cached_shortlist_dataframe.clear()
    app.get_cached_county_summary_dataframe.clear()

    base_df = pd.DataFrame(
        [
            {
                "GEOID": "42003010100",
                "COUNTYFP": "003",
                "county_name": "Allegheny County",
                "tract_display_name": "Census Tract 101, Allegheny County",
                "job_growth": 150.0,
                "high_wage_growth": 100.0,
                "baseline_jobs": 600.0,
                "median_home_value": 210000.0,
                "home_value_display": "$210,000",
                "Investment_Rating": "High Opportunity Hub",
                "is_qct": False,
                "is_oz": False,
                "is_high_opp": True,
                "is_high_risk": False,
            },
            {
                "GEOID": "42101020100",
                "COUNTYFP": "101",
                "county_name": "Philadelphia County",
                "tract_display_name": "Census Tract 201, Philadelphia County",
                "job_growth": -45.0,
                "high_wage_growth": -25.0,
                "baseline_jobs": 140.0,
                "median_home_value": 120000.0,
                "home_value_display": "$120,000",
                "Investment_Rating": "High-Risk / Caution",
                "is_qct": True,
                "is_oz": True,
                "is_high_opp": False,
                "is_high_risk": True,
            },
            {
                "GEOID": "42029030100",
                "COUNTYFP": "029",
                "county_name": "Chester County",
                "tract_display_name": "Census Tract 301, Chester County",
                "job_growth": 60.0,
                "high_wage_growth": 40.0,
                "baseline_jobs": 400.0,
                "median_home_value": 340000.0,
                "home_value_display": "$340,000",
                "Investment_Rating": "Standard / Stable",
                "is_qct": False,
                "is_oz": False,
                "is_high_opp": False,
                "is_high_risk": False,
            },
        ]
    )
    scored_all = ts.score_and_rank_tracts(base_df).sort_values("suitability_rank")
    scored_disadvantaged = scored_all[scored_all["is_qct"]].copy()
    empty_df = scored_all.iloc[0:0].copy()

    same_screener_key = "same-screener-key"
    same_vintage_sig = "same-vintage-sig"

    # 1. Warm caches with Baseline View (3 tracts across 3 counties)
    all_shortlist = app.get_cached_shortlist_dataframe(
        scored_all,
        screener_cache_key=same_screener_key,
        data_vintage_sig=same_vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(scored_all),
    )
    all_county = app.get_cached_county_summary_dataframe(
        scored_all,
        screener_cache_key=same_screener_key,
        data_vintage_sig=same_vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(scored_all),
    )
    assert len(all_shortlist) == 3
    assert int(all_county["shortlisted_tracts"].sum()) == 3

    # 2. Switch to filtered subset with identical screener_cache_key & data_vintage_sig
    sub_shortlist = app.get_cached_shortlist_dataframe(
        scored_disadvantaged,
        screener_cache_key=same_screener_key,
        data_vintage_sig=same_vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(scored_disadvantaged),
    )
    sub_county = app.get_cached_county_summary_dataframe(
        scored_disadvantaged,
        screener_cache_key=same_screener_key,
        data_vintage_sig=same_vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(scored_disadvantaged),
    )
    assert len(sub_shortlist) == 1
    assert list(sub_shortlist["GEOID"]) == ["42101020100"]
    assert len(sub_county) == 1
    assert list(sub_county["county_name"]) == ["Philadelphia County"]
    assert int(sub_county["shortlisted_tracts"].sum()) == 1

    # 3. Empty filtered DataFrame returns empty results, never stale cached rows
    empty_shortlist = app.get_cached_shortlist_dataframe(
        empty_df,
        screener_cache_key=same_screener_key,
        data_vintage_sig=same_vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(empty_df),
    )
    empty_county = app.get_cached_county_summary_dataframe(
        empty_df,
        screener_cache_key=same_screener_key,
        data_vintage_sig=same_vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(empty_df),
    )
    assert empty_shortlist.empty
    assert empty_county.empty

    # 4. Changing screener_cache_key or data_vintage_sig with identical tract membership still misses cache
    sub_digest = app._build_tract_membership_digest(scored_disadvantaged)
    with patch.object(
        app, "build_shortlist_dataframe", wraps=ts.build_shortlist_dataframe
    ) as mock_shortlist:
        app.get_cached_shortlist_dataframe(
            scored_disadvantaged,
            screener_cache_key=same_screener_key,
            data_vintage_sig=same_vintage_sig,
            tract_membership_digest=sub_digest,
        )
        assert mock_shortlist.call_count == 0  # Cache hit

        app.get_cached_shortlist_dataframe(
            scored_disadvantaged,
            screener_cache_key="updated-weights-key",
            data_vintage_sig=same_vintage_sig,
            tract_membership_digest=sub_digest,
        )
        assert mock_shortlist.call_count == 1  # Invalidated by screener_cache_key

        app.get_cached_shortlist_dataframe(
            scored_disadvantaged,
            screener_cache_key="updated-weights-key",
            data_vintage_sig="refreshed-vintage-sig",
            tract_membership_digest=sub_digest,
        )
        assert mock_shortlist.call_count == 2  # Invalidated by data_vintage_sig


def test_deferred_exports_and_tab5_reflect_filtered_subset_after_baseline_cache_warm():
    import io
    import zipfile

    import openpyxl

    import tract_screener as ts

    app.get_cached_shortlist_dataframe.clear()
    app.get_cached_county_summary_dataframe.clear()

    base_df = pd.DataFrame(
        [
            {
                "GEOID": "42003010100",
                "COUNTYFP": "003",
                "county_name": "Allegheny County",
                "tract_display_name": "Census Tract 101, Allegheny County",
                "job_growth": 180.0,
                "high_wage_growth": 110.0,
                "baseline_jobs": 700.0,
                "median_home_value": 220000.0,
                "home_value_display": "$220,000",
                "Investment_Rating": "High Opportunity Hub",
                "is_qct": False,
                "is_oz": False,
                "is_high_opp": True,
                "is_high_risk": False,
            },
            {
                "GEOID": "42101020100",
                "COUNTYFP": "101",
                "county_name": "Philadelphia County",
                "tract_display_name": "Census Tract 201, Philadelphia County",
                "job_growth": -35.0,
                "high_wage_growth": -15.0,
                "baseline_jobs": 160.0,
                "median_home_value": 130000.0,
                "home_value_display": "$130,000",
                "Investment_Rating": "High-Risk / Caution",
                "is_qct": True,
                "is_oz": True,
                "is_high_opp": False,
                "is_high_risk": True,
            },
            {
                "GEOID": "42045040100",
                "COUNTYFP": "045",
                "county_name": "Delaware County",
                "tract_display_name": "Census Tract 401, Delaware County",
                "job_growth": 45.0,
                "high_wage_growth": 25.0,
                "baseline_jobs": 350.0,
                "median_home_value": 260000.0,
                "home_value_display": "$260,000",
                "Investment_Rating": "Standard / Stable",
                "is_qct": False,
                "is_oz": False,
                "is_high_opp": False,
                "is_high_risk": False,
            },
        ]
    )
    baseline_tracts = ts.score_and_rank_tracts(base_df).sort_values("suitability_rank")
    filtered_tracts = baseline_tracts[baseline_tracts["is_qct"]].copy()

    data_config = app.build_data_config()
    load_timestamps = {"census": "2027-01-01 00:00 UTC"}
    vintage_sig = app._build_export_data_vintage_signature(data_config, load_timestamps)
    vintages = {"lodes8": "2018-2023"}
    same_screener_key = "unchanged-screener-key"

    # 1. Warm rollup caches with Baseline View (3 tracts)
    baseline_county = app.get_cached_county_summary_dataframe(
        baseline_tracts,
        screener_cache_key=same_screener_key,
        data_vintage_sig=vintage_sig,
        tract_membership_digest=app._build_tract_membership_digest(baseline_tracts),
        table_search="",
        sort_col="suitability_score",
        sort_ascending=False,
    )
    assert int(baseline_county["shortlisted_tracts"].sum()) == 3

    # 2. Switch map objective to Severely Disadvantaged (1 tract) under the same screener_cache_key
    filter_summary = "Region: Statewide | Objective: Severely Disadvantaged | 1 tracts"
    xlsx_loader = app._make_decision_pack_xlsx_loader(
        filtered_tracts,
        screener_cache_key=same_screener_key,
        data_vintage_sig=vintage_sig,
        table_search="",
        sort_col="suitability_score",
        sort_ascending=False,
        active_filters_summary=filter_summary,
        data_vintages=vintages,
    )
    zip_loader = app._make_decision_pack_zip_loader(
        filtered_tracts,
        screener_cache_key=same_screener_key,
        data_vintage_sig=vintage_sig,
        table_search="",
        sort_col="suitability_score",
        sort_ascending=False,
        active_filters_summary=filter_summary,
        data_vintages=vintages,
    )
    csv_loader = app._make_shortlist_csv_loader(
        filtered_tracts,
        screener_cache_key=same_screener_key,
        data_vintage_sig=vintage_sig,
        table_search="",
        sort_col="suitability_score",
        sort_ascending=False,
    )
    county_csv_loader = app._make_county_summary_csv_loader(
        filtered_tracts,
        screener_cache_key=same_screener_key,
        data_vintage_sig=vintage_sig,
        table_search="",
        sort_col="suitability_score",
        sort_ascending=False,
    )

    xlsx_bytes = xlsx_loader()
    zip_bytes = zip_loader()
    csv_bytes = csv_loader()
    county_csv_bytes = county_csv_loader()

    # Verify Decision Pack .xlsx Executive_Overview A2 matches Screened_Tracts row count
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    overview_a2 = str(wb["Executive_Overview"]["A2"].value)
    assert "1 tracts" in overview_a2
    ws_tracts = wb["Screened_Tracts"]
    tract_data_rows = ws_tracts.max_row - 1  # Exclude header row
    assert tract_data_rows == len(filtered_tracts) == 1
    ws_county = wb["County_Action_Summary"]
    # Header row + 1 county row + TOTAL row = 3 rows
    assert ws_county.max_row == 3

    # Verify Clean Tract CSV, County Summary CSV, and ZIP contents match filtered subset
    shortlist_csv_df = pd.read_csv(io.BytesIO(csv_bytes), dtype={"GEOID": str})
    county_csv_df = pd.read_csv(io.BytesIO(county_csv_bytes))
    assert list(shortlist_csv_df["GEOID"]) == ["42101020100"]
    assert list(county_csv_df["county_name"]) == ["Philadelphia County"]
    assert int(county_csv_df["shortlisted_tracts"].sum()) == 1

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        assert zf.read("pa_screened_tract_shortlist_clean.csv") == csv_bytes
        assert zf.read("pa_county_action_summary.csv") == county_csv_bytes

    # 3. Verify render_data_and_score_guide_tab updates county summary when filtered_tracts changes
    acs_result = {"status": "live", "vintage": "2023", "source": "Census ACS"}
    cols_mock = [MagicMock() for _ in range(4)]
    rendered_dfs: list[pd.DataFrame] = []

    with (
        patch.object(app, "render_heading"),
        patch.object(app.st, "markdown"),
        patch.object(app.st, "columns", return_value=cols_mock),
        patch.object(app.st, "info"),
        patch.object(app.st, "caption"),
        patch.object(
            app.st, "dataframe", side_effect=lambda df, **kwargs: rendered_dfs.append(df.copy())
        ),
    ):
        app.render_data_and_score_guide_tab(
            filtered_tracts=baseline_tracts,
            gdf_mapped=baseline_tracts,
            data_config=data_config,
            load_timestamps=load_timestamps,
            acs_result=acs_result,
            layer_statuses={},
            screener_weights=ts.DEFAULT_WEIGHTS,
            screener_directions=ts.DEFAULT_DIRECTIONS,
            screener_cache_key=same_screener_key,
        )
        baseline_county_tables = [df for df in rendered_dfs if "shortlisted_tracts" in df.columns]
        assert len(baseline_county_tables) == 1
        assert int(baseline_county_tables[0]["shortlisted_tracts"].sum()) == len(baseline_tracts)

        rendered_dfs.clear()
        app.render_data_and_score_guide_tab(
            filtered_tracts=filtered_tracts,
            gdf_mapped=baseline_tracts,
            data_config=data_config,
            load_timestamps=load_timestamps,
            acs_result=acs_result,
            layer_statuses={},
            screener_weights=ts.DEFAULT_WEIGHTS,
            screener_directions=ts.DEFAULT_DIRECTIONS,
            screener_cache_key=same_screener_key,
        )
        filtered_county_tables = [df for df in rendered_dfs if "shortlisted_tracts" in df.columns]
        assert len(filtered_county_tables) == 1
        assert int(filtered_county_tables[0]["shortlisted_tracts"].sum()) == len(filtered_tracts)
        assert list(filtered_county_tables[0]["county_name"]) == ["Philadelphia County"]
