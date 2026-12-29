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
        ["NAME", "B25077_001E", "state", "county", "tract"],
        ["Census Tract 103, Allegheny County, PA", "285000", "42", "003", "010300"],
        ["Census Tract 9800, Allegheny County, PA", "-666666666", "42", "003", "980000"],
        ["Census Tract 104, Allegheny County, PA", None, "42", "003", "010400"],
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
    assert pd.isna(row_sentinel["acs_home_value"])
    assert pd.isna(row_null["acs_home_value"])

    _, kwargs = mock_session.get.call_args
    assert kwargs["timeout"] == 12
    assert kwargs["params"]["key"] == "my-key"
    assert kwargs["params"]["in"] == "state:42"
    assert kwargs["params"]["get"] == "NAME,B25077_001E"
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


def test_all_recommendations_exist_in_canonical_catalog():
    """Every likely_anchor and dream_anchor across all branches must exist verbatim in FEATURE_OPTIONS and IO_MATRIX."""
    feature_set = set(app.FEATURE_OPTIONS)
    io_set = set(app.IO_MATRIX.keys())
    assert feature_set == io_set
    assert len(app.ANCHOR_OPTIONS) == 29

    scenarios = [
        (4000, ["Hospital"]),  # base_j > 3000, has_med and not has_edu
        (4000, ["University"]),  # base_j > 3000, has_edu and not has_med
        (4000, ["Hospital", "University"]),  # base_j > 3000, else
        (4000, []),  # base_j > 3000, else
        (1200, ["Supermarket", "Bank"]),  # base_j > 800, has_food and has_fin
        (1200, ["Supermarket"]),  # base_j > 800, has_food and not has_fin
        (1200, []),  # base_j > 800, else
        (300, ["Supermarket"]),  # base_j <= 800, has_food
        (300, []),  # base_j <= 800, else
    ]
    for base_j, features in scenarios:
        likely, dream = app.recommend_anchors(base_j, features)
        assert likely in feature_set, f"likely_anchor '{likely}' missing from FEATURE_OPTIONS"
        assert likely in io_set, f"likely_anchor '{likely}' missing from IO_MATRIX"
        assert dream in feature_set, f"dream_anchor '{dream}' missing from FEATURE_OPTIONS"
        assert dream in io_set, f"dream_anchor '{dream}' missing from IO_MATRIX"


def test_apply_anchor_to_tract_is_idempotent_and_validates_catalog():
    mods = {}
    anchor = "Medium / Regional-Scale Hospital / Medical Center"
    updated = app.apply_anchor_to_tract(mods, "42003010301", anchor)
    assert updated == [anchor]
    assert mods["42003010301"] == [anchor]

    # Applying same anchor again does not duplicate
    updated_again = app.apply_anchor_to_tract(mods, "42003010301", anchor)
    assert updated_again == [anchor]

    # Rejects non-canonical anchor labels
    with pytest.raises(ValueError):
        app.apply_anchor_to_tract(mods, "42003010301", "Nonexistent Anchor")


def test_counterfactual_mode_overlay_defaults_and_tract_focus():
    assert app.get_objective_overlay_defaults("🔮 Counterfactual Simulation") == (
        False,
        False,
        False,
        False,
    )
    assert app.get_objective_overlay_defaults("Full Spectrum View (All Tracts)") == (
        True,
        True,
        True,
        True,
    )
    assert app.get_objective_overlay_defaults("⚠️ Severely Disadvantaged Focus") == (
        False,
        True,
        True,
        True,
    )
    assert app.get_objective_overlay_defaults("🌟 High-Growth Scaling Focus") == (
        True,
        False,
        False,
        False,
    )

    gdf = gpd.GeoDataFrame(
        {"GEOID": ["42003010300", "42003010400", "42101000100", "42101000200"]},
        geometry=[
            Point(-79.99, 40.44),
            Point(-79.98, 40.45),
            Point(-75.16, 39.95),
            Point(-75.15, 39.96),
        ],
        crs="EPSG:4326",
    )

    # With no modifications, keeps all tracts clickable and signals initial prompt
    empty_filtered, needs_prompt = app.filter_simulation_map_tracts(gdf, [], [], "42003010300")
    assert needs_prompt is True
    assert len(empty_filtered) == 4

    # With modifications, focuses on modified tracts + spillover halos + selected tract
    focused, needs_prompt_active = app.filter_simulation_map_tracts(
        gdf, ["42003010300"], ["42003010400"], "42101000100"
    )
    assert needs_prompt_active is False
    assert set(focused["GEOID"]) == {"42003010300", "42003010400", "42101000100"}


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
