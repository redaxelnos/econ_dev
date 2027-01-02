"""Unit tests for weighted multi-criteria tract screening, overlay intersection,
suitability scoring, NaN handling, GeoJSON cache keying, and sanitized CSV export.
"""

from __future__ import annotations

import csv
import io
import json
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from tract_screener import (
    CRITERION_KEYS,
    DEFAULT_DIRECTIONS,
    DEFAULT_WEIGHTS,
    SHORTLIST_EXPORT_COLUMNS,
    build_screener_cache_key,
    build_shortlist_dataframe,
    compute_designation_flags,
    export_shortlist_csv,
    extract_county_fp_series,
    filter_tracts_by_criteria,
    get_metric_bounds,
    normalize_weights,
    score_and_rank_tracts,
)


def _make_sample_gdf() -> gpd.GeoDataFrame:
    rows = [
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
            "Investment_Rating": "🌟 High Opportunity Hub | Net job change: +120 | High-Wage change: +90.",
        },
        {
            "GEOID": "42003010200",
            "COUNTYFP": "003",
            "county_name": "Allegheny County",
            "tract_display_name": "Census Tract 102, Allegheny County",
            "job_growth": 40.0,
            "high_wage_growth": 30.0,
            "baseline_jobs": 350.0,
            "median_home_value": 300000.0,
            "home_value_display": "$300,000",
            "Investment_Rating": "🟢 Distressed / High-Growth | Net job change: +40 | High-Wage change: +30.",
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
            "Investment_Rating": "🔴 High-Risk / Caution | Net job change: -20 | High-Wage change: -10.",
        },
        {
            "GEOID": "42101020200",
            "COUNTYFP": "101",
            "county_name": "Philadelphia County",
            "tract_display_name": "Census Tract 202, Philadelphia County",
            "job_growth": 80.0,
            "high_wage_growth": 60.0,
            "baseline_jobs": 500.0,
            "median_home_value": np.nan,
            "home_value_display": "Unavailable (ACS Suppressed)",
            "Investment_Rating": "⚪ Stable | Net job change: +80 | High-Wage change: +60.",
        },
    ]
    geoms = [
        Polygon(
            [
                (-80.0 + i * 0.01, 40.4),
                (-79.99 + i * 0.01, 40.4),
                (-79.99 + i * 0.01, 40.41),
                (-80.0 + i * 0.01, 40.41),
            ]
        )
        for i in range(len(rows))
    ]
    return gpd.GeoDataFrame(rows, geometry=geoms, crs="EPSG:4326")


def test_compute_designation_flags_qct_oz_high_opp_high_risk():
    gdf = _make_sample_gdf()
    gdf_qct = pd.DataFrame({"GEOID": ["42003010200", "42101020100"]})
    gdf_oz = pd.DataFrame({"TRACT": ["42003010200", "020200"]})

    flagged = compute_designation_flags(gdf, gdf_qct=gdf_qct, gdf_oz=gdf_oz)
    # Input must not be mutated
    assert "is_qct" not in gdf.columns

    assert flagged["is_qct"].tolist() == [False, True, True, False]
    assert flagged["is_oz"].tolist() == [False, True, False, True]
    assert flagged["is_high_opp"].tolist() == [True, False, False, False]
    assert flagged["is_high_risk"].tolist() == [False, False, True, False]

    # Degraded/unavailable federal layers clear their flags safely
    degraded = compute_designation_flags(
        gdf, gdf_qct=gdf_qct, gdf_oz=gdf_oz, qct_available=False, oz_available=False
    )
    assert degraded["is_qct"].tolist() == [False, False, False, False]
    assert degraded["is_oz"].tolist() == [False, False, False, False]
    assert degraded["is_high_opp"].tolist() == [True, False, False, False]
    assert degraded["is_high_risk"].tolist() == [False, False, True, False]


def test_range_filtering_and_county_filtering():
    gdf = _make_sample_gdf()

    # Simultaneous min/max range filters across 4 numeric metrics
    filtered = filter_tracts_by_criteria(
        gdf,
        numeric_ranges={
            "job_growth": (30.0, 150.0),
            "high_wage_growth": (20.0, 100.0),
            "baseline_jobs": (200.0, 700.0),
            "median_home_value": (180000.0, 320000.0),
        },
        include_missing_home_value=False,
    )
    assert filtered["GEOID"].tolist() == ["42003010100", "42003010200"]

    # Including missing ACS home value retains the NaN tract cleanly
    with_missing = filter_tracts_by_criteria(
        gdf,
        numeric_ranges={
            "job_growth": (30.0, 150.0),
            "high_wage_growth": (20.0, 100.0),
            "baseline_jobs": (200.0, 700.0),
            "median_home_value": (180000.0, 320000.0),
        },
        include_missing_home_value=True,
    )
    assert with_missing["GEOID"].tolist() == ["42003010100", "42003010200", "42101020200"]

    # County filtering works with COUNTYFP column and when COUNTYFP is absent (derived from GEOID)
    philly = filter_tracts_by_criteria(gdf, county_fps=["101"])
    assert philly["GEOID"].tolist() == ["42101020100", "42101020200"]

    gdf_no_cfp = gdf.drop(columns=["COUNTYFP"])
    assert extract_county_fp_series(gdf_no_cfp).tolist() == ["003", "003", "101", "101"]
    allegheny = filter_tracts_by_criteria(gdf_no_cfp, county_fps=["3"])
    assert allegheny["GEOID"].tolist() == ["42003010100", "42003010200"]


def test_overlay_intersection_and_any_logic_and_unavailable_degradation():
    gdf = _make_sample_gdf()
    gdf_qct = pd.DataFrame({"GEOID": ["42003010200", "42101020100"]})
    gdf_oz = pd.DataFrame({"TRACT": ["42003010200", "020200"]})
    flagged = compute_designation_flags(gdf, gdf_qct=gdf_qct, gdf_oz=gdf_oz)

    # AND logic: must be both QCT and OZ
    both_qct_oz = filter_tracts_by_criteria(
        flagged, active_overlays=["qct", "oz"], overlay_logic="AND"
    )
    assert both_qct_oz["GEOID"].tolist() == ["42003010200"]

    # ANY logic: either QCT or OZ
    either_qct_oz = filter_tracts_by_criteria(
        flagged, active_overlays=["qct", "oz"], overlay_logic="ANY"
    )
    assert either_qct_oz["GEOID"].tolist() == ["42003010200", "42101020100", "42101020200"]

    # Unavailable OZ overlay is ignored cleanly when available_overlays marks it False
    degraded = filter_tracts_by_criteria(
        flagged,
        active_overlays=["qct", "oz"],
        overlay_logic="AND",
        available_overlays={"qct": True, "oz": False},
    )
    assert degraded["GEOID"].tolist() == ["42003010200", "42101020100"]


def test_weight_normalization_and_zero_weight_fallback():
    norm = normalize_weights(
        {"job_growth": 20, "high_wage_growth": 60, "baseline_jobs": 20, "median_home_value": 0}
    )
    assert pytest.approx(sum(norm.values())) == 1.0
    assert pytest.approx(norm["high_wage_growth"]) == 0.6
    assert norm["median_home_value"] == 0.0

    # Zero-weight fallback distributes weights equally across all criteria
    zero_fallback = normalize_weights(dict.fromkeys(CRITERION_KEYS, 0.0))
    assert pytest.approx(sum(zero_fallback.values())) == 1.0
    for key in CRITERION_KEYS:
        assert pytest.approx(zero_fallback[key]) == 1.0 / len(CRITERION_KEYS)

    # Negative weights are clamped to 0 and trigger fallback if all <= 0
    neg_fallback = normalize_weights(dict.fromkeys(CRITERION_KEYS, -5.0))
    assert all(pytest.approx(v) == 0.25 for v in neg_fallback.values())


def test_weighted_suitability_scoring_nan_home_value_and_direction_preferences():
    gdf = _make_sample_gdf()

    # Emphasize high_wage_growth and lower median_home_value
    scored = score_and_rank_tracts(
        gdf,
        weights={
            "job_growth": 25.0,
            "high_wage_growth": 50.0,
            "baseline_jobs": 0.0,
            "median_home_value": 25.0,
        },
        directions={
            "job_growth": "higher",
            "high_wage_growth": "higher",
            "baseline_jobs": "higher",
            "median_home_value": "lower",
        },
    )

    assert scored["suitability_score"].notna().all()
    assert ((scored["suitability_score"] >= 0.0) & (scored["suitability_score"] <= 100.0)).all()
    assert sorted(scored["suitability_rank"].tolist()) == [1, 2, 3, 4]

    # Top tract should be 42003010100 (highest job_growth, highest high_wage_growth, moderate home value)
    rank1 = scored.loc[scored["suitability_rank"] == 1, "GEOID"].iloc[0]
    assert rank1 == "42003010100"

    # Tract 42101020200 has NaN median_home_value -> weights renormalize across job_growth (25/75) and high_wage_growth (50/75)
    # job_growth norm = (80 - (-20)) / (120 - (-20)) = 100/140
    # high_wage_growth norm = (60 - (-10)) / (90 - (-10)) = 70/100 = 0.7
    expected_nan_score = round(((25.0 / 75.0) * (100.0 / 140.0) + (50.0 / 75.0) * 0.7) * 100.0, 1)
    actual_nan_score = scored.loc[scored["GEOID"] == "42101020200", "suitability_score"].iloc[0]
    assert actual_nan_score == expected_nan_score

    # Flipping weights to 100% median_home_value (lower is better) puts cheapest tract ($150k) #1
    affordable = score_and_rank_tracts(
        gdf,
        weights={
            "job_growth": 0.0,
            "high_wage_growth": 0.0,
            "baseline_jobs": 0.0,
            "median_home_value": 100.0,
        },
        directions={"median_home_value": "lower"},
    )
    assert affordable.loc[affordable["suitability_rank"] == 1, "GEOID"].iloc[0] == "42101020100"
    # Tract with only NaN on the sole weighted criterion gets 0.0 cleanly (no crash/NaN)
    assert affordable.loc[affordable["GEOID"] == "42101020200", "suitability_score"].iloc[0] == 0.0


def test_all_nan_home_value_column_and_zero_weight_scoring():
    gdf = _make_sample_gdf()
    gdf["median_home_value"] = np.nan

    assert get_metric_bounds(gdf, "median_home_value") is None

    scored = score_and_rank_tracts(gdf, weights=dict.fromkeys(CRITERION_KEYS, 0.0))
    assert scored["suitability_score"].notna().all()
    assert sorted(scored["suitability_rank"].tolist()) == [1, 2, 3, 4]
    assert scored.loc[scored["suitability_rank"] == 1, "GEOID"].iloc[0] == "42003010100"


def test_export_shortlist_csv_contains_required_columns_and_sanitizes_formulas():
    gdf = _make_sample_gdf()
    gdf.loc[gdf.index[0], "tract_display_name"] = "=CMD|' /C calc'!A0"
    gdf.loc[gdf.index[1], "Investment_Rating"] = '+HYPERLINK("http://evil.example")'
    flagged = compute_designation_flags(
        gdf,
        gdf_qct=pd.DataFrame({"GEOID": ["42003010200"]}),
        gdf_oz=pd.DataFrame({"TRACT": ["020200"]}),
    )
    scored = score_and_rank_tracts(flagged).sort_values("suitability_rank")

    shortlist_df = build_shortlist_dataframe(scored)
    assert list(shortlist_df.columns) == list(SHORTLIST_EXPORT_COLUMNS)

    csv_text = export_shortlist_csv(scored)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 4
    assert rows[0]["suitability_rank"] == "1"
    # Formula-injection payloads must be neutralized with a leading apostrophe
    assert rows[0]["tract_display_name"].startswith("'")
    assert any(row["Investment_Rating"].startswith("'") for row in rows)


def test_screener_cache_key_and_geojson_cache_invalidation():
    import app as app_module

    app_module.serialize_base_tracts_geojson.clear()
    gdf = _make_sample_gdf()
    gdf["tract_tooltip_label"] = gdf["tract_display_name"] + " (" + gdf["GEOID"] + ")"

    scored_a = score_and_rank_tracts(gdf, weights=DEFAULT_WEIGHTS, directions=DEFAULT_DIRECTIONS)
    scored_b = score_and_rank_tracts(
        gdf,
        weights={
            "job_growth": 0.0,
            "high_wage_growth": 0.0,
            "baseline_jobs": 0.0,
            "median_home_value": 100.0,
        },
        directions={"median_home_value": "lower"},
    )

    key_a = build_screener_cache_key(screener_enabled=True, weights=DEFAULT_WEIGHTS)
    key_b = build_screener_cache_key(
        screener_enabled=True,
        weights={
            "job_growth": 0.0,
            "high_wage_growth": 0.0,
            "baseline_jobs": 0.0,
            "median_home_value": 100.0,
        },
    )
    assert key_a != key_b

    geoid_key = tuple(gdf["GEOID"].astype(str).tolist())
    with patch.object(
        gpd.GeoDataFrame, "to_json", wraps=gpd.GeoDataFrame.to_json, autospec=True
    ) as mock_to_json:
        payload_a = app_module.serialize_base_tracts_geojson(
            scored_a, geoid_key, "suitability_score", "ts-1", score_cache_key=key_a
        )
        payload_a_cached = app_module.serialize_base_tracts_geojson(
            scored_a, geoid_key, "suitability_score", "ts-1", score_cache_key=key_a
        )
        payload_b = app_module.serialize_base_tracts_geojson(
            scored_b, geoid_key, "suitability_score", "ts-1", score_cache_key=key_b
        )
        assert payload_a == payload_a_cached
        assert payload_a != payload_b
        assert mock_to_json.call_count == 2

    parsed_a = json.loads(payload_a)
    for feat in parsed_a["features"]:
        assert "suitability_score" in feat["properties"]
        assert "suitability_rank" in feat["properties"]


def test_precomputed_rollups_avoid_redundant_shortlist_rebuilds():
    import zipfile

    import tract_screener as ts

    gdf = _make_sample_gdf()
    flagged = compute_designation_flags(
        gdf,
        gdf_qct=pd.DataFrame({"GEOID": ["42003010200"]}),
        gdf_oz=pd.DataFrame({"TRACT": ["020200"]}),
    )
    scored = score_and_rank_tracts(flagged).sort_values("suitability_rank")

    # Baseline outputs without precomputed args
    expected_shortlist = ts.build_shortlist_dataframe(scored, ascii_clean=True)
    expected_county = ts.build_county_summary_dataframe(scored)
    expected_shortlist_csv = ts.export_shortlist_csv(scored)
    expected_county_csv = ts.export_county_summary_csv(scored)

    # Without precomputed args, internal helpers should still build shortlist at most once each
    with patch.object(
        ts, "build_shortlist_dataframe", wraps=ts.build_shortlist_dataframe
    ) as mock_build:
        ts.export_shortlist_decision_pack_zip(scored)
        assert mock_build.call_count == 1
        mock_build.reset_mock()

        ts.export_shortlist_decision_pack_xlsx(scored)
        assert mock_build.call_count == 1
        mock_build.reset_mock()

        ts.build_score_and_data_guide_markdown(scored)
        assert mock_build.call_count == 1

    # With precomputed shortlist_df and county_df, build_shortlist_dataframe must not run again
    with (
        patch.object(
            ts, "build_shortlist_dataframe", wraps=ts.build_shortlist_dataframe
        ) as mock_build,
        patch.object(
            ts, "build_county_summary_dataframe", wraps=ts.build_county_summary_dataframe
        ) as mock_county,
    ):
        reused_county = ts.build_county_summary_dataframe(scored, shortlist_df=expected_shortlist)
        pd.testing.assert_frame_equal(reused_county, expected_county)
        assert mock_build.call_count == 0
        mock_county.reset_mock()

        assert ts.export_shortlist_csv(scored, shortlist_df=expected_shortlist) == (
            expected_shortlist_csv
        )
        assert (
            ts.export_county_summary_csv(
                scored, shortlist_df=expected_shortlist, county_df=expected_county
            )
            == expected_county_csv
        )
        md = ts.build_score_and_data_guide_markdown(
            scored, shortlist_df=expected_shortlist, county_df=expected_county
        )
        assert "4 shortlisted census tracts across 2 Pennsylvania counties" in md

        zip_bytes = ts.export_shortlist_decision_pack_zip(
            scored, shortlist_df=expected_shortlist, county_df=expected_county
        )
        with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
            assert set(zf.namelist()) == {
                "pa_screened_tract_shortlist_clean.csv",
                "pa_county_action_summary.csv",
                "READ_ME_SCORE_AND_DATA_GUIDE.md",
            }
            assert zf.read(
                "pa_screened_tract_shortlist_clean.csv"
            ) == expected_shortlist_csv.encode("utf-8-sig")
            assert zf.read("pa_county_action_summary.csv") == expected_county_csv.encode(
                "utf-8-sig"
            )

        xlsx_bytes = ts.export_shortlist_decision_pack_xlsx(
            scored, shortlist_df=expected_shortlist, county_df=expected_county
        )
        assert len(xlsx_bytes) > 0
        assert mock_build.call_count == 0
        assert mock_county.call_count == 0


def test_decision_pack_xlsx_structure_formulas_and_styles():
    import openpyxl

    import tract_screener as ts

    gdf = _make_sample_gdf()
    flagged = compute_designation_flags(
        gdf,
        gdf_qct=pd.DataFrame({"GEOID": ["42003010200"]}),
        gdf_oz=pd.DataFrame({"TRACT": ["020200"]}),
    )
    scored = score_and_rank_tracts(flagged).sort_values("suitability_rank")

    xlsx_bytes = ts.export_shortlist_decision_pack_xlsx(
        scored, active_filters_summary="Region: Statewide | 4 tracts"
    )
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    assert wb.sheetnames == [
        "Executive_Overview",
        "County_Action_Summary",
        "Screened_Tracts",
        "Score_&_Data_Guide",
    ]

    ws_ov = wb["Executive_Overview"]
    assert ws_ov["A5"].value == "=COUNTA(Screened_Tracts!E2:E5)"
    assert ws_ov["C5"].value == "=COUNTA(County_Action_Summary!C2:C3)"

    ws_cty = wb["County_Action_Summary"]
    assert ws_cty.max_row == 4  # header + 2 counties + total row
    assert ws_cty.auto_filter.ref == "A1:S3"
    assert sum(len(cf.rules) for cf in ws_cty.conditional_formatting) == 2
    assert ws_cty["F4"].value == "=SUM(F2:F3)"
    assert ws_cty["E2"].alignment.wrap_text is True
    assert ws_cty["F2"].alignment.horizontal == "right"

    ws_tr = wb["Screened_Tracts"]
    assert ws_tr.max_row == 5  # header + 4 tracts
    assert ws_tr.auto_filter.ref == "A1:R5"
    assert sum(len(cf.rules) for cf in ws_tr.conditional_formatting) == 1
    assert ws_tr["N2"].alignment.horizontal == "center"
    assert ws_tr["N2"].value in {"Yes", "No"}
    assert ws_tr["B2"].alignment.horizontal == "right"
    assert ws_tr["E2"].value in set(scored["GEOID"])

    # Empty shortlist produces a valid 4-tab workbook without errors
    empty_bytes = ts.export_shortlist_decision_pack_xlsx(pd.DataFrame())
    wb_empty = openpyxl.load_workbook(io.BytesIO(empty_bytes), data_only=False)
    assert wb_empty.sheetnames == wb.sheetnames


def test_criterion_specs_have_plain_language_data_source_labels_and_match_url_defaults():
    from simulation_utils import _SCREENER_DEFAULT_DIRECTIONS, _SCREENER_DEFAULT_WEIGHTS
    from tract_screener import CRITERION_SPECS

    raw_schema_tokens = {
        "COUNTYFP",
        "job_growth",
        "high_wage_growth",
        "baseline_jobs",
        "median_home_value",
    }
    for spec in CRITERION_SPECS:
        label = spec.get("data_source_label", "")
        assert isinstance(label, str) and len(label.strip()) >= 10
        for raw_token in raw_schema_tokens:
            assert raw_token not in label

    assert _SCREENER_DEFAULT_WEIGHTS == DEFAULT_WEIGHTS
    assert _SCREENER_DEFAULT_DIRECTIONS == DEFAULT_DIRECTIONS


def test_build_active_filter_summary_gates_screener_filters_on_screener_enabled():
    from tract_screener import build_active_filter_summary

    county_map = {"003": "Allegheny County", "101": "Philadelphia County"}

    # When screener is disabled, collapsed range/county filters are omitted
    disabled_parts = build_active_filter_summary(
        screener_enabled=False,
        numeric_ranges={"job_growth": (50.0, 200.0)},
        county_fps=["003"],
        county_name_map=county_map,
        filter_by_overlays=False,
        active_overlays=["qct"],
    )
    assert disabled_parts == []

    # When screener is disabled but overlay filtering is active, only overlay rule appears
    overlay_only_parts = build_active_filter_summary(
        screener_enabled=False,
        numeric_ranges={"job_growth": (50.0, 200.0)},
        county_fps=["003"],
        county_name_map=county_map,
        filter_by_overlays=True,
        active_overlays=["qct", "oz"],
        overlay_logic="ANY",
    )
    assert overlay_only_parts == ["Overlays (ANY): HUD QCT, Opportunity Zones"]

    # When screener is enabled, counties, numeric ranges, and overlay rules all appear cleanly
    enabled_parts = build_active_filter_summary(
        screener_enabled=True,
        numeric_ranges={
            "job_growth": (50.0, 200.0),
            "median_home_value": (100000.0, 250000.0),
        },
        county_fps=["003", "101"],
        county_name_map=county_map,
        filter_by_overlays=True,
        active_overlays=["qct"],
        overlay_logic="AND",
        include_missing_home_value=False,
    )
    assert any("Overlays (ALL): HUD QCT" in p for p in enabled_parts)
    assert any("Allegheny County, Philadelphia County" in p for p in enabled_parts)
    assert any("Total Job Growth: +50 to +200" in p for p in enabled_parts)
    assert any(
        "Median Home Value ($): $100,000 to $250,000 (excluding missing ACS)" in p
        for p in enabled_parts
    )
    for part in enabled_parts:
        assert "COUNTYFP" not in part
        assert "job_growth" not in part
        assert "median_home_value" not in part


def test_app_sidebar_screener_controls_plain_labels_and_url_sync_wiring():
    from pathlib import Path

    app_source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")

    # Plain labels: no raw COUNTYFP in county filter and no spec["key"] in Primary Data Field
    assert "Filter by County (COUNTYFP)" not in app_source
    assert '"Filter by County"' in app_source
    assert '"Primary Data Field": spec["data_source_label"]' in app_source
    assert '"Primary Data Field": spec["key"]' not in app_source

    # Vertically stacked weight sliders & direction selectboxes (no cramped [3, 2] columns)
    assert "st.columns([3, 2])" not in app_source

    # Conflicting sidebar controls disabled when screener_active is True
    assert 'key="econ_base_metric",\n        disabled=screener_active,' in app_source
    assert "disabled=screener_active," in app_source
    assert "Total Job Growth Range" in app_source

    # Custom screener filters gated on screener_enabled
    assert (
        "active_screener_ranges = screener_numeric_ranges if screener_enabled else {}" in app_source
    )
    assert "active_screener_counties = screener_counties if screener_enabled else []" in app_source
    assert "has_custom_screener_filters" not in app_source

    # Both encode_scenario_url_state calls pass screener state and occur after screener widgets
    assert app_source.count("screener_enabled=screener_enabled,") >= 2
    assert app_source.count("screener_overlay_logic=overlay_logic,") >= 2
    screener_widget_pos = app_source.index('key="screener_enabled"')
    first_url_sync_pos = app_source.index("url_state = encode_scenario_url_state(")
    assert first_url_sync_pos > screener_widget_pos
