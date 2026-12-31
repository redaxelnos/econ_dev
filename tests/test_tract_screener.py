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
