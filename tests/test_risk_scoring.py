import ast
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def _load_app_functions(*names, extra_globals=None):
    source = APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_PATH))
    selected_nodes = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(selected_nodes) == len(names), f"Missing functions in app.py: {names}"
    module_ast = ast.Module(body=selected_nodes, type_ignores=[])
    namespace = {"np": np, "pd": pd, "gpd": gpd}
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(module_ast, str(APP_PATH), "exec"), namespace)
    return {name: namespace[name] for name in names}


score_investment_risk = _load_app_functions("score_investment_risk")["score_investment_risk"]


def _make_gdf(rows):
    df = pd.DataFrame(rows)
    if df.empty:
        return gpd.GeoDataFrame(df, geometry=[], crs="EPSG:4326")
    geom = [Point(-79.99 + i * 0.001, 40.44) for i in range(len(df))]
    return gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")


def _legacy_score_investment_risk(gdf_mapped, gdf_qct, gdf_oz):
    qct_ids = (
        set(gdf_qct["GEOID"].astype(str))
        if not gdf_qct.empty and "GEOID" in gdf_qct.columns
        else set()
    )
    oz_ids = (
        set(gdf_oz["TRACT"].astype(str))
        if not gdf_oz.empty and "TRACT" in gdf_oz.columns
        else set()
    )
    high_wage_threshold = np.percentile(gdf_mapped["high_wage_growth"].dropna(), 75)

    def evaluate_investment_risk(row):
        geoid, growth, high_wage = str(row["GEOID"]), row["job_growth"], row["high_wage_growth"]
        is_distressed = (
            (geoid in qct_ids) or (geoid in oz_ids) or any(geoid.endswith(t) for t in oz_ids)
        )
        job_str, hw_str = (
            f"Net job change: {int(growth):+d}",
            f"High-Wage change: {int(high_wage):+d}",
        )
        if growth <= -30:
            return f"⚠️ Severely Disadvantaged | {job_str} | {hw_str}."
        elif is_distressed:
            return (
                f"🔴 High-Risk / Caution | {job_str} | {hw_str}."
                if growth < -10
                else f"🟡 Distressed / Stagnant | {job_str} | {hw_str}."
                if growth < 20
                else f"🟢 Distressed / High-Growth | {job_str} | {hw_str}."
            )
        else:
            return (
                f"🌟 High Opportunity Hub | {job_str} | {hw_str}."
                if (high_wage >= high_wage_threshold and growth > 10)
                else f"⚠️ Declining Standard Tract | {job_str} | {hw_str}."
                if growth < -10
                else f"⚪ Stable | {job_str} | {hw_str}."
            )

    out = gdf_mapped.copy()
    out["Investment_Rating"] = out.apply(evaluate_investment_risk, axis=1)
    high_opp = out[out["Investment_Rating"].str.contains("High Opportunity", na=False)].copy()
    high_risk = out[out["Investment_Rating"].str.contains("High-Risk", na=False)].copy()
    return out, high_opp, high_risk


def test_all_seven_rating_branches_and_subsets():
    # 75th percentile of high_wage_growth = [0, 5, 10, 15, 20, 25, 100] is 22.5
    gdf_mapped = _make_gdf(
        [
            # 1. Severely Disadvantaged (growth <= -30, even when distressed)
            {"GEOID": "42003000100", "job_growth": -30.0, "high_wage_growth": 0.0},
            # 2. High-Risk / Caution (distressed via QCT, -30 < growth < -10)
            {"GEOID": "42003000200", "job_growth": -15.7, "high_wage_growth": 5.2},
            # 3. Distressed / Stagnant (distressed via exact OZ, -10 <= growth < 20)
            {"GEOID": "42003000300", "job_growth": -10.0, "high_wage_growth": 10.0},
            # 4. Distressed / High-Growth (distressed via OZ suffix, growth >= 20)
            {"GEOID": "42003000400", "job_growth": 20.0, "high_wage_growth": 15.0},
            # 5. High Opportunity Hub (non-distressed, high_wage >= p75 and growth > 10)
            {"GEOID": "42003000500", "job_growth": 11.0, "high_wage_growth": 100.0},
            # 6. Declining Standard Tract (non-distressed, -30 < growth < -10)
            {"GEOID": "42003000600", "job_growth": -11.0, "high_wage_growth": 20.0},
            # 7. Stable (non-distressed, growth == 0)
            {"GEOID": "42003000700", "job_growth": 0.0, "high_wage_growth": 25.0},
        ]
    )
    gdf_qct = _make_gdf([{"GEOID": "42003000100"}, {"GEOID": "42003000200"}])
    gdf_oz = _make_gdf([{"TRACT": "42003000300"}, {"TRACT": "000400"}])

    scored, gdf_high_opp, gdf_high_risk = score_investment_risk(gdf_mapped, gdf_qct, gdf_oz)

    expected = [
        "⚠️ Severely Disadvantaged | Net job change: -30 | High-Wage change: +0.",
        "🔴 High-Risk / Caution | Net job change: -15 | High-Wage change: +5.",
        "🟡 Distressed / Stagnant | Net job change: -10 | High-Wage change: +10.",
        "🟢 Distressed / High-Growth | Net job change: +20 | High-Wage change: +15.",
        "🌟 High Opportunity Hub | Net job change: +11 | High-Wage change: +100.",
        "⚠️ Declining Standard Tract | Net job change: -11 | High-Wage change: +20.",
        "⚪ Stable | Net job change: +0 | High-Wage change: +25.",
    ]
    assert scored["Investment_Rating"].tolist() == expected
    assert gdf_high_opp["GEOID"].tolist() == ["42003000500"]
    assert gdf_high_risk["GEOID"].tolist() == ["42003000200"]
    # Input GeoDataFrame must not be mutated
    assert "Investment_Rating" not in gdf_mapped.columns


def test_oz_suffix_matching_and_empty_string_guard():
    gdf_mapped = _make_gdf(
        [
            {
                "GEOID": "42003010300",
                "job_growth": 25,
                "high_wage_growth": 5,
            },  # matches 6-char suffix
            {
                "GEOID": "42101009901",
                "job_growth": 25,
                "high_wage_growth": 5,
            },  # matches 4-char suffix
            {
                "GEOID": "42003099999",
                "job_growth": 25,
                "high_wage_growth": 5,
            },  # no match (empty string ignored)
            {
                "GEOID": "999",
                "job_growth": 25,
                "high_wage_growth": 5,
            },  # shorter than OZ token -> no match
        ]
    )
    gdf_qct = gpd.GeoDataFrame()
    gdf_oz = _make_gdf(
        [
            {"TRACT": "010300"},
            {"TRACT": "9901"},
            {"TRACT": ""},
            {"TRACT": None},
            {"TRACT": "42003000999"},
        ]
    )

    scored, _, _ = score_investment_risk(gdf_mapped, gdf_qct, gdf_oz)
    ratings = scored["Investment_Rating"].tolist()

    assert ratings[0].startswith("🟢 Distressed / High-Growth")
    assert ratings[1].startswith("🟢 Distressed / High-Growth")
    assert ratings[2].startswith("🌟 High Opportunity Hub")
    assert ratings[3].startswith("🌟 High Opportunity Hub")


def test_empty_and_missing_column_inputs():
    gdf_mapped = _make_gdf(
        [
            {"GEOID": "42003010300", "job_growth": -20, "high_wage_growth": 0},
            {"GEOID": "42003010400", "job_growth": 50, "high_wage_growth": 40},
        ]
    )

    # Empty QCT and OZ GeoDataFrames
    scored_empty, opp_empty, risk_empty = score_investment_risk(
        gdf_mapped, gpd.GeoDataFrame(), gpd.GeoDataFrame()
    )
    assert scored_empty["Investment_Rating"].tolist() == [
        "⚠️ Declining Standard Tract | Net job change: -20 | High-Wage change: +0.",
        "🌟 High Opportunity Hub | Net job change: +50 | High-Wage change: +40.",
    ]
    assert opp_empty["GEOID"].tolist() == ["42003010400"]
    assert risk_empty.empty

    # Missing GEOID / TRACT columns
    bad_qct = _make_gdf([{"OTHER": "42003010300"}])
    bad_oz = _make_gdf([{"OTHER": "010300"}])
    scored_missing, _, _ = score_investment_risk(gdf_mapped, bad_qct, bad_oz)
    assert (
        scored_missing["Investment_Rating"].tolist() == scored_empty["Investment_Rating"].tolist()
    )

    # Empty gdf_mapped
    empty_mapped = gpd.GeoDataFrame(
        columns=["GEOID", "job_growth", "high_wage_growth", "geometry"],
        geometry="geometry",
        crs="EPSG:4326",
    )
    scored_none, opp_none, risk_none = score_investment_risk(empty_mapped, gdf_mapped, gdf_mapped)
    assert scored_none.empty
    assert "Investment_Rating" in scored_none.columns
    assert opp_none.empty
    assert risk_none.empty


def test_exact_parity_with_legacy_on_synthetic_pa_dataset():
    rng = np.random.default_rng(42)
    n_tracts = 3445
    geoids = [f"42{i:09d}" for i in range(n_tracts)]
    gdf_mapped = _make_gdf(
        {
            "GEOID": geoids,
            "job_growth": rng.integers(-60, 80, size=n_tracts).astype(float),
            "high_wage_growth": rng.integers(-20, 50, size=n_tracts).astype(float),
        }
    )
    qct_sample = rng.choice(geoids, size=800, replace=False)
    oz_sample = rng.choice(geoids, size=300, replace=False)
    # Mix full 11-char GEOIDs and 6-char tract suffixes in OZ
    oz_tokens = [g if idx % 2 == 0 else g[-6:] for idx, g in enumerate(oz_sample)]

    gdf_qct = _make_gdf({"GEOID": qct_sample})
    gdf_oz = _make_gdf({"TRACT": oz_tokens})

    vec_scored, vec_opp, vec_risk = score_investment_risk(gdf_mapped, gdf_qct, gdf_oz)
    leg_scored, leg_opp, leg_risk = _legacy_score_investment_risk(gdf_mapped, gdf_qct, gdf_oz)

    assert vec_scored["Investment_Rating"].tolist() == leg_scored["Investment_Rating"].tolist()
    assert vec_opp["GEOID"].tolist() == leg_opp["GEOID"].tolist()
    assert vec_risk["GEOID"].tolist() == leg_risk["GEOID"].tolist()


def test_load_scored_core_data_calls_static_loaders_and_scores():
    from unittest.mock import patch

    import app

    app.load_scored_core_data.clear()
    sample_tracts = _make_gdf(
        [
            {
                "GEOID": "42003000100",
                "job_growth": -15.0,
                "high_wage_growth": 0.0,
                "baseline_jobs": 500.0,
            },
            {
                "GEOID": "42003000200",
                "job_growth": 30.0,
                "high_wage_growth": 40.0,
                "baseline_jobs": 1200.0,
            },
        ]
    )
    sample_acs = {
        "status": "live",
        "data": pd.DataFrame(
            {"GEOID": ["42003000100", "42003000200"], "acs_home_value": [210000.0, 340000.0]}
        ),
        "loaded_at": "2026-12-28 18:00 UTC",
        "error": None,
    }
    sample_qct = _make_gdf([{"GEOID": "42003000100"}])
    sample_oz = gpd.GeoDataFrame()
    calls = []

    def fake_load_census(xwalk_url, start_wac_url, end_wac_url, tiger_tract_url):
        calls.append(("census", xwalk_url, start_wac_url, end_wac_url, tiger_tract_url))
        return sample_tracts, "2026-12-28 18:00 UTC"

    def fake_load_acs(acs_api_url, acs_year, timeout_seconds=15, has_api_key=False, _api_key=""):
        calls.append(("acs", acs_api_url, acs_year, timeout_seconds, has_api_key, _api_key))
        return sample_acs

    def fake_load_federal(layer_type, service_url):
        calls.append(("federal", layer_type, service_url))
        return (
            sample_qct if layer_type == "QCT" else sample_oz
        ), f"2026-12-28 18:0{1 if layer_type == 'QCT' else 2} UTC"

    with (
        patch.object(app, "load_census_data", side_effect=fake_load_census),
        patch.object(app, "load_acs_home_values", side_effect=fake_load_acs),
        patch.object(app, "load_federal_boundaries", side_effect=fake_load_federal),
    ):
        (
            gdf_scored,
            gdf_qct,
            gdf_oz,
            gdf_high_opp,
            gdf_high_risk,
            acs_result,
            timestamps,
        ) = app.load_scored_core_data(
            "https://example.org/xwalk",
            "https://example.org/wac_start",
            "https://example.org/wac_end",
            "https://example.org/tiger",
            "https://example.org/acs",
            "2023",
            15,
            True,
            "https://example.org/qct",
            "https://example.org/oz",
            _api_key="secret",
        )

    assert len(calls) == 4
    assert set(calls) == {
        (
            "census",
            "https://example.org/xwalk",
            "https://example.org/wac_start",
            "https://example.org/wac_end",
            "https://example.org/tiger",
        ),
        ("acs", "https://example.org/acs", "2023", 15, True, "secret"),
        ("federal", "QCT", "https://example.org/qct"),
        ("federal", "OZ", "https://example.org/oz"),
    }
    assert "Investment_Rating" in gdf_scored.columns
    assert "baseline_home_value" in gdf_scored.columns
    assert gdf_qct is sample_qct
    assert gdf_oz is sample_oz
    assert acs_result is sample_acs
    assert timestamps == {
        "census": "2026-12-28 18:00 UTC",
        "qct": "2026-12-28 18:01 UTC",
        "oz": "2026-12-28 18:02 UTC",
    }
    assert gdf_high_opp["GEOID"].tolist() == ["42003000200"]
    assert gdf_high_risk["GEOID"].tolist() == ["42003000100"]
