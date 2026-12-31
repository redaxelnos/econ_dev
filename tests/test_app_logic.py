import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402


def _make_sample_tracts() -> gpd.GeoDataFrame:
    p1 = Polygon([(-80.02, 40.42), (-79.98, 40.42), (-79.98, 40.46), (-80.02, 40.46)])
    p2 = Polygon([(-75.20, 39.94), (-75.16, 39.94), (-75.16, 39.98), (-75.20, 39.98)])
    p3 = Polygon([(-76.90, 40.26), (-76.86, 40.26), (-76.86, 40.30), (-76.90, 40.30)])
    return gpd.GeoDataFrame(
        {
            "GEOID": ["42101000100", "42003010300", "42043020100"],
            "NAMELSAD": ["Census Tract 1", None, ""],
            "NAME": ["1", "103", None],
        },
        geometry=[p2, p1, p3],
        crs="EPSG:4326",
    )


class TestTractLookupAndFlyTo:
    def test_build_tract_lookup_sorts_and_falls_back_when_namelsad_missing(self):
        gdf = _make_sample_tracts()
        options, labels = app.build_tract_lookup(gdf)

        assert options == ["42003010300", "42043020100", "42101000100"]
        assert labels["42101000100"] == "42101000100 — Census Tract 1"
        assert labels["42003010300"] == "42003010300 — Tract 103"
        assert labels["42043020100"] == "42043020100"

    def test_build_tract_lookup_without_namelsad_or_name_columns(self):
        p1 = Polygon([(-80.02, 40.42), (-79.98, 40.42), (-79.98, 40.46), (-80.02, 40.46)])
        gdf = gpd.GeoDataFrame({"GEOID": ["42003010300"]}, geometry=[p1], crs="EPSG:4326")
        options, labels = app.build_tract_lookup(gdf)
        assert options == ["42003010300"]
        assert labels["42003010300"] == "42003010300"

    def test_build_tract_lookup_empty_or_none(self):
        assert app.build_tract_lookup(None) == ([], {})
        assert app.build_tract_lookup(gpd.GeoDataFrame()) == ([], {})

    def test_resolve_tract_fly_to_returns_centroid_and_zoom_14(self):
        gdf = _make_sample_tracts()
        center, zoom = app.resolve_tract_fly_to(gdf, "42003010300")
        assert zoom == 14
        assert center is not None
        assert center[0] == pytest.approx(40.44, abs=1e-6)
        assert center[1] == pytest.approx(-80.00, abs=1e-6)

    def test_resolve_tract_fly_to_missing_geoid_returns_none(self):
        gdf = _make_sample_tracts()
        assert app.resolve_tract_fly_to(gdf, "99999999999") == (None, None)
        assert app.resolve_tract_fly_to(gpd.GeoDataFrame(), "42003010300") == (None, None)


class TestComputeIOImpact:
    def test_default_io_matrix_summation_and_tod_synergy(self):
        anchors = [
            "Medium / Regional-Scale Hospital / Medical Center",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
        ]
        res = app.compute_io_impact(
            anchors,
            app.IO_MATRIX,
            overrides=None,
            base_jobs=1000,
            base_home_value=200000,
        )

        # Baseline sums: capex=150+120=270, const=400+400=800,
        # direct=300+150=450, indirect=120+60=180, induced=150+90=240,
        # retail=75+200=275, tax=3.5M+1.5M=5.0M, housing=0.08+0.08=0.16
        assert res["synergy_active"] is True
        assert res["synergy_multiplier"] == 1.25
        assert res["tot_capex"] == pytest.approx(270.0)
        assert res["tot_const"] == 800
        assert res["tot_direct"] == int(450 * 1.25)
        assert res["tot_indirect"] == int(180 * 1.25)
        assert res["tot_induced"] == int(240 * 1.25)
        assert res["tot_retail"] == int(275 * 1.25)
        assert res["tot_tax"] == int(5000000 * 1.25)
        assert res["tot_housing_pct"] == pytest.approx(0.16 * 1.25)

        expected_primary_jobs = (
            res["tot_direct"]
            + res["tot_indirect"] * 0.40
            + res["tot_induced"] * 0.40
            + res["tot_retail"] * 0.40
        )
        expected_halo_jobs = (
            res["tot_indirect"] * 0.60 + res["tot_induced"] * 0.60 + res["tot_retail"] * 0.60
        )
        assert res["primary_jobs_created"] == pytest.approx(expected_primary_jobs)
        assert res["primary_proj_jobs"] == pytest.approx(1000 + expected_primary_jobs)
        assert res["primary_proj_val"] == pytest.approx(200000 * (1 + 0.20))
        assert res["halo_total_jobs"] == pytest.approx(expected_halo_jobs)
        assert res["halo_tax"] == pytest.approx(res["tot_tax"] * 0.35)

    def test_custom_capex_scales_construction_proportionally(self):
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]
        # Baseline: capex=150, const=400, direct=300, indirect=120
        res = app.compute_io_impact(
            anchors,
            app.IO_MATRIX,
            overrides={"capex": 300.0},
            base_jobs=1000,
            base_home_value=200000,
        )
        assert res["tot_capex"] == pytest.approx(300.0)
        assert res["tot_const"] == 800  # 400 * (300 / 150)
        assert res["tot_direct"] == 300
        assert res["tot_indirect"] == 120
        assert res["tot_induced"] == 150
        assert res["tot_tax"] == 3500000

    def test_custom_direct_jobs_scales_secondary_metrics_proportionally(self):
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]
        # Baseline: capex=150, const=400, direct=300, indirect=120, induced=150, retail=75, tax=3.5M, housing=0.08
        res = app.compute_io_impact(
            anchors,
            app.IO_MATRIX,
            overrides={"direct": 600},
            base_jobs=1000,
            base_home_value=200000,
        )
        assert res["tot_capex"] == pytest.approx(150.0)
        assert res["tot_const"] == 400
        assert res["tot_direct"] == 600
        assert res["tot_indirect"] == 240
        assert res["tot_induced"] == 300
        assert res["tot_retail"] == 150
        assert res["tot_tax"] == 7000000
        assert res["tot_housing_pct"] == pytest.approx(0.16)

    def test_multiplier_scale_override_math(self):
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]
        res = app.compute_io_impact(
            anchors,
            app.IO_MATRIX,
            overrides={"multiplier_scale": 1.5},
            base_jobs=1000,
            base_home_value=200000,
        )
        assert res["multiplier_scale"] == pytest.approx(1.5)
        assert res["tot_capex"] == pytest.approx(150.0)
        assert res["tot_const"] == 400
        assert res["tot_direct"] == 300
        assert res["tot_indirect"] == 180  # 120 * 1.5
        assert res["tot_induced"] == 225  # 150 * 1.5
        assert res["tot_retail"] == 112  # int(75 * 1.5)
        assert res["tot_tax"] == 5250000  # 3.5M * 1.5
        assert res["tot_housing_pct"] == pytest.approx(0.12)  # 0.08 * 1.5

    def test_zero_baseline_avoids_division_by_zero(self):
        custom_matrix = {
            "Zero Baseline Anchor": {
                "capex": 0,
                "const": 50,
                "direct": 0,
                "indirect": 20,
                "induced": 10,
                "tax": 100000,
                "retail": 5,
                "housing": 0.02,
            }
        }
        res = app.compute_io_impact(
            ["Zero Baseline Anchor"],
            custom_matrix,
            overrides={"capex": 25.0, "direct": 40, "multiplier_scale": 2.0},
            base_jobs=500,
            base_home_value=150000,
        )
        assert res["tot_capex"] == pytest.approx(25.0)
        assert res["tot_const"] == 0
        assert res["tot_direct"] == 40
        assert res["tot_indirect"] == 0
        assert res["tot_induced"] == 0
        assert res["tot_retail"] == 0
        assert res["tot_tax"] == 0
        assert res["tot_housing_pct"] == pytest.approx(0.0)

    def test_empty_anchors_ignores_stale_overrides(self):
        res = app.compute_io_impact(
            [],
            app.IO_MATRIX,
            overrides={"capex": 999.0, "direct": 500, "multiplier_scale": 2.5},
            base_jobs=1200,
            base_home_value=250000,
        )
        assert res["tot_capex"] == 0.0
        assert res["tot_const"] == 0
        assert res["tot_direct"] == 0
        assert res["primary_jobs_created"] == 0.0
        assert res["primary_proj_jobs"] == pytest.approx(1200.0)
        assert res["primary_proj_val"] == pytest.approx(250000.0)
        assert res["halo_total_jobs"] == 0.0

    def test_reset_to_defaults_clears_only_target_tract_and_restores_baseline(self):
        anchors = ["Small / Community-Scale Hospital / Medical Center"]
        overrides_store = {
            "42003010300": {"capex": 45.0, "direct": 150, "multiplier_scale": 2.0},
            "42101000100": {"capex": 30.0, "direct": 100, "multiplier_scale": 1.5},
        }

        overridden = app.compute_io_impact(
            anchors,
            app.IO_MATRIX,
            overrides=overrides_store.get("42003010300"),
        )
        assert overridden["tot_capex"] == pytest.approx(45.0)
        assert overridden["tot_direct"] == 150

        app.reset_tract_overrides(overrides_store, "42003010300")
        assert "42003010300" not in overrides_store
        assert "42101000100" in overrides_store

        restored = app.compute_io_impact(
            anchors,
            app.IO_MATRIX,
            overrides=overrides_store.get("42003010300"),
        )
        baseline = app.compute_io_impact(anchors, app.IO_MATRIX, overrides=None)
        assert restored == baseline
        assert app.compute_baseline_io_totals(anchors, app.IO_MATRIX) == {
            "capex": 15.0,
            "direct": 50,
        }


class TestFilterCompanionTractTable:
    @staticmethod
    def _make_sample_table() -> pd.DataFrame:
        return pd.DataFrame(
            {
                "tract_display_name": [
                    "Allegheny County — Census Tract 103",
                    "Philadelphia County — Census Tract [1] (Center)",
                    "Dauphin County — Tract .* Special (a+)+$",
                    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!",
                ],
                "GEOID": [
                    "42003010300",
                    "42101000100",
                    "42043020100",
                    "42043020200",
                ],
                "Investment_Rating": [
                    "High Opportunity",
                    "High-Risk (Watch)",
                    "Distressed",
                    "Stable",
                ],
            }
        )

    def test_empty_and_whitespace_queries_bypass_filtering(self):
        df = self._make_sample_table()
        assert len(app.filter_companion_tract_table(df, "")) == len(df)
        assert len(app.filter_companion_tract_table(df, "   \t\n  ")) == len(df)
        assert app.filter_companion_tract_table(pd.DataFrame(), "allegheny").empty

    def test_case_insensitive_literal_matching_across_three_columns(self):
        df = self._make_sample_table()

        by_name = app.filter_companion_tract_table(df, "  ALLEGHENY  ")
        assert list(by_name["GEOID"]) == ["42003010300"]

        by_geoid = app.filter_companion_tract_table(df, "42101000")
        assert list(by_geoid["GEOID"]) == ["42101000100"]

        by_rating = app.filter_companion_tract_table(df, "distressed")
        assert list(by_rating["GEOID"]) == ["42043020100"]

    @pytest.mark.parametrize(
        ("query", "expected_geoids"),
        [
            ("[", ["42101000100"]),
            ("(", ["42101000100", "42043020100"]),
            (".*", ["42043020100"]),
            ("(a+)+$", ["42043020100"]),
        ],
    )
    def test_regex_metacharacters_match_literally_without_re_error(self, query, expected_geoids):
        df = self._make_sample_table()
        filtered = app.filter_companion_tract_table(df, query)
        assert list(filtered["GEOID"]) == expected_geoids

    def test_tract_table_search_max_chars_is_bounded(self):
        assert isinstance(app.TRACT_TABLE_SEARCH_MAX_CHARS, int)
        assert 1 <= app.TRACT_TABLE_SEARCH_MAX_CHARS <= 200


class TestSpatialIndexAndVectorizedMapHelpers:
    def test_find_clicked_tract_geoid_selects_expected_tract(self):
        gdf = _make_sample_tracts()
        assert app.find_clicked_tract_geoid(gdf, 40.44, -80.00) == "42003010300"
        assert app.find_clicked_tract_geoid(gdf, 39.96, -75.18) == "42101000100"
        assert app.find_clicked_tract_geoid(gdf, 42.00, -78.00) is None

    def test_extract_tract_osm_amenities_filters_by_spatial_index(self):
        gdf = _make_sample_tracts()
        pgh_geom = gdf.loc[gdf["GEOID"] == "42003010300", "geometry"].iloc[0]
        infra = gpd.GeoDataFrame(
            {
                "amenity": ["hospital", None, "bank"],
                "healthcare": [None, "clinic", None],
                "shop": [None, None, None],
            },
            geometry=[
                Point(-80.00, 40.44),
                Point(-79.99, 40.43),
                Point(-75.18, 39.96),
            ],
            crs="EPSG:4326",
        )
        assert app.extract_tract_osm_amenities(infra, pgh_geom) == ["Clinic", "Hospital"]

    def test_build_permit_heatmap_points_returns_lat_lng_cost_rows(self):
        permits = gpd.GeoDataFrame(
            {"cost": [100000.0, 250000.0]},
            geometry=[Point(-80.00, 40.44), Point(-79.98, 40.45)],
            crs="EPSG:4326",
        )
        assert app.build_permit_heatmap_points(permits) == [
            [40.44, -80.00, 100000.0],
            [40.45, -79.98, 250000.0],
        ]

    def test_build_scoped_tract_display_names_scopes_to_target_geoids(self):
        gdf = _make_sample_tracts()
        gdf["tract_display_name"] = [
            "Philadelphia County — Census Tract 1",
            "Allegheny County — Census Tract 103",
            "Dauphin County — Census Tract 201",
        ]
        targets = app.resolve_scenario_export_geoids({}, "42003010300", scope="all")
        assert targets == ["42003010300"]
        scoped = app.build_scoped_tract_display_names(
            gdf,
            targets,
            fallback_names={"42003010300": "Allegheny County — Census Tract 103"},
        )
        assert scoped == {"42003010300": "Allegheny County — Census Tract 103"}
