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

    def test_detect_tract_osm_features_filters_by_spatial_index(self):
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
        assert app.detect_tract_osm_features(infra, pgh_geom) == ["Clinic", "Hospital"]

    def test_detect_and_count_tract_osm_features_uses_catchment_ring_when_active(self):
        gdf = _make_sample_tracts()
        pgh_geom = gdf.loc[gdf["GEOID"] == "42003010300", "geometry"].iloc[0]
        # Buffer covers nearby neighbor amenity outside pgh_geom, but excludes Philadelphia
        ring_geom = pgh_geom.buffer(0.05)
        infra = gpd.GeoDataFrame(
            {
                "GEOID": ["42003010300", "42003010400", "42003010400", "42101000100"],
                "amenity": ["hospital", "supermarket", "hospital", "bank"],
                "healthcare": [None, None, None, None],
                "shop": [None, None, None, None],
            },
            geometry=[
                Point(-80.00, 40.44),  # Inside host tract
                Point(-79.95, 40.44),  # Outside host tract, inside ring
                Point(-79.94, 40.44),  # Outside host tract, inside ring
                Point(-75.18, 39.96),  # Far away in Philadelphia
            ],
            crs="EPSG:4326",
        )
        # Single-tract scope filters strictly to primary_geoid
        assert app.detect_tract_osm_features(infra, pgh_geom, primary_geoid="42003010300") == [
            "Hospital"
        ]
        # Ring scope bypasses primary_geoid filter and intersects ring_geom
        assert app.detect_tract_osm_features(
            infra, pgh_geom, primary_geoid="42003010300", catchment_geom=ring_geom
        ) == ["Hospital", "Supermarket"]
        assert app.count_tract_osm_features(
            infra, pgh_geom, primary_geoid="42003010300", catchment_geom=ring_geom
        ) == [("Hospital", 2), ("Supermarket", 1)]

    def test_add_trade_area_ring_layer_adds_dashed_teal_geojson_only_for_ring_scope(self):
        import folium

        gdf = _make_sample_tracts()
        pgh_geom = gdf.loc[gdf["GEOID"] == "42003010300", "geometry"].iloc[0]
        ring_geom = pgh_geom.buffer(0.05)

        m_single = folium.Map(location=[40.44, -79.99], zoom_start=12)
        assert (
            app._add_trade_area_ring_layer(
                m_single, {"is_ring": False, "ring_geometry": None, "scope_label": "Selected Tract"}
            )
            is False
        )

        m_ring = folium.Map(location=[40.44, -79.99], zoom_start=12)
        added = app._add_trade_area_ring_layer(
            m_ring,
            {
                "is_ring": True,
                "ring_geometry": ring_geom,
                "scope_label": "3-Mile Ring",
                "tract_count": 12,
            },
        )
        assert added is True
        geojson_children = [
            child for child in m_ring._children.values() if isinstance(child, folium.GeoJson)
        ]
        assert len(geojson_children) == 1
        assert geojson_children[0].layer_name == "3-Mile Ring Trade Area (12 tracts)"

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
