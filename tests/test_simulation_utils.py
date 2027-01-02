import base64
import csv
import io
import json
import time
import zlib
from unittest.mock import patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.errors import GEOSException
from shapely.geometry import Point, Polygon

from scenario_snapshots import compute_scenario_portfolio
from simulation_utils import (
    ANALYSIS_MODE_OPTIONS,
    BASE_METRIC_OPTIONS,
    DEFAULT_HALO_CAPTURE,
    FEATURE_OPTIONS,
    IO_MATRIX,
    MAX_DECOMPRESSED_MODS_BYTES,
    MAX_LOCAL_CAPTURE,
    MAX_MODS_ENTRIES,
    MAX_MODS_PARAM_LENGTH,
    MAX_URL_HYDRATION_WARNINGS,
    MAX_URL_QUERY_LENGTH,
    MIN_LOCAL_CAPTURE,
    TRADE_AREA_RING_RADIUS_METERS,
    TRADE_AREA_SCOPE_OPTIONS,
    _decompress_mods_payload,
    apply_hydrated_screener_state,
    apply_recommended_anchor,
    build_economic_indicator_summary_df,
    build_fiscal_impact_summary_df,
    build_halo_breakdown_df,
    build_incentive_roi_comparison_df,
    build_io_breakdown_df,
    build_permit_heatmap_points,
    build_phase_timeline_df,
    build_scenario_export_records,
    build_scoped_tract_display_names,
    build_sensitivity_summary_df,
    build_spillover_spatial_lookup,
    clamp_value,
    compute_multi_tract_spillover,
    compute_percentile_bounds,
    compute_preset_baseline_totals,
    compute_sensitivity_band,
    compute_spillover_halo,
    compute_tract_io_projection,
    compute_trade_area_catchment,
    decode_scenario_url_state,
    encode_scenario_url_state,
    export_scenario_csv,
    export_scenario_html_brief,
    export_scenario_json,
    extract_tract_osm_amenities,
    filter_counterfactual_tracts,
    find_clicked_tract_geoid,
    get_memoized_scenario_exports,
    recommend_tract_anchors,
    resolve_region_geoid,
    resolve_scenario_export_geoids,
    sanitize_csv_cell,
    sanitize_dataframe_for_csv,
    sanitize_tract_overrides,
    validate_hydrated_geoids,
)


def _make_sample_gdf() -> gpd.GeoDataFrame:
    """Create a small synthetic PA GeoDataFrame with Pittsburgh and Philadelphia tracts."""
    pgh_poly = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
    pgh_neighbor = Polygon([(-79.97, 40.42), (-79.92, 40.42), (-79.92, 40.46), (-79.97, 40.46)])
    phl_poly = Polygon([(-75.19, 39.93), (-75.14, 39.93), (-75.14, 39.97), (-75.19, 39.97)])
    phl_neighbor = Polygon([(-75.14, 39.93), (-75.09, 39.93), (-75.09, 39.97), (-75.14, 39.97)])

    return gpd.GeoDataFrame(
        {
            "GEOID": ["42003010300", "42003010400", "42101000100", "42101000200"],
            "NAMELSAD": [
                "Census Tract 103",
                "Census Tract 104",
                "Census Tract 1",
                "Census Tract 2",
            ],
            "C000_21": [2000, 400, 3500, 900],
            "job_growth": [50, -40, 120, 10],
            "high_wage_growth": [30, -15, 80, 5],
            "baseline_home_value": [250000.0, 160000.0, 320000.0, 210000.0],
        },
        geometry=[pgh_poly, pgh_neighbor, phl_poly, phl_neighbor],
        crs="EPSG:4326",
    )


class TestPercentileClipping:
    def test_bounds_use_5th_and_95th_percentiles_not_extremes(self):
        values = pd.Series([-10000, *range(-50, 51), 50000])
        vmin, vmax = compute_percentile_bounds(values)
        expected_p5, expected_p95 = np.percentile(values, [5, 95])
        assert vmin == pytest.approx(expected_p5)
        assert vmax == pytest.approx(expected_p95)
        assert vmin > -10000
        assert vmax < 50000

    def test_constant_series_expands_vmax(self):
        vmin, vmax = compute_percentile_bounds(pd.Series([10, 10, 10]))
        assert vmin == 10.0
        assert vmax == 11.0

    def test_clamp_value_clamps_outliers_and_handles_missing(self):
        assert clamp_value(-5000, -40.0, 40.0) == -40.0
        assert clamp_value(99999, -40.0, 40.0) == 40.0
        assert clamp_value(12.5, -40.0, 40.0) == 12.5
        assert clamp_value(None, -40.0, 40.0) is None
        assert clamp_value(np.nan, -40.0, 40.0) is None


class TestRegionAndTractResolution:
    def test_resolve_region_geoid_containing_polygon(self):
        gdf = _make_sample_gdf()
        # Philadelphia center inside 42101000100
        assert resolve_region_geoid(gdf, [39.9526, -75.1652]) == "42101000100"
        # Pittsburgh center inside 42003010300
        assert resolve_region_geoid(gdf, [40.4406, -79.9959]) == "42003010300"

    def test_resolve_region_geoid_falls_back_to_nearest_centroid(self):
        gdf = _make_sample_gdf()
        # Point slightly east of Philadelphia neighbor tract, outside all polygons
        resolved = resolve_region_geoid(gdf, [39.95, -75.05])
        assert resolved == "42101000200"


class TestCounterfactualSimulationAndIO:
    def test_counterfactual_filtering_and_spillover(self):
        gdf = _make_sample_gdf()
        mods = {"42003010300": ["Medium / Regional-Scale Hospital / Medical Center"]}
        sim_ids, halo_ids = compute_multi_tract_spillover(gdf, mods)
        assert sim_ids == ["42003010300"]
        assert "42003010400" in halo_ids
        assert "42101000100" not in halo_ids

        filtered_both, fallback = filter_counterfactual_tracts(
            gdf, sim_ids, halo_ids, "Modified Tracts & Spillover Halos"
        )
        assert fallback is False
        assert set(filtered_both["GEOID"]) == {"42003010300", "42003010400"}

        filtered_only, _ = filter_counterfactual_tracts(
            gdf, sim_ids, halo_ids, "Modified Tracts Only"
        )
        assert set(filtered_only["GEOID"]) == {"42003010300"}

        # Empty mods falls back to full map so analyst can still pick a tract
        filtered_empty, fallback_empty = filter_counterfactual_tracts(
            gdf, [], [], "Modified Tracts & Spillover Halos"
        )
        assert fallback_empty is True
        assert len(filtered_empty) == len(gdf)

    def test_io_projection_preserves_multiplier_and_synergy_math(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010400"].iloc[0]  # baseline_jobs = 400
        anchors = [
            "Large / Enterprise Mega-Scale Hospital / Medical Center",  # commercial, dream (<1500), 5 yrs
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",  # transit, stretch (<500), 3 yrs
        ]
        halo = compute_spillover_halo(gdf, "42003010400", anchors)
        proj = compute_tract_io_projection("42003010400", row, anchors, halo)

        assert proj["synergy_active"] is True
        assert proj["synergy_multiplier"] == 1.25
        assert proj["max_build_years"] == 5
        assert len(proj["dream_flags"]) == 1
        assert len(proj["stretch_flags"]) == 1

        # Exact math verification:
        # direct = int((700 + 150) * 1.25) = 1062
        # indirect = int((350 + 60) * 1.25) = 512
        # induced = int((420 + 90) * 1.25) = 637
        # retail = int((190 + 200) * 1.25) = 487
        assert proj["tot_direct"] == 1062
        assert proj["tot_indirect"] == 512
        assert proj["tot_induced"] == 637
        assert proj["tot_retail"] == 487
        assert proj["primary_jobs_created"] == pytest.approx(1062 + (512 + 637 + 487) * 0.40)
        assert proj["halo_total_jobs"] == pytest.approx((512 + 637 + 487) * 0.60)
        assert proj["tot_tax"] == int((12000000 + 1500000) * 1.25)
        assert proj["halo_tax"] == pytest.approx(proj["tot_tax"] * 0.35)

    def test_charts_and_csv_json_exports(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010300": ["Small / Community-Scale Grocery Store / Supermarket"],
            "42101000100": ["Medium / Regional-Scale Tech / R&D Campus"],
        }
        row = gdf[gdf["GEOID"] == "42101000100"].iloc[0]
        halo = compute_spillover_halo(gdf, "42101000100", mods["42101000100"])
        proj = compute_tract_io_projection("42101000100", row, mods["42101000100"], halo)

        io_df = build_io_breakdown_df(proj)
        assert list(io_df.index) == [
            "Direct (Local)",
            "Indirect (Local)",
            "Induced (Local)",
            "Retail/Service (Local)",
            "Spillover Halo (Regional)",
        ]
        assert io_df["Projected Jobs"].sum() > 0

        halo_df = build_halo_breakdown_df(proj)
        assert len(halo_df) == 3

        timeline_df = build_phase_timeline_df(proj)
        assert "Year 00" in timeline_df.index
        assert timeline_df.loc["Year 00", "Construction Jobs (Temporary)"] == proj["tot_const"]
        assert timeline_df.iloc[-1]["Direct Permanent Jobs"] == proj["tot_direct"]

        records_all = build_scenario_export_records(
            gdf, mods, "42101000100", "Philadelphia", scope="all"
        )
        assert len(records_all) == 2

        csv_text = export_scenario_csv(records_all)
        assert "42003010300" in csv_text
        assert "42101000100" in csv_text
        assert "halo_total_jobs" in csv_text

        json_text = export_scenario_json(records_all, selected_region="Philadelphia", scope="all")
        parsed = json.loads(json_text)
        assert parsed["tract_count"] == 2
        assert parsed["selected_region"] == "Philadelphia"
        assert parsed["summary"]["total_stabilized_jobs"] > 0


def _brute_force_spillover_halo(
    gdf_mapped: gpd.GeoDataFrame,
    primary_geoid: str,
    anchors: list[str],
) -> dict:
    """Reference brute-force implementation using full-column string cast and intersects()."""
    result = {
        "base_radius_m": 0,
        "halo_radius_m": 0.0,
        "halo_radius_miles": 0.0,
        "zone_type": "Unknown",
        "spillover_geoids": [],
        "error": None,
    }
    if not anchors or gdf_mapped is None or gdf_mapped.empty:
        return result

    base_radius_m = 0
    for anchor in anchors:
        if "Large" in anchor:
            base_radius_m = max(base_radius_m, 8046)
        elif "Medium" in anchor:
            base_radius_m = max(base_radius_m, 3218)
        elif "Small" in anchor:
            base_radius_m = max(base_radius_m, 1609)

    if base_radius_m <= 0:
        return result

    active_tract_geom = gdf_mapped[gdf_mapped["GEOID"].astype(str) == str(primary_geoid)]
    if active_tract_geom.empty:
        return result

    target_geom_3857 = active_tract_geom.to_crs(epsg=3857).geometry.iloc[0]
    tract_area_sqkm = target_geom_3857.area / 1e6
    if tract_area_sqkm < 2.0:
        zone_type, multiplier = "Dense Urban", 0.70
    elif tract_area_sqkm < 10.0:
        zone_type, multiplier = "Suburban", 1.0
    elif tract_area_sqkm < 50.0:
        zone_type, multiplier = "Exurban / Rural", 2.0
    else:
        zone_type, multiplier = "Deep Rural", 4.0

    halo_radius_m = base_radius_m * multiplier
    halo_radius_miles = round(halo_radius_m / 1609.34, 1)
    buffer_4326 = (
        gpd.GeoSeries([target_geom_3857], crs="EPSG:3857")
        .buffer(halo_radius_m)
        .to_crs(epsg=4326)
        .iloc[0]
    )
    spillover_geoids = (
        gdf_mapped[
            (gdf_mapped.intersects(buffer_4326))
            & (gdf_mapped["GEOID"].astype(str) != str(primary_geoid))
        ]["GEOID"]
        .astype(str)
        .tolist()
    )
    result.update(
        {
            "base_radius_m": base_radius_m,
            "halo_radius_m": halo_radius_m,
            "halo_radius_miles": halo_radius_miles,
            "zone_type": zone_type,
            "spillover_geoids": spillover_geoids,
            "error": None,
        }
    )
    return result


def _make_grid_gdf(n_tracts: int = 3446, cols: int = 60) -> gpd.GeoDataFrame:
    """Create a deterministic PA-coordinate grid GeoDataFrame of n_tracts polygons."""
    step = 0.02
    lon0, lat0 = -80.2, 40.0
    geoids = []
    geoms = []
    for idx in range(n_tracts):
        row = idx // cols
        col = idx % cols
        x0 = lon0 + col * step
        y0 = lat0 + row * step
        geoids.append(f"42003{idx:06d}")
        geoms.append(Polygon([(x0, y0), (x0 + step, y0), (x0 + step, y0 + step), (x0, y0 + step)]))

    return gpd.GeoDataFrame(
        {
            "GEOID": geoids,
            "C000_21": [1000] * n_tracts,
            "job_growth": [25] * n_tracts,
            "high_wage_growth": [10] * n_tracts,
            "baseline_home_value": [220000.0] * n_tracts,
        },
        geometry=geoms,
        crs="EPSG:4326",
    )


class TestSpilloverSpatialIndexing:
    def test_indexed_spillover_matches_brute_force_parity(self):
        # Use a reversed, non-RangeIndex GeoDataFrame to confirm row-order preservation.
        gdf = _make_grid_gdf(n_tracts=64, cols=8).iloc[::-1]
        gdf.index = pd.Index(range(100, 100 + len(gdf)))
        lookup = build_spillover_spatial_lookup(gdf)

        anchor_sets = [
            ["Small / Community-Scale Grocery Store / Supermarket"],
            ["Medium / Regional-Scale Hospital / Medical Center"],
            ["Large / Enterprise Mega-Scale Tech / R&D Campus"],
        ]
        target_geoids = [gdf["GEOID"].iloc[0], gdf["GEOID"].iloc[27], gdf["GEOID"].iloc[-1]]

        for geoid in target_geoids:
            for anchors in anchor_sets:
                expected = _brute_force_spillover_halo(gdf, geoid, anchors)
                actual_default = compute_spillover_halo(gdf, geoid, anchors)
                actual_shared = compute_spillover_halo(gdf, geoid, anchors, spatial_lookup=lookup)

                assert actual_default == expected
                assert actual_shared == expected

    def test_indexed_spillover_handles_edge_cases(self):
        poly_a = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
        poly_b = Polygon([(-79.97, 40.42), (-79.92, 40.42), (-79.92, 40.46), (-79.97, 40.46)])
        poly_far = Polygon([(-75.19, 39.93), (-75.14, 39.93), (-75.14, 39.97), (-75.19, 39.97)])
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]

        # Integer GEOID dtype
        gdf_int = gpd.GeoDataFrame(
            {"GEOID": [42003010300, 42003010400, 42101000100]},
            geometry=[poly_a, poly_b, poly_far],
            crs="EPSG:4326",
        )
        assert compute_spillover_halo(gdf_int, "42003010300", anchors) == (
            _brute_force_spillover_halo(gdf_int, "42003010300", anchors)
        )

        # Duplicate GEOID rows: first row matches iloc[0] behavior, and primary GEOID is excluded
        gdf_dup = gpd.GeoDataFrame(
            {"GEOID": ["42003010300", "42003010400", "42003010300"]},
            geometry=[poly_a, poly_b, poly_far],
            crs="EPSG:4326",
        )
        assert compute_spillover_halo(gdf_dup, "42003010300", anchors) == (
            _brute_force_spillover_halo(gdf_dup, "42003010300", anchors)
        )

        # Missing primary GEOID
        missing = compute_spillover_halo(gdf_dup, "99999999999", anchors)
        assert missing["zone_type"] == "Unknown"
        assert missing["spillover_geoids"] == []
        assert missing["error"] is None

        # Empty and None geometries on non-primary rows do not break sindex queries
        gdf_empty_and_none = gpd.GeoDataFrame(
            {"GEOID": ["42003010300", "42003010400", "42003010500", "42003010600"]},
            geometry=[poly_a, poly_b, Polygon(), None],
            crs="EPSG:4326",
        )
        assert compute_spillover_halo(gdf_empty_and_none, "42003010300", anchors) == (
            _brute_force_spillover_halo(gdf_empty_and_none, "42003010300", anchors)
        )

        # Empty geometry on primary row returns empty spillover without error
        empty_primary = compute_spillover_halo(gdf_empty_and_none, "42003010500", anchors)
        assert empty_primary["spillover_geoids"] == []
        assert empty_primary["error"] is None

        # None geometry on primary row reports error instead of crashing
        none_primary = compute_spillover_halo(gdf_empty_and_none, "42003010600", anchors)
        assert none_primary["error"] is not None
        assert "Unable to compute the spatial spillover halo" in none_primary["error"]

        # Patched GeoDataFrame.to_crs GEOSException is still caught and reported
        with patch.object(
            gpd.GeoDataFrame, "to_crs", side_effect=GEOSException("Invalid topology")
        ):
            errored = compute_spillover_halo(gdf_dup, "42003010300", anchors)
        assert errored["zone_type"] == "Unknown"
        assert errored["error"] is not None
        assert "Unable to compute the spatial spillover halo" in errored["error"]

    def test_multi_tract_callers_build_lookup_once(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010300": ["Small / Community-Scale Grocery Store / Supermarket"],
            "42003010400": ["Medium / Regional-Scale Hospital / Medical Center"],
            "42101000100": ["Medium / Regional-Scale Tech / R&D Campus"],
        }

        with patch(
            "simulation_utils.build_spillover_spatial_lookup",
            wraps=build_spillover_spatial_lookup,
        ) as spy_lookup:
            sim_ids, halo_ids = compute_multi_tract_spillover(gdf, mods)
            assert spy_lookup.call_count == 1
            assert len(sim_ids) == 3
            assert "42101000200" in halo_ids

        with patch(
            "simulation_utils.build_spillover_spatial_lookup",
            wraps=build_spillover_spatial_lookup,
        ) as spy_lookup:
            records = build_scenario_export_records(
                gdf, mods, "42003010300", "Pittsburgh", scope="all"
            )
            assert spy_lookup.call_count == 1
            assert len(records) == 3

        with patch(
            "scenario_snapshots.build_spillover_spatial_lookup",
            wraps=build_spillover_spatial_lookup,
        ) as spy_lookup:
            portfolio = compute_scenario_portfolio(gdf, mods)
            assert spy_lookup.call_count == 1
            assert portfolio["modified_tract_count"] == 3

    def test_indexed_spillover_parity_and_runtime_on_3446_tracts(self):
        gdf = _make_grid_gdf(n_tracts=3446, cols=60)
        sample_geoids = [gdf["GEOID"].iloc[idx] for idx in (125, 745, 1525, 2245, 3105)]
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]

        t0 = time.perf_counter()
        brute_results = [_brute_force_spillover_halo(gdf, g, anchors) for g in sample_geoids]
        brute_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        lookup = build_spillover_spatial_lookup(gdf)
        indexed_results = [
            compute_spillover_halo(gdf, g, anchors, spatial_lookup=lookup) for g in sample_geoids
        ]
        indexed_elapsed = time.perf_counter() - t1

        for expected, actual in zip(brute_results, indexed_results, strict=True):
            assert actual == expected
            assert len(actual["spillover_geoids"]) > 0

        assert indexed_elapsed < brute_elapsed

    def test_build_scenario_export_records_skips_halo_for_precomputed_tracts_with_identical_exports(
        self,
    ):
        gdf = _make_sample_gdf()
        mods = {
            "42003010300": ["Small / Community-Scale Grocery Store / Supermarket"],
            "42101000100": ["Medium / Regional-Scale Tech / R&D Campus"],
        }
        row_phl = gdf[gdf["GEOID"] == "42101000100"].iloc[0]
        halo_phl = compute_spillover_halo(gdf, "42101000100", mods["42101000100"])
        proj_phl = compute_tract_io_projection(
            "42101000100", row_phl, mods["42101000100"], halo_phl
        )

        expected_active_records = build_scenario_export_records(
            gdf, mods, "42101000100", "Philadelphia", scope="active"
        )
        expected_active_csv = export_scenario_csv(expected_active_records)

        expected_all_records = build_scenario_export_records(
            gdf, mods, "42101000100", "Philadelphia", scope="all"
        )
        expected_all_csv = export_scenario_csv(expected_all_records)

        fixed_ts = "2026-01-15T12:00:00+00:00"
        with patch("simulation_utils.datetime") as mock_dt:
            mock_dt.now.return_value.isoformat.return_value = fixed_ts
            expected_active_json = export_scenario_json(
                expected_active_records, selected_region="Philadelphia", scope="active"
            )
            expected_all_json = export_scenario_json(
                expected_all_records, selected_region="Philadelphia", scope="all"
            )

        # Active scope with precomputed projection skips compute_spillover_halo completely
        with patch("simulation_utils.compute_spillover_halo") as mock_halo:
            precomp_active_records = build_scenario_export_records(
                gdf,
                mods,
                "42101000100",
                "Philadelphia",
                scope="active",
                precomputed_halos={"42101000100": halo_phl},
                precomputed_projections={"42101000100": proj_phl},
            )
            assert mock_halo.call_count == 0

        assert precomp_active_records == expected_active_records
        assert export_scenario_csv(precomp_active_records) == expected_active_csv
        with patch("simulation_utils.datetime") as mock_dt:
            mock_dt.now.return_value.isoformat.return_value = fixed_ts
            assert (
                export_scenario_json(
                    precomp_active_records, selected_region="Philadelphia", scope="active"
                )
                == expected_active_json
            )

        # Active scope with precomputed halo only also skips compute_spillover_halo
        with patch("simulation_utils.compute_spillover_halo") as mock_halo:
            halo_only_records = build_scenario_export_records(
                gdf,
                mods,
                "42101000100",
                "Philadelphia",
                scope="active",
                precomputed_halos={"42101000100": halo_phl},
            )
            assert mock_halo.call_count == 0
        assert halo_only_records == expected_active_records

        # All scope skips compute_spillover_halo for the precomputed tract and computes only the other
        with patch(
            "simulation_utils.compute_spillover_halo", wraps=compute_spillover_halo
        ) as wrapped_halo:
            precomp_all_records = build_scenario_export_records(
                gdf,
                mods,
                "42101000100",
                "Philadelphia",
                scope="all",
                precomputed_halos={"42101000100": halo_phl},
                precomputed_projections={"42101000100": proj_phl},
            )
            assert wrapped_halo.call_count == 1
            assert wrapped_halo.call_args.args[1] == "42003010300"

        assert precomp_all_records == expected_all_records
        assert export_scenario_csv(precomp_all_records) == expected_all_csv
        with patch("simulation_utils.datetime") as mock_dt:
            mock_dt.now.return_value.isoformat.return_value = fixed_ts
            assert (
                export_scenario_json(
                    precomp_all_records, selected_region="Philadelphia", scope="all"
                )
                == expected_all_json
            )

    def test_get_memoized_scenario_exports_reuses_and_invalidates_cache(self):
        gdf = _make_sample_gdf()
        mods = {"42101000100": ["Medium / Regional-Scale Tech / R&D Campus"]}
        row_phl = gdf[gdf["GEOID"] == "42101000100"].iloc[0]
        halo_phl = compute_spillover_halo(gdf, "42101000100", mods["42101000100"])
        proj_phl = compute_tract_io_projection(
            "42101000100", row_phl, mods["42101000100"], halo_phl
        )
        session_state = {}

        with patch(
            "simulation_utils.build_scenario_export_records",
            wraps=build_scenario_export_records,
        ) as wrapped_build:
            r1, csv1, json1 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                precomputed_halos={"42101000100": halo_phl},
                precomputed_projections={"42101000100": proj_phl},
            )
            assert wrapped_build.call_count == 1

            # Identical inputs (including an empty list for another tract) hit cache
            r2, csv2, json2 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications={**mods, "42003010300": []},
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                precomputed_halos={"42101000100": halo_phl},
                precomputed_projections={"42101000100": proj_phl},
            )
            assert wrapped_build.call_count == 1
            assert r2 == r1
            assert csv2 == csv1
            assert json2 == json1

            # Changing scope invalidates cache
            get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="all",
                precomputed_halos={"42101000100": halo_phl},
                precomputed_projections={"42101000100": proj_phl},
            )
            assert wrapped_build.call_count == 2

            # Changing modifications invalidates cache
            mods["42101000100"].append("Small / Community-Scale Bank / Financial Institution")
            get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="all",
            )
            assert wrapped_build.call_count == 3


class TestCsvFormulaSanitization:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("=1+1", "'=1+1"),
            ("+1+1", "'+1+1"),
            ("-1+1", "'-1+1"),
            ("@SUM(1,1)", "'@SUM(1,1)"),
            ("\t=1+1", "'\t=1+1"),
            ("\r=1+1", "'\r'=1+1"),
            ("  =1+1", "'  =1+1"),
            (" \tfoo", "' \tfoo"),
            ("+42003000000", "'+42003000000"),
            ("safe\n=1+1", "safe\n'=1+1"),
            ("safe\r\n  +1+1", "safe\r\n'  +1+1"),
            ("-12.5", "-12.5"),
            ("-42", "-42"),
            ("Philadelphia", "Philadelphia"),
            ("", ""),
            (-12.5, -12.5),
            (-5, -5),
            (None, None),
        ],
    )
    def test_sanitize_csv_cell_handles_formulas_and_preserves_numbers(self, raw, expected):
        assert sanitize_csv_cell(raw) == expected

    def test_sanitize_dataframe_for_csv_does_not_mutate_input_and_preserves_numeric_dtypes(self):
        original = pd.DataFrame(
            {
                "label": ["=1+1", "Safe"],
                "delta": [-12.5, 4.0],
                "count": [-3, 10],
            }
        )
        sanitized = sanitize_dataframe_for_csv(original)

        assert original["label"].iloc[0] == "=1+1"
        assert sanitized["label"].iloc[0] == "'=1+1"
        assert sanitized["label"].iloc[1] == "Safe"
        assert pd.api.types.is_float_dtype(sanitized["delta"])
        assert pd.api.types.is_integer_dtype(sanitized["count"])
        assert sanitized["delta"].iloc[0] == -12.5
        assert sanitized["count"].iloc[0] == -3

    def test_export_scenario_csv_neutralizes_formula_cells_and_keeps_negative_numbers(self):
        records = [
            {
                "geoid": "+42003000000",
                "region": "+1+1",
                "deployed_anchors": ["=1+1", "@SUM(1,1)"],
                "plausible_anchors": ["\t=1+1"],
                "dream_anchors": ["-1+1"],
                "notes": "  =HYPERLINK(1,2)",
                "multiline": "ok\n=1+1",
                "delta_capex_millions": -12.5,
                "delta_jobs": -7,
            }
        ]

        csv_text = export_scenario_csv(records)
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(rows) == 1
        row = rows[0]

        assert row["geoid"] == "'+42003000000"
        assert row["region"] == "'+1+1"
        assert row["deployed_anchors"] == "'=1+1; @SUM(1,1)"
        assert row["plausible_anchors"] == "'\t=1+1"
        assert row["dream_anchors"] == "'-1+1"
        assert row["notes"] == "'  =HYPERLINK(1,2)"
        assert row["multiline"] == "ok\n'=1+1"
        assert row["delta_capex_millions"] == "-12.5"
        assert row["delta_jobs"] == "-7"


class TestInlineOverridesAndSensitivityBands:
    def test_default_parity_when_overrides_omitted_or_empty(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = [
            "Medium / Regional-Scale Hospital / Medical Center",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
        ]
        halo = compute_spillover_halo(gdf, "42003010300", anchors)

        default_proj = compute_tract_io_projection("42003010300", row, anchors, halo)
        empty_proj = compute_tract_io_projection("42003010300", row, anchors, halo, overrides={})
        none_proj = compute_tract_io_projection("42003010300", row, anchors, halo, overrides=None)

        assert default_proj == empty_proj == none_proj
        assert default_proj["local_capture"] == pytest.approx(0.40)
        assert default_proj["halo_capture"] == pytest.approx(0.60)
        assert default_proj["halo_tax_ratio"] == pytest.approx(0.35)
        assert default_proj["multiplier_scale"] == pytest.approx(1.0)
        assert default_proj["overrides_applied"] == {}

    def test_custom_capex_and_direct_jobs_scale_proportionally(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]
        # Preset: capex=150, const=400, direct=300, indirect=120, induced=150, tax=3500000, retail=75, housing=0.080
        proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={"capex": 42.0, "direct": 140},
        )
        assert proj["tot_capex"] == pytest.approx(42.0)
        assert proj["tot_const"] == round(400 * (42.0 / 150.0))
        assert proj["tot_direct"] == 140
        assert proj["tot_indirect"] == int(120 * (140 / 300))
        assert proj["tot_induced"] == int(150 * (140 / 300))
        assert proj["tot_retail"] == int(75 * (140 / 300))
        assert proj["tot_tax"] == int(3500000 * (140 / 300))
        assert proj["tot_housing_pct"] == pytest.approx(0.080 * (140 / 300))
        assert proj["overrides_applied"]["capex"] == pytest.approx(42.0)
        assert proj["overrides_applied"]["direct"] == pytest.approx(140.0)

    def test_local_capture_share_shifts_secondary_jobs_preserving_combined_sum(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]

        base_proj = compute_tract_io_projection("42003010300", row, anchors)
        shifted_proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={"local_capture": 0.55},
        )

        assert shifted_proj["local_capture"] == pytest.approx(0.55)
        assert shifted_proj["halo_capture"] == pytest.approx(0.45)

        base_secondary_sum = (
            base_proj["primary_indirect"]
            + base_proj["primary_induced"]
            + base_proj["primary_retail"]
            + base_proj["halo_total_jobs"]
        )
        shifted_secondary_sum = (
            shifted_proj["primary_indirect"]
            + shifted_proj["primary_induced"]
            + shifted_proj["primary_retail"]
            + shifted_proj["halo_total_jobs"]
        )
        assert shifted_secondary_sum == pytest.approx(base_secondary_sum)
        assert shifted_proj["primary_jobs_created"] > base_proj["primary_jobs_created"]
        assert shifted_proj["halo_total_jobs"] < base_proj["halo_total_jobs"]

    def test_multiplier_scale_and_halo_tax_ratio_overrides(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]

        proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={"multiplier_scale": 1.5, "halo_tax_ratio": 0.50},
        )
        assert proj["tot_direct"] == 300
        assert proj["tot_indirect"] == int(120 * 1.5)
        assert proj["tot_induced"] == int(150 * 1.5)
        assert proj["tot_retail"] == int(75 * 1.5)
        assert proj["tot_tax"] == int(3500000 * 1.5)
        assert proj["halo_tax"] == pytest.approx(proj["tot_tax"] * 0.50)
        assert proj["halo_housing_pct"] == pytest.approx(proj["tot_housing_pct"] * 0.50)

    def test_edge_case_clamping_and_zero_baseline_division_guard(self):
        clamped = sanitize_tract_overrides(
            {
                "capex": -50,
                "direct": -120,
                "multiplier_scale": 9.9,
                "local_capture": 0.01,
                "halo_tax_ratio": 2.5,
            }
        )
        assert clamped["capex"] == 0.0
        assert clamped["direct"] == 0.0
        assert clamped["multiplier_scale"] == 2.0
        assert clamped["local_capture"] == 0.10
        assert clamped["halo_tax_ratio"] == 1.0

        clamped_low = sanitize_tract_overrides(
            {
                "multiplier_scale": 0.1,
                "local_capture": 0.99,
                "halo_tax_ratio": -0.2,
                "capex": float("nan"),
                "direct": "not-a-number",
            }
        )
        assert clamped_low["multiplier_scale"] == 0.5
        assert clamped_low["local_capture"] == 0.90
        assert clamped_low["halo_tax_ratio"] == 0.0
        assert "capex" not in clamped_low
        assert "direct" not in clamped_low

        # Zero-baseline (empty anchors) must not raise ZeroDivisionError
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        zero_proj = compute_tract_io_projection(
            "42003010300",
            row,
            [],
            overrides={"capex": 42.0, "direct": 140, "multiplier_scale": 1.25},
        )
        assert zero_proj["tot_capex"] == pytest.approx(42.0)
        assert zero_proj["tot_const"] == 0
        assert zero_proj["tot_direct"] == 140
        assert zero_proj["tot_indirect"] == 0
        assert zero_proj["tot_tax"] == 0

    def test_sensitivity_band_and_summary_df(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]
        proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={"capex": 42.0, "direct": 140, "local_capture": 0.55},
        )
        band = compute_sensitivity_band(proj)
        assert band == proj["sensitivity_band"]
        assert band["local_jobs_created"]["low"] == pytest.approx(
            round(proj["primary_jobs_created"] * 0.8, 2)
        )
        assert band["local_jobs_created"]["base"] == pytest.approx(
            round(proj["primary_jobs_created"], 2)
        )
        assert band["local_jobs_created"]["high"] == pytest.approx(
            round(proj["primary_jobs_created"] * 1.2, 2)
        )
        assert band["halo_jobs"]["low"] == pytest.approx(round(proj["halo_total_jobs"] * 0.8, 2))
        assert band["halo_jobs"]["high"] == pytest.approx(round(proj["halo_total_jobs"] * 1.2, 2))

        local_df = build_sensitivity_summary_df(proj, focus="local")
        assert list(local_df.columns) == ["Metric", "Low (0.8x)", "Base (1.0x)", "High (1.2x)"]
        assert "Local Jobs Created" in list(local_df["Metric"])
        assert "Halo Jobs" in list(local_df["Metric"])

        halo_df = build_sensitivity_summary_df(proj, focus="halo")
        assert halo_df["Metric"].iloc[0] == "Halo Jobs"
        assert compute_preset_baseline_totals(anchors)["capex"] == 150.0

    def test_exports_and_memoization_include_overrides_and_sensitivity(self):
        gdf = _make_sample_gdf()
        mods = {"42003010300": ["Medium / Regional-Scale Hospital / Medical Center"]}
        overrides = {
            "42003010300": {
                "capex": 42.0,
                "direct": 140,
                "local_capture": 0.55,
                "multiplier_scale": 1.1,
            }
        }
        session_state = {}
        records, csv_text, json_text = get_memoized_scenario_exports(
            session_state=session_state,
            gdf_mapped=gdf,
            tract_modifications=mods,
            selected_geoid="42003010300",
            selected_region="Pittsburgh",
            scope="active",
            tract_input_overrides=overrides,
        )
        assert len(records) == 1
        rec = records[0]
        assert rec["overrides_active"] is True
        assert rec["override_capex_millions"] == pytest.approx(42.0)
        assert rec["override_direct_jobs"] == pytest.approx(140.0)
        assert rec["local_capture_share"] == pytest.approx(0.55)
        assert rec["halo_capture_share"] == pytest.approx(0.45)
        assert rec["multiplier_scale"] == pytest.approx(1.1)
        assert rec["sensitivity_local_jobs_low"] < rec["sensitivity_local_jobs_base"]
        assert rec["sensitivity_local_jobs_high"] > rec["sensitivity_local_jobs_base"]

        csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(csv_rows) == 1
        assert float(csv_rows[0]["override_capex_millions"]) == pytest.approx(42.0)
        assert float(csv_rows[0]["local_capture_share"]) == pytest.approx(0.55)
        assert "sensitivity_total_tax_high" in csv_rows[0]

        parsed = json.loads(json_text)
        assert parsed["summary"]["overrides_active_tract_count"] == 1
        assert parsed["summary"]["sensitivity_band"]["local_jobs_created"]["high"] > 0

        # Changing overrides must invalidate the memoization cache
        updated_overrides = {"42003010300": {"capex": 60.0, "direct": 200}}
        records2, _, _ = get_memoized_scenario_exports(
            session_state=session_state,
            gdf_mapped=gdf,
            tract_modifications=mods,
            selected_geoid="42003010300",
            selected_region="Pittsburgh",
            scope="active",
            tract_input_overrides=updated_overrides,
        )
        assert records2[0]["capex_millions"] == pytest.approx(60.0)
        assert records2[0]["direct_jobs"] == 200


class TestScenarioUrlStateCodec:
    def test_single_tract_round_trip_uses_compact_feature_indices(self):
        anchors = [
            FEATURE_OPTIONS[1],  # Medium / Regional-Scale Hospital / Medical Center
            FEATURE_OPTIONS[26],  # Medium / Regional Bus Rapid Transit (BRT) Corridor
        ]
        encoded = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42003020100",
            analysis_mode=ANALYSIS_MODE_OPTIONS[0],
            base_metric=BASE_METRIC_OPTIONS[0],
            tract_modifications={"42003020100": anchors},
        )
        assert encoded["truncated"] is False
        assert encoded["warning"] is None
        assert encoded["query_string"] == "?region=Pittsburgh&tract=42003020100&anchors=1,26"
        assert encoded["params"] == {
            "region": "Pittsburgh",
            "tract": "42003020100",
            "anchors": "1,26",
        }

        decoded = decode_scenario_url_state(
            encoded["params"],
            valid_regions=["Statewide View", "Pittsburgh", "Philadelphia"],
            valid_geoids={"42003020100", "42101000600"},
        )
        assert decoded["has_params"] is True
        assert decoded["warnings"] == []
        assert decoded["selected_region"] == "Pittsburgh"
        assert decoded["selected_geoid"] == "42003020100"
        assert decoded["analysis_mode"] == ANALYSIS_MODE_OPTIONS[0]
        assert decoded["base_metric"] == BASE_METRIC_OPTIONS[0]
        assert decoded["tract_modifications"] == {"42003020100": anchors}

    def test_multi_tract_round_trip_with_mode_metric_and_compression(self):
        mods = {
            f"4200301{i:04d}": [FEATURE_OPTIONS[1], FEATURE_OPTIONS[5], FEATURE_OPTIONS[26]]
            for i in range(6)
        }
        encoded = encode_scenario_url_state(
            selected_region="Philadelphia",
            selected_geoid="42003010000",
            analysis_mode="Counterfactual Simulation",
            base_metric="High-Wage Job Growth (Exceeding $40k/yr)",
            tract_modifications=mods,
        )
        assert encoded["truncated"] is False
        assert encoded["params"]["mode"] == "simulation"
        assert encoded["params"]["metric"] == "high_wage"
        assert encoded["params"]["mods"].startswith("z:")
        assert len(encoded["query_string"]) <= MAX_URL_QUERY_LENGTH

        decoded = decode_scenario_url_state(
            encoded["params"],
            valid_regions=["Statewide View", "Pittsburgh", "Philadelphia"],
            valid_geoids=set(mods.keys()),
        )
        assert decoded["warnings"] == []
        assert decoded["selected_region"] == "Philadelphia"
        assert decoded["selected_geoid"] == "42003010000"
        assert decoded["analysis_mode"] == "Counterfactual Simulation"
        assert decoded["base_metric"] == "High-Wage Job Growth (Exceeding $40k/yr)"
        assert decoded["tract_modifications"] == mods

    def test_malformed_and_unknown_parameters_recover_safely_with_warnings(self):
        decoded = decode_scenario_url_state(
            {
                "region": "UnknownCity",
                "tract": "99999999999",
                "mode": "nonexistent_mode",
                "metric": "bad_metric",
                "anchors": "1,999,Not A Real Anchor",
                "mods": "z:!!!corrupted_base64!!!",
            },
            valid_regions=["Statewide View", "Pittsburgh"],
            valid_geoids={"42003020100"},
            default_region="Statewide View",
            default_geoid="42003020100",
        )
        assert decoded["selected_region"] == "Statewide View"
        assert decoded["selected_geoid"] == "42003020100"
        assert decoded["analysis_mode"] == ANALYSIS_MODE_OPTIONS[0]
        assert decoded["base_metric"] == BASE_METRIC_OPTIONS[0]
        # Valid anchor #1 was still recovered for the fallback valid geoid
        assert decoded["tract_modifications"] == {"42003020100": [FEATURE_OPTIONS[1]]}
        joined = " ".join(decoded["warnings"])
        assert "UnknownCity" in joined
        assert "99999999999" in joined
        assert "nonexistent_mode" in joined
        assert "bad_metric" in joined
        assert "999" in joined
        assert "Not A Real Anchor" in joined
        assert "mods" in joined

    def test_validate_hydrated_geoids_skips_invalid_geoids_and_keeps_valid(self):
        geoid, mods, warnings = validate_hydrated_geoids(
            selected_geoid="99999999999",
            tract_modifications={
                "42003010300": [FEATURE_OPTIONS[1], "Invalid Anchor"],
                "88888888888": [FEATURE_OPTIONS[26]],
            },
            valid_geoids={"42003010300", "42003010400"},
            geoid_from_url=True,
        )
        assert geoid is None
        assert mods == {"42003010300": [FEATURE_OPTIONS[1]]}
        joined = " ".join(warnings)
        assert "99999999999" in joined
        assert "88888888888" in joined
        assert "Invalid Anchor" in joined

    def test_url_length_cap_truncates_large_portfolio_and_warns_to_use_json(self):
        # Create a high-entropy multi-tract portfolio that exceeds 1,800 chars even after zlib
        rng = np.random.default_rng(42)
        large_mods = {}
        for i in range(600):
            geoid = f"42{rng.integers(100, 999)}{i:06d}"
            chosen = rng.choice(len(FEATURE_OPTIONS), size=6, replace=False)
            large_mods[geoid] = [FEATURE_OPTIONS[int(idx)] for idx in chosen]
        encoded = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42000000000",
            tract_modifications=large_mods,
            max_length=MAX_URL_QUERY_LENGTH,
        )
        assert encoded["truncated"] is True
        assert encoded["warning"] is not None
        assert "1,800" in encoded["warning"]
        assert "JSON" in encoded["warning"]
        assert len(encoded["query_string"]) <= MAX_URL_QUERY_LENGTH
        assert "mods" not in encoded["params"]
        assert "anchors" not in encoded["params"]

    def test_decompress_mods_payload_rejects_oversized_encoded_input(self):
        oversized = "z:" + ("A" * (MAX_MODS_PARAM_LENGTH - 1))
        assert len(oversized) > MAX_MODS_PARAM_LENGTH
        with pytest.raises(ValueError, match="maximum allowed length"):
            _decompress_mods_payload(oversized)

        decoded = decode_scenario_url_state(
            {"mods": oversized},
            valid_regions=["Statewide View", "Pittsburgh"],
            valid_geoids=None,
        )
        assert decoded["tract_modifications"] == {}
        assert len(decoded["warnings"]) == 1
        assert "mods" in decoded["warnings"][0]

    def test_decompress_mods_payload_enforces_exact_and_over_limit_decompressed_bytes(self):
        exact_payload = "a" * MAX_DECOMPRESSED_MODS_BYTES
        exact_encoded = "z:" + base64.urlsafe_b64encode(
            zlib.compress(exact_payload.encode("utf-8"), level=9)
        ).decode("ascii").rstrip("=")
        assert _decompress_mods_payload(exact_encoded) == exact_payload

        over_payload = "a" * (MAX_DECOMPRESSED_MODS_BYTES + 1)
        over_encoded = "z:" + base64.urlsafe_b64encode(
            zlib.compress(over_payload.encode("utf-8"), level=9)
        ).decode("ascii").rstrip("=")
        with pytest.raises(ValueError, match="size limit"):
            _decompress_mods_payload(over_encoded)

    def test_decompress_mods_payload_rejects_truncated_and_trailing_zlib_streams(self):
        valid_compressed = zlib.compress(b"42003020100:1", level=9)

        # Truncated zlib stream (not decomp.eof)
        truncated_encoded = "z:" + base64.urlsafe_b64encode(valid_compressed[:-4]).decode(
            "ascii"
        ).rstrip("=")
        with pytest.raises(ValueError, match="invalid"):
            _decompress_mods_payload(truncated_encoded)

        # Trailing garbage bytes appended after valid zlib stream (unused_data)
        trailing_encoded = "z:" + base64.urlsafe_b64encode(
            valid_compressed + b"trailing-bytes"
        ).decode("ascii").rstrip("=")
        with pytest.raises(ValueError, match="invalid"):
            _decompress_mods_payload(trailing_encoded)

        # Both recover cleanly with a single warning through decode_scenario_url_state
        for bad_param in (truncated_encoded, trailing_encoded):
            decoded = decode_scenario_url_state(
                {"mods": bad_param},
                valid_regions=["Statewide View", "Pittsburgh"],
                valid_geoids=None,
            )
            assert decoded["tract_modifications"] == {}
            assert len(decoded["warnings"]) == 1
            assert "mods" in decoded["warnings"][0]

    def test_decode_rejects_zlib_bomb_with_bounded_warnings(self):
        bomb_param = "z:" + base64.urlsafe_b64encode(zlib.compress(b"a;" * 131072, 9)).decode(
            "ascii"
        ).rstrip("=")
        decoded = decode_scenario_url_state(
            {"mods": bomb_param},
            valid_regions=["Statewide View", "Pittsburgh"],
            valid_geoids=None,
        )
        assert decoded["tract_modifications"] == {}
        assert len(decoded["warnings"]) == 1
        assert "mods" in decoded["warnings"][0]

    def test_decode_rejects_oversized_uncompressed_mods_param(self):
        oversized_plain = "42003020100:1;" * (MAX_DECOMPRESSED_MODS_BYTES // 10)
        assert len(oversized_plain.encode("utf-8")) > MAX_DECOMPRESSED_MODS_BYTES
        decoded = decode_scenario_url_state(
            {"mods": oversized_plain},
            valid_regions=["Statewide View", "Pittsburgh"],
            valid_geoids=None,
        )
        assert decoded["tract_modifications"] == {}
        assert len(decoded["warnings"]) == 1
        assert "oversized" in decoded["warnings"][0].lower()

    def test_decode_caps_mods_entries_at_limit_with_summary_warning(self):
        total_entries = MAX_MODS_ENTRIES + 25
        entries = [f"42003{i:06d}:1" for i in range(total_entries)]
        plain_mods = ";".join(entries)
        assert len(plain_mods.encode("utf-8")) <= MAX_DECOMPRESSED_MODS_BYTES

        decoded = decode_scenario_url_state(
            {"mods": plain_mods},
            valid_regions=["Statewide View", "Pittsburgh"],
            valid_geoids=None,
        )
        assert len(decoded["tract_modifications"]) == MAX_MODS_ENTRIES
        assert f"42003{MAX_MODS_ENTRIES - 1:06d}" in decoded["tract_modifications"]
        assert f"42003{MAX_MODS_ENTRIES:06d}" not in decoded["tract_modifications"]
        assert len(decoded["warnings"]) == 1
        assert str(MAX_MODS_ENTRIES) in decoded["warnings"][0]

    def test_decode_truncates_hydration_warnings_to_cap_plus_notice(self):
        # 60 malformed entries exceed MAX_URL_HYDRATION_WARNINGS (20)
        bad_mods = ";".join(f"bad_entry_{i}" for i in range(60))
        decoded = decode_scenario_url_state(
            {"mods": bad_mods},
            valid_regions=["Statewide View", "Pittsburgh"],
            valid_geoids=None,
        )
        assert decoded["tract_modifications"] == {}
        assert len(decoded["warnings"]) == MAX_URL_HYDRATION_WARNINGS + 1
        assert "40" in decoded["warnings"][-1]
        assert "omitted" in decoded["warnings"][-1].lower()

    def test_single_and_multi_tract_overrides_and_sensitivity_round_trip(self):
        single_mods = {"42003020100": [FEATURE_OPTIONS[1], FEATURE_OPTIONS[26]]}
        single_ovr = {
            "42003020100": {
                "capex": 310.5,
                "direct": 625.0,
                "multiplier_scale": 1.35,
                "local_capture": 0.55,
                "halo_tax_ratio": 0.4,
            }
        }
        encoded_single = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42003020100",
            tract_modifications=single_mods,
            tract_input_overrides=single_ovr,
            show_sensitivity_band=True,
        )
        assert encoded_single["truncated"] is False
        assert encoded_single["warning"] is None
        assert "ovr" in encoded_single["params"]
        assert encoded_single["params"]["sens"] == "1"

        decoded_single = decode_scenario_url_state(
            encoded_single["params"],
            valid_regions=["Pittsburgh", "Philadelphia"],
            valid_geoids={"42003020100"},
        )
        assert decoded_single["warnings"] == []
        assert decoded_single["tract_modifications"] == single_mods
        assert decoded_single["tract_input_overrides"] == single_ovr
        assert decoded_single["show_sensitivity_band"] is True

        # Multi-tract portfolio with overrides on multiple tracts
        multi_mods = {
            "42003010300": [FEATURE_OPTIONS[1]],
            "42003010400": [FEATURE_OPTIONS[5], FEATURE_OPTIONS[26]],
            "42101000100": [FEATURE_OPTIONS[22]],
        }
        multi_ovr = {
            "42003010300": {"capex": 200.0, "multiplier_scale": 1.5},
            "42101000100": {"direct": 850.0, "local_capture": 0.65},
        }
        encoded_multi = encode_scenario_url_state(
            selected_region="Philadelphia",
            selected_geoid="42101000100",
            tract_modifications=multi_mods,
            tract_input_overrides=multi_ovr,
            show_sensitivity_band=True,
        )
        assert encoded_multi["truncated"] is False
        assert len(encoded_multi["query_string"]) <= MAX_URL_QUERY_LENGTH

        decoded_multi = decode_scenario_url_state(
            encoded_multi["params"],
            valid_regions=["Pittsburgh", "Philadelphia"],
            valid_geoids=set(multi_mods.keys()),
        )
        assert decoded_multi["warnings"] == []
        assert decoded_multi["tract_modifications"] == multi_mods
        assert decoded_multi["tract_input_overrides"] == multi_ovr
        assert decoded_multi["show_sensitivity_band"] is True

    def test_malformed_and_out_of_range_ovr_and_sens_clamp_safely(self):
        decoded = decode_scenario_url_state(
            {
                "region": "Pittsburgh",
                "tract": "42003020100",
                "ovr": "42003020100:c=-50,d=nan,m=9.9,l=0.01,h=5.0,badkey=12,notapair;99999999999:c=100",
                "sens": "maybe",
            },
            valid_regions=["Pittsburgh"],
            valid_geoids={"42003020100"},
        )
        # Out-of-range values clamped via sanitize_tract_overrides without raising
        assert decoded["tract_input_overrides"] == {
            "42003020100": {
                "capex": 0.0,
                "multiplier_scale": 2.0,
                "local_capture": 0.1,
                "halo_tax_ratio": 1.0,
            }
        }
        assert decoded["show_sensitivity_band"] is False
        joined = " ".join(decoded["warnings"])
        assert "badkey" in joined
        assert "notapair" in joined
        assert "99999999999" in joined
        assert "maybe" in joined

    def test_validate_hydrated_geoids_filters_and_sanitizes_overrides(self):
        geoid, mods, overrides, warnings = validate_hydrated_geoids(
            selected_geoid="42003010300",
            tract_modifications={"42003010300": [FEATURE_OPTIONS[1]]},
            valid_geoids={"42003010300", "42003010400"},
            geoid_from_url=True,
            tract_input_overrides={
                "42003010300": {"capex": 180.0, "multiplier_scale": 5.0},
                "88888888888": {"capex": 99.0},
            },
        )
        assert geoid == "42003010300"
        assert mods == {"42003010300": [FEATURE_OPTIONS[1]]}
        assert overrides == {"42003010300": {"capex": 180.0, "multiplier_scale": 2.0}}
        assert any("88888888888" in w for w in warnings)

    def test_url_length_cap_drops_overrides_first_and_warns_explicitly(self):
        mods = {f"4200301{i:04d}": [FEATURE_OPTIONS[1], FEATURE_OPTIONS[26]] for i in range(4)}
        overrides = {
            f"4200301{i:04d}": {
                "capex": 150.0 + i * 10,
                "direct": 300.0 + i * 25,
                "multiplier_scale": 1.25,
                "local_capture": 0.55,
            }
            for i in range(4)
        }
        # Pick a max_length that fits mods alone, but not mods + ovr
        mods_only = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42003010000",
            tract_modifications=mods,
            show_sensitivity_band=True,
        )
        with_ovr = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42003010000",
            tract_modifications=mods,
            tract_input_overrides=overrides,
            show_sensitivity_band=True,
        )
        tight_limit = len(mods_only["query_string"]) + 5
        assert len(with_ovr["query_string"]) > tight_limit

        truncated_res = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42003010000",
            tract_modifications=mods,
            tract_input_overrides=overrides,
            show_sensitivity_band=True,
            max_length=tight_limit,
        )
        assert truncated_res["truncated"] is True
        assert "ovr" not in truncated_res["params"]
        assert "mods" in truncated_res["params"]
        assert len(truncated_res["query_string"]) <= tight_limit
        assert truncated_res["warning"] is not None
        assert "overrides" in truncated_res["warning"].lower()
        assert "JSON" in truncated_res["warning"]

    def test_screener_url_state_round_trip_and_backward_compatibility(self):
        # Default / omitted screener params stay backward-compatible and compact
        legacy = encode_scenario_url_state(
            selected_region="Pittsburgh",
            selected_geoid="42003020100",
        )
        for skey in ("scr", "sc", "sr", "sw", "sd", "smh", "sfo", "sol"):
            assert skey not in legacy["params"]

        legacy_decoded = decode_scenario_url_state(
            query_params=legacy["params"],
            valid_regions=["Pittsburgh", "Philadelphia"],
        )
        assert legacy_decoded["warnings"] == []
        assert legacy_decoded["screener_enabled"] is False
        assert legacy_decoded["screener_counties"] == []
        assert legacy_decoded["screener_numeric_ranges"] == {}
        assert legacy_decoded["screener_weights"] == {
            "job_growth": 30.0,
            "high_wage_growth": 35.0,
            "baseline_jobs": 20.0,
            "median_home_value": 15.0,
        }
        assert legacy_decoded["screener_directions"] == {
            "job_growth": "higher",
            "high_wage_growth": "higher",
            "baseline_jobs": "higher",
            "median_home_value": "lower",
        }
        assert legacy_decoded["screener_include_missing_home_value"] is True
        assert legacy_decoded["screener_filter_by_overlays"] is False
        assert legacy_decoded["screener_overlay_logic"] == "AND"

        # Full non-default screener state round-trips accurately
        encoded = encode_scenario_url_state(
            selected_region="Philadelphia",
            selected_geoid="42101000100",
            screener_enabled=True,
            screener_counties=["101", "3"],
            screener_numeric_ranges={
                "job_growth": (-25.0, 250.0),
                "high_wage_growth": (10.0, None),
                "median_home_value": (None, 325000.0),
            },
            screener_weights={
                "job_growth": 40.0,
                "high_wage_growth": 35.0,
                "baseline_jobs": 10.0,
                "median_home_value": 15.0,
            },
            screener_directions={
                "job_growth": "higher",
                "high_wage_growth": "higher",
                "baseline_jobs": "lower",
                "median_home_value": "higher",
            },
            screener_include_missing_home_value=False,
            screener_filter_by_overlays=True,
            screener_overlay_logic="ANY",
        )
        assert encoded["truncated"] is False
        assert encoded["warning"] is None
        assert encoded["params"]["scr"] == "1"
        assert encoded["params"]["sc"] == "003,101"
        assert encoded["params"]["smh"] == "0"
        assert encoded["params"]["sfo"] == "1"
        assert encoded["params"]["sol"] == "any"

        from urllib.parse import parse_qs

        parsed_qs = parse_qs(encoded["query_string"].lstrip("?"))
        decoded = decode_scenario_url_state(
            query_params=parsed_qs,
            valid_regions=["Pittsburgh", "Philadelphia"],
        )
        assert decoded["warnings"] == []
        assert decoded["screener_enabled"] is True
        assert decoded["screener_counties"] == ["003", "101"]
        assert decoded["screener_numeric_ranges"] == {
            "job_growth": (-25.0, 250.0),
            "high_wage_growth": (10.0, None),
            "median_home_value": (None, 325000.0),
        }
        assert decoded["screener_weights"] == {
            "job_growth": 40.0,
            "high_wage_growth": 35.0,
            "baseline_jobs": 10.0,
            "median_home_value": 15.0,
        }
        assert decoded["screener_directions"] == {
            "job_growth": "higher",
            "high_wage_growth": "higher",
            "baseline_jobs": "lower",
            "median_home_value": "higher",
        }
        assert decoded["screener_include_missing_home_value"] is False
        assert decoded["screener_filter_by_overlays"] is True
        assert decoded["screener_overlay_logic"] == "ANY"

    def test_screener_url_malformed_params_warn_safely_without_crashing(self):
        decoded = decode_scenario_url_state(
            query_params={
                "scr": "maybe",
                "sc": "003,abc,9999",
                "sr": "badentry,unknown:1~2,jg:notbound,hw:100~10,bj:abc~50,hv:~",
                "sw": "badw,nope:20,jg:150,hw:-5,bj:nan",
                "sd": "badd,nope:h,jg:sideways",
                "smh": "unsure",
                "sfo": "dunno",
                "sol": "XOR",
            },
            valid_regions=["Pittsburgh"],
        )
        assert decoded["has_params"] is True
        assert decoded["screener_enabled"] is False
        assert decoded["screener_counties"] == ["003"]
        assert decoded["screener_numeric_ranges"] == {}
        assert decoded["screener_weights"] == {
            "job_growth": 30.0,
            "high_wage_growth": 35.0,
            "baseline_jobs": 20.0,
            "median_home_value": 15.0,
        }
        assert decoded["screener_directions"] == {
            "job_growth": "higher",
            "high_wage_growth": "higher",
            "baseline_jobs": "higher",
            "median_home_value": "lower",
        }
        assert decoded["screener_include_missing_home_value"] is True
        assert decoded["screener_filter_by_overlays"] is False
        assert decoded["screener_overlay_logic"] == "AND"
        assert len(decoded["warnings"]) >= 10

    def test_screener_url_truncation_fallback_drops_screener_params_with_warning(self):
        many_counties = [f"{i:03d}" for i in range(1, 68)]
        full = encode_scenario_url_state(
            selected_region="Statewide View",
            selected_geoid="42003020100",
            screener_enabled=True,
            screener_counties=many_counties,
            screener_numeric_ranges={"job_growth": (10.0, 500.0)},
            screener_weights={"job_growth": 60.0},
            screener_directions={"median_home_value": "higher"},
            screener_include_missing_home_value=False,
            screener_filter_by_overlays=True,
            screener_overlay_logic="ANY",
        )
        assert len(full["query_string"]) <= MAX_URL_QUERY_LENGTH

        # Force truncation with a tight max_length that fits region/tract but not all 67 counties
        tight_limit = 80
        truncated = encode_scenario_url_state(
            selected_region="Statewide View",
            selected_geoid="42003020100",
            screener_enabled=True,
            screener_counties=many_counties,
            screener_numeric_ranges={"job_growth": (10.0, 500.0)},
            screener_weights={"job_growth": 60.0},
            max_length=tight_limit,
        )
        assert truncated["truncated"] is True
        assert len(truncated["query_string"]) <= tight_limit
        assert "sc" not in truncated["params"]
        assert truncated["warning"] is not None
        assert "screener" in truncated["warning"].lower()

    def test_apply_hydrated_screener_state_populates_widget_keys(self):
        decoded = decode_scenario_url_state(
            query_params={
                "scr": "1",
                "sc": "003,101",
                "sr": "jg:25~200,hv:~300000",
                "sw": "jg:45,bj:10",
                "sd": "hv:h",
                "smh": "0",
                "sfo": "1",
                "sol": "any",
            },
            valid_regions=["Pittsburgh"],
        )
        state: dict[str, object] = {}
        apply_hydrated_screener_state(state, decoded)
        assert state["screener_enabled"] is True
        assert state["screener_counties"] == ["003", "101"]
        assert state["screener_range_job_growth"] == (25.0, 200.0)
        assert state["screener_range_median_home_value"] == (None, 300000.0)
        assert "screener_range_baseline_jobs" not in state
        assert state["screener_weight_job_growth"] == 45
        assert state["screener_weight_baseline_jobs"] == 10
        assert state["screener_weight_high_wage_growth"] == 35
        assert state["screener_dir_median_home_value"] == "Higher is better"
        assert state["screener_dir_job_growth"] == "Higher is better"
        assert state["screener_include_missing_hv"] is False
        assert state["screener_filter_by_overlays"] is True
        assert state["screener_overlay_logic"] == "Match ANY active overlay (ANY)"


class TestExecutiveHtmlBriefAndMemoization:
    def test_export_scenario_html_brief_contains_all_sections_and_print_css(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010300": [
                FEATURE_OPTIONS[1],
                FEATURE_OPTIONS[26],
            ],
        }
        records = build_scenario_export_records(
            gdf, mods, "42003010300", "Pittsburgh", scope="active"
        )
        brief_html = export_scenario_html_brief(
            records,
            selected_region="Pittsburgh",
            scope="active",
            tract_display_names={"42003010300": "Allegheny County Tract 103"},
            data_provenance={
                "lodes_years": "2016 & 2021",
                "acs_year": "2022",
                "acs_status": "Live ACS 5-Year B25077_001E",
                "tiger_year": "2021",
            },
        )
        assert "<!DOCTYPE html>" in brief_html
        assert "@media print" in brief_html
        assert "@page" in brief_html
        assert "Allegheny County Tract 103" in brief_html
        assert "Projected Economic &amp; Fiscal Impact" in brief_html
        assert "Deployed Anchor Portfolio" in brief_html
        assert "Anchor #1" in brief_html
        assert "Anchor #26" in brief_html
        assert "Regional Spillover Impact" in brief_html
        assert "Phased Workforce Milestones" in brief_html
        assert "U.S. Census LEHD LODES8" in brief_html
        assert "B25077_001E" in brief_html
        assert "OpenStreetMap" in brief_html

    def test_export_scenario_html_brief_semantic_headings_and_table_markup(self):
        import itertools
        import re

        gdf = _make_sample_gdf()
        mods = {
            "42003010300": [FEATURE_OPTIONS[1]],
            "42101000100": [FEATURE_OPTIONS[22]],
        }
        records = build_scenario_export_records(gdf, mods, "42003010300", "Pittsburgh", scope="all")
        brief_html = export_scenario_html_brief(
            records,
            selected_region="Pittsburgh",
            scope="all",
            tract_display_names={
                "42003010300": "Allegheny County Tract 103",
                "42101000100": "Philadelphia County Tract 1",
            },
        )
        # Verify heading sequence: h1 -> h2 -> h3 with no skipped levels or h4+
        body_html = brief_html.split("<body>", 1)[1]
        heading_levels = [int(m) for m in re.findall(r"<h([1-6])\b", body_html)]
        assert heading_levels[0] == 1
        assert 2 in heading_levels
        assert 3 in heading_levels
        assert all(level <= 3 for level in heading_levels)
        for prev, curr in itertools.pairwise(heading_levels):
            assert curr <= prev + 1, f"Skipped heading level: h{prev} -> h{curr}"

        # Verify all 8 standard tables have <caption> and every <th> has scope="col"
        tables = re.findall(r"<table>(.*?)</table>", body_html, flags=re.DOTALL)
        assert len(tables) == 8
        for table_inner in tables:
            captions = re.findall(r"<caption>([^<]+)</caption>", table_inner)
            assert len(captions) == 1 and captions[0].strip()
            th_tags = re.findall(r"<th\b[^>]*>", table_inner)
            assert len(th_tags) >= 2
            for th in th_tags:
                assert 'scope="col"' in th

        # Also verify when calibration overrides are active (9 tables total)
        override_records = build_scenario_export_records(
            gdf,
            mods,
            "42003010300",
            "Pittsburgh",
            scope="all",
            tract_input_overrides={"42003010300": {"capex": 325.5}},
        )
        override_brief_html = export_scenario_html_brief(
            override_records,
            selected_region="Pittsburgh",
            scope="all",
        )
        override_body = override_brief_html.split("<body>", 1)[1]
        override_headings = [int(m) for m in re.findall(r"<h([1-6])\b", override_body)]
        assert override_headings[0] == 1
        assert all(level <= 3 for level in override_headings)
        for prev, curr in itertools.pairwise(override_headings):
            assert curr <= prev + 1, f"Skipped heading level: h{prev} -> h{curr}"
        override_tables = re.findall(r"<table>(.*?)</table>", override_body, flags=re.DOTALL)
        assert len(override_tables) == 9
        for table_inner in override_tables:
            captions = re.findall(r"<caption>([^<]+)</caption>", table_inner)
            assert len(captions) == 1 and captions[0].strip()
            th_tags = re.findall(r"<th\b[^>]*>", table_inner)
            assert len(th_tags) >= 2
            for th in th_tags:
                assert 'scope="col"' in th

    def test_export_scenario_html_brief_escapes_html_injection(self):
        records = [
            {
                "geoid": "42003010300",
                "region": '<script>alert("xss")</script>',
                "deployed_anchors": ['<img src=x onerror="alert(1)">'],
                "anchor_count": 1,
                "plausible_anchors": ['<img src=x onerror="alert(1)">'],
                "stretch_anchors": [],
                "dream_anchors": [],
                "tod_synergy_active": False,
                "topology_zone_type": "<b>Urban</b>",
                "halo_radius_miles": 2.0,
                "spillover_tract_count": 1,
                "spillover_geoids": ["42003010400"],
                "capex_millions": 150,
                "construction_jobs": 400,
                "direct_jobs": 300,
                "local_indirect_jobs": 48.0,
                "local_induced_jobs": 60.0,
                "local_retail_jobs": 30.0,
                "local_jobs_created": 438.0,
                "host_tax_lift": 3500000,
                "housing_lift_pct": 8.0,
                "halo_indirect_jobs": 72.0,
                "halo_induced_jobs": 90.0,
                "halo_retail_jobs": 45.0,
                "halo_total_jobs": 207.0,
                "halo_tax_lift": 1225000.0,
                "halo_housing_lift_pct": 2.4,
                "total_stabilized_jobs": 645,
                "total_annual_tax_yield": 4725000.0,
                "max_build_years": 3,
                "job_categories": ["<svg onload=alert(2)>"],
            }
        ]
        brief_html = export_scenario_html_brief(
            records,
            selected_region='<script>alert("region")</script>',
            scope="active",
            tract_display_names={"42003010300": '<script>alert("tract")</script>'},
            data_provenance={"acs_status": '<script>alert("prov")</script>'},
        )
        assert "<script>" not in brief_html
        assert "<img " not in brief_html
        assert "<svg " not in brief_html
        assert "&lt;script&gt;alert(&quot;region&quot;)&lt;/script&gt;" in brief_html
        assert "&lt;script&gt;alert(&quot;tract&quot;)&lt;/script&gt;" in brief_html
        assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in brief_html

    def test_get_memoized_scenario_exports_caches_html_brief(self):
        gdf = _make_sample_gdf()
        mods = {"42101000100": [FEATURE_OPTIONS[22]]}
        session_state = {}

        with patch(
            "simulation_utils.export_scenario_html_brief",
            wraps=export_scenario_html_brief,
        ) as wrapped_html:
            r1, csv1, json1, html1 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                tract_display_names={"42101000100": "Philadelphia County Tract 1"},
                include_html=True,
            )
            assert wrapped_html.call_count == 1
            assert "<!DOCTYPE html>" in html1

            # Second call with identical inputs hits cache without rebuilding HTML
            r2, csv2, json2, html2 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                tract_display_names={"42101000100": "Philadelphia County Tract 1"},
                include_html=True,
            )
            assert wrapped_html.call_count == 1
            assert html2 == html1
            assert r2 == r1
            assert csv2 == csv1
            assert json2 == json1

            # Changing scope invalidates cache and regenerates HTML
            get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="all",
                tract_display_names={"42101000100": "Philadelphia County Tract 1"},
                include_html=True,
            )
            assert wrapped_html.call_count == 2

    def test_export_scenario_html_brief_renders_overrides_and_sensitivity_matching_json(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010300": [FEATURE_OPTIONS[1], FEATURE_OPTIONS[26]],
        }
        overrides = {
            "42003010300": {
                "capex": 325.5,
                "direct": 640.0,
                "multiplier_scale": 1.4,
                "local_capture": 0.6,
                "halo_tax_ratio": 0.45,
            }
        }
        records = build_scenario_export_records(
            gdf,
            mods,
            "42003010300",
            "Pittsburgh",
            scope="active",
            tract_input_overrides=overrides,
        )
        json_data = json.loads(
            export_scenario_json(records, selected_region="Pittsburgh", scope="active")
        )
        brief_html = export_scenario_html_brief(
            records,
            selected_region="Pittsburgh",
            scope="active",
            tract_display_names={"42003010300": "Allegheny County Tract 103"},
        )

        # Calibration overrides disclosure
        assert "Custom Calibration Active (1 Tract)" in brief_html
        assert "Calibration Overrides &amp; Assumptions" in brief_html
        assert "$325.5M" in brief_html
        assert "640" in brief_html
        assert "1.40x" in brief_html
        assert "60% / 40%" in brief_html
        assert "Halo tax ratio: 45%" in brief_html

        # Low / Base / High sensitivity table matches export_scenario_json summary
        assert "Sensitivity Range Analysis (Low / Base / High)" in brief_html
        band = json_data["summary"]["sensitivity_band"]
        for metric_key in ("local_jobs_created", "halo_jobs"):
            for bound in ("low", "base", "high"):
                assert f"{round(band[metric_key][bound]):,}" in brief_html
        for bound in ("low", "base", "high"):
            assert f"${round(band['total_annual_tax_lift'][bound]):,}" in brief_html

    def test_export_scenario_html_brief_escapes_override_tract_metadata(self):
        gdf = _make_sample_gdf()
        mods = {"42003010300": [FEATURE_OPTIONS[1]]}
        overrides = {"42003010300": {"capex": 200.0, "multiplier_scale": 1.25}}
        records = build_scenario_export_records(
            gdf,
            mods,
            "42003010300",
            "Pittsburgh",
            scope="active",
            tract_input_overrides=overrides,
        )
        brief_html = export_scenario_html_brief(
            records,
            selected_region="Pittsburgh",
            scope="active",
            tract_display_names={"42003010300": '<script>alert("ovr")</script>'},
        )
        assert "<script>" not in brief_html
        assert "&lt;script&gt;alert(&quot;ovr&quot;)&lt;/script&gt;" in brief_html


class TestAnchorRecommendations:
    @pytest.mark.parametrize(
        ("baseline_jobs", "detected_features", "expected_likely", "expected_dream"),
        [
            # > 3000 jobs: has_med and not has_edu
            (
                4500,
                ["Hospital", "Bank"],
                "Medium / Regional-Scale College / University",
                "Large / Enterprise Mega-Scale Tech / R&D Campus",
            ),
            # > 3000 jobs: has_edu and not has_med
            (
                3001,
                ["University"],
                "Medium / Regional-Scale Hospital / Medical Center",
                "Large / Enterprise Mega-Scale Advanced Manufacturing",
            ),
            # > 3000 jobs: both med and edu
            (
                5000,
                ["Clinic", "College"],
                "Medium / Regional Bus Rapid Transit (BRT) Corridor",
                "Large / Enterprise Smart Freight Corridor",
            ),
            # > 3000 jobs: neither med nor edu
            (
                3500,
                [],
                "Medium / Regional Bus Rapid Transit (BRT) Corridor",
                "Large / Enterprise Smart Freight Corridor",
            ),
            # 801..3000 jobs: has_food and has_fin (also checks upper boundary 3000)
            (
                3000,
                ["Supermarket", "Bank"],
                "Small / Community-Scale Childcare Facility",
                "Medium / Regional-Scale Hospital / Medical Center",
            ),
            # 801..3000 jobs: has_food and not has_fin
            (
                1500,
                ["Mall"],
                "Small / Community-Scale Bank / Financial Institution",
                "Medium / Regional-Scale Tech / R&D Campus",
            ),
            # 801..3000 jobs: no food
            (
                801,
                ["Bank"],
                "Small / Community-Scale Grocery Store / Supermarket",
                "Large / Enterprise Mega-Scale Hospital / Medical Center",
            ),
            # <= 800 jobs: has_food (also checks boundary 800)
            (
                800,
                ["Convenience"],
                "Small / Community EV Charging & Micro-Grid Hub",
                "Medium / Regional-Scale Advanced Manufacturing",
            ),
            # <= 800 jobs: no food
            (
                250,
                [],
                "Small / Community-Scale Childcare Facility",
                "Small / Community-Scale Bank / Financial Institution",
            ),
            # Edge case: None / NaN jobs and None features
            (
                None,
                None,
                "Small / Community-Scale Childcare Facility",
                "Small / Community-Scale Bank / Financial Institution",
            ),
        ],
    )
    def test_all_branches_return_canonical_feature_options_and_io_matrix_keys(
        self,
        baseline_jobs,
        detected_features,
        expected_likely,
        expected_dream,
    ):
        likely, dream = recommend_tract_anchors(baseline_jobs, detected_features)
        assert likely == expected_likely
        assert dream == expected_dream
        assert likely in FEATURE_OPTIONS
        assert likely in IO_MATRIX
        assert dream in FEATURE_OPTIONS
        assert dream in IO_MATRIX

    def test_apply_recommended_anchor_is_idempotent_and_validates_catalog(self):
        mods: dict[str, list[str]] = {}
        anchor_a = "Medium / Regional-Scale College / University"
        anchor_b = "Large / Enterprise Mega-Scale Tech / R&D Campus"

        updated, added = apply_recommended_anchor(mods, "42003020100", anchor_a)
        assert added is True
        assert updated == [anchor_a]
        assert mods["42003020100"] == [anchor_a]

        # Re-applying the same anchor does not duplicate it
        updated_dup, added_dup = apply_recommended_anchor(mods, "42003020100", anchor_a)
        assert added_dup is False
        assert updated_dup == [anchor_a]
        assert mods["42003020100"] == [anchor_a]

        # Applying a second distinct anchor appends it cleanly
        updated_both, added_second = apply_recommended_anchor(mods, "42003020100", anchor_b)
        assert added_second is True
        assert updated_both == [anchor_a, anchor_b]
        assert mods["42003020100"] == [anchor_a, anchor_b]

        # Reject non-canonical anchor names
        with pytest.raises(ValueError, match="canonical IO_MATRIX"):
            apply_recommended_anchor(mods, "42003020100", "Medium / Regional Hospital")


class TestSpatialIndexAndVectorizedRerunHelpers:
    def test_find_clicked_tract_geoid_matches_polygon_and_handles_edges(self):
        gdf = _make_sample_gdf()
        # Inside Pittsburgh tract (-80.02..-79.97, 40.42..40.46)
        assert find_clicked_tract_geoid(gdf, 40.44, -79.995) == "42003010300"
        # Inside Philadelphia tract (-75.19..-75.14, 39.93..39.97)
        assert find_clicked_tract_geoid(gdf, 39.95, -75.16) == "42101000100"
        # Outside all tracts
        assert find_clicked_tract_geoid(gdf, 41.50, -78.00) is None
        # Empty / None / non-finite edge cases
        assert find_clicked_tract_geoid(None, 40.44, -79.995) is None
        assert find_clicked_tract_geoid(gpd.GeoDataFrame(), 40.44, -79.995) is None
        assert find_clicked_tract_geoid(gdf, float("nan"), -79.995) is None
        assert find_clicked_tract_geoid(gdf, None, -79.995) is None  # type: ignore[arg-type]

    def test_find_clicked_tract_geoid_overlapping_polygons_respects_sorted_position_and_null_geoms(
        self,
    ):
        poly_a = Polygon([(-80.05, 40.40), (-79.95, 40.40), (-79.95, 40.50), (-80.05, 40.50)])
        poly_b = Polygon([(-80.02, 40.42), (-79.98, 40.42), (-79.98, 40.46), (-80.02, 40.46)])
        gdf = gpd.GeoDataFrame(
            {"GEOID": ["42003000000", "42003000001", "42003000002", "42003000003"]},
            geometry=[None, Polygon(), poly_a, poly_b],
            index=[10, 20, 30, 40],
            crs="EPSG:4326",
        )
        # Click inside overlap of poly_a (pos 2) and poly_b (pos 3) returns first sorted position
        assert find_clicked_tract_geoid(gdf, 40.44, -80.00) == "42003000002"

    def test_extract_tract_osm_amenities_uses_sindex_and_tag_priority(self):
        tract_poly = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
        infra = gpd.GeoDataFrame(
            {
                "amenity": ["hospital", None, "", np.nan, "bank"],
                "healthcare": ["clinic", "urgent_care", None, None, None],
                "shop": [None, None, "supermarket", "mall", None],
            },
            geometry=[
                Point(-80.00, 40.44),  # inside -> amenity wins ("Hospital")
                Point(-79.99, 40.44),  # inside -> healthcare fallback ("Urgent Care")
                Point(-79.98, 40.43),  # inside -> shop fallback ("Supermarket")
                Point(-79.98, 40.45),  # inside -> shop fallback over NaN ("Mall")
                Point(-75.15, 39.95),  # outside -> ignored ("Bank")
            ],
            crs="EPSG:4326",
        )
        assert extract_tract_osm_amenities(infra, tract_poly) == [
            "Hospital",
            "Mall",
            "Supermarket",
            "Urgent Care",
        ]

    def test_extract_tract_osm_amenities_handles_missing_columns_and_empty_inputs(self):
        tract_poly = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
        shop_only = gpd.GeoDataFrame(
            {"shop": ["supermarket", "supermarket"]},
            geometry=[Point(-80.00, 40.44), Point(-79.99, 40.43)],
            crs="EPSG:4326",
        )
        assert extract_tract_osm_amenities(shop_only, tract_poly) == ["Supermarket"]

        no_tag_cols = gpd.GeoDataFrame(
            {"name": ["Unknown"]},
            geometry=[Point(-80.00, 40.44)],
            crs="EPSG:4326",
        )
        assert extract_tract_osm_amenities(no_tag_cols, tract_poly) == []
        assert extract_tract_osm_amenities(None, tract_poly) == []
        assert extract_tract_osm_amenities(gpd.GeoDataFrame(), tract_poly) == []
        assert extract_tract_osm_amenities(shop_only, None) == []
        assert extract_tract_osm_amenities(shop_only, Polygon()) == []

    def test_build_permit_heatmap_points_matches_legacy_structure_and_filters_invalid_geoms(self):
        permits = gpd.GeoDataFrame(
            {"cost": [150000.0, 250000.0, 300000.0, 450000.0]},
            geometry=[
                Point(-79.99, 40.44),
                None,
                Point(),
                Point(-79.95, 40.45),
            ],
            crs="EPSG:4326",
        )
        assert build_permit_heatmap_points(permits) == [
            [40.44, -79.99, 150000.0],
            [40.45, -79.95, 450000.0],
        ]
        assert build_permit_heatmap_points(None) == []
        assert build_permit_heatmap_points(gpd.GeoDataFrame()) == []
        assert (
            build_permit_heatmap_points(
                gpd.GeoDataFrame({"other": [1]}, geometry=[Point(-79.99, 40.44)], crs="EPSG:4326")
            )
            == []
        )

    def test_scoped_export_display_names_and_cache_invalidation(self):
        gdf = _make_sample_gdf()
        gdf["tract_display_name"] = [
            "Allegheny County — Census Tract 103",
            "Allegheny County — Census Tract 104",
            "Philadelphia County — Census Tract 1",
            "Philadelphia County — Census Tract 2",
        ]

        # scope="all" falls back to [selected_geoid] when tract_modifications has no active entries
        assert resolve_scenario_export_geoids({}, "42003010300", scope="all") == ["42003010300"]
        assert resolve_scenario_export_geoids({"42101000100": []}, "42003010300", scope="all") == [
            "42003010300"
        ]
        assert resolve_scenario_export_geoids(
            {"42101000100": [FEATURE_OPTIONS[0]], "42003010300": [FEATURE_OPTIONS[1]]},
            "42101000100",
            scope="all",
        ) == ["42003010300", "42101000100"]

        scoped = build_scoped_tract_display_names(
            gdf,
            ["42101000100"],
            fallback_names={"42101000100": "Philadelphia County — Census Tract 1"},
        )
        assert scoped == {"42101000100": "Philadelphia County — Census Tract 1"}

        scoped_multi = build_scoped_tract_display_names(
            gdf,
            ["42003010300", "42101000100"],
            fallback_names={"42101000100": "Philadelphia County — Census Tract 1"},
        )
        assert scoped_multi == {
            "42003010300": "Allegheny County — Census Tract 103",
            "42101000100": "Philadelphia County — Census Tract 1",
        }

        # Cache hit when caller passes a full display-name map and an unrelated tract name changes
        session_state: dict[str, object] = {}
        mods = {"42101000100": [FEATURE_OPTIONS[22]]}
        full_names = {
            "42003010300": "Allegheny County — Census Tract 103",
            "42003010400": "Allegheny County — Census Tract 104",
            "42101000100": "Philadelphia County — Census Tract 1",
            "42101000200": "Philadelphia County — Census Tract 2",
        }
        with patch(
            "simulation_utils.export_scenario_html_brief",
            wraps=export_scenario_html_brief,
        ) as wrapped_html:
            _, _, _, html1 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                tract_display_names=full_names,
                include_html=True,
            )
            assert wrapped_html.call_count == 1
            assert "Philadelphia County — Census Tract 1" in html1

            # Mutating an unrelated tract's display name MUST NOT invalidate active-tract cache
            mutated_unrelated = {**full_names, "42003010300": "Renamed Unrelated Tract"}
            _, _, _, html2 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                tract_display_names=mutated_unrelated,
                include_html=True,
            )
            assert wrapped_html.call_count == 1
            assert html2 == html1

            # Mutating the active target tract's display name MUST invalidate cache
            mutated_target = {**full_names, "42101000100": "Philadelphia Center City Tract 1"}
            _, _, _, html3 = get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=mods,
                selected_geoid="42101000100",
                selected_region="Philadelphia",
                scope="active",
                tract_display_names=mutated_target,
                include_html=True,
            )
            assert wrapped_html.call_count == 2
            assert "Philadelphia Center City Tract 1" in html3


class TestEconomicIndicatorsAndFourTierFiscal:
    def test_all_29_io_matrix_anchors_define_valid_indicators_and_4tier_taxes(self):
        assert len(IO_MATRIX) == 29
        legacy_keys = {
            "capex",
            "const",
            "direct",
            "indirect",
            "induced",
            "tax",
            "retail",
            "housing",
        }
        new_keys = {
            "labor_income",
            "value_added",
            "economic_output",
            "tax_federal",
            "tax_state",
            "tax_county",
            "tax_municipal",
        }
        for name, entry in IO_MATRIX.items():
            assert legacy_keys.issubset(entry.keys()), f"Missing legacy keys in {name}"
            assert new_keys.issubset(entry.keys()), f"Missing new keys in {name}"
            assert 0 < entry["labor_income"] <= entry["value_added"] <= entry["economic_output"], (
                f"Economic accounting identity violated for {name}"
            )
            assert entry["tax_federal"] > 0
            assert entry["tax_state"] > 0
            assert entry["tax_county"] > 0
            assert entry["tax_municipal"] > 0
            assert entry["tax_municipal"] == entry["tax"], (
                f"Municipal tax must stay aligned with legacy tax for {name}"
            )

    def test_preset_baseline_totals_sums_new_indicators_and_tax_tiers(self):
        anchors = [
            "Small / Community-Scale Hospital / Medical Center",
            "Medium / Regional-Scale Tech / R&D Campus",
        ]
        totals = compute_preset_baseline_totals(anchors)
        e0 = IO_MATRIX[anchors[0]]
        e1 = IO_MATRIX[anchors[1]]
        assert totals["labor_income"] == pytest.approx(e0["labor_income"] + e1["labor_income"])
        assert totals["value_added"] == pytest.approx(e0["value_added"] + e1["value_added"])
        assert totals["economic_output"] == pytest.approx(
            e0["economic_output"] + e1["economic_output"]
        )
        assert totals["tax_federal"] == pytest.approx(e0["tax_federal"] + e1["tax_federal"])
        assert totals["tax_state"] == pytest.approx(e0["tax_state"] + e1["tax_state"])
        assert totals["tax_county"] == pytest.approx(e0["tax_county"] + e1["tax_county"])
        assert totals["tax_municipal"] == pytest.approx(totals["tax"])

    def test_projection_identities_and_4tier_tax_alignment(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = ["Medium / Regional-Scale Hospital / Medical Center"]
        proj = compute_tract_io_projection("42003010300", row, anchors)

        # Direct, Indirect, Induced, and Total accounting identities
        for prefix in ("direct", "indirect", "induced", "total", "local", "halo"):
            li = proj[f"{prefix}_labor_income"]
            va = proj[f"{prefix}_value_added"]
            out = proj[f"{prefix}_economic_output"]
            assert 0 < li <= va <= out, f"Identity failed for {prefix}"

        # Component additivity
        assert proj["total_labor_income"] == pytest.approx(
            proj["direct_labor_income"]
            + proj["indirect_labor_income"]
            + proj["induced_labor_income"]
        )
        assert proj["total_value_added"] == pytest.approx(
            proj["direct_value_added"] + proj["indirect_value_added"] + proj["induced_value_added"]
        )
        assert proj["total_economic_output"] == pytest.approx(
            proj["direct_economic_output"]
            + proj["indirect_economic_output"]
            + proj["induced_economic_output"]
        )
        assert proj["local_labor_income"] + proj["halo_labor_income"] == pytest.approx(
            proj["total_labor_income"]
        )
        assert proj["local_value_added"] + proj["halo_value_added"] == pytest.approx(
            proj["total_value_added"]
        )
        assert proj["local_economic_output"] + proj["halo_economic_output"] == pytest.approx(
            proj["total_economic_output"]
        )

        # 4-tier fiscal alignment with legacy keys
        assert proj["host_tax_municipal"] == proj["tot_tax"]
        assert proj["halo_tax_municipal"] == pytest.approx(proj["halo_tax"])
        assert proj["total_tax_municipal"] == pytest.approx(proj["tot_tax"] + proj["halo_tax"])
        assert proj["host_tax_total"] == (
            proj["host_tax_federal"]
            + proj["host_tax_state"]
            + proj["host_tax_county"]
            + proj["host_tax_municipal"]
        )
        assert proj["halo_tax_total"] == pytest.approx(
            proj["halo_tax_federal"]
            + proj["halo_tax_state"]
            + proj["halo_tax_county"]
            + proj["halo_tax_municipal"]
        )
        assert proj["total_multi_tier_tax"] == pytest.approx(
            proj["host_tax_total"] + proj["halo_tax_total"]
        )

    def test_overrides_and_synergy_scale_indicators_and_4tier_taxes_consistently(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        anchors = [
            "Medium / Regional-Scale Hospital / Medical Center",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
        ]
        base_proj = compute_tract_io_projection("42003010300", row, anchors)
        assert base_proj["synergy_active"] is True
        assert base_proj["synergy_multiplier"] == 1.25

        # Double direct jobs, 1.5x multiplier_scale, 0.7 local_capture, 0.5 halo_tax_ratio
        base_direct_sum = IO_MATRIX[anchors[0]]["direct"] + IO_MATRIX[anchors[1]]["direct"]
        scaled_proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={
                "direct": base_direct_sum * 2,
                "multiplier_scale": 1.5,
                "local_capture": 0.70,
                "halo_tax_ratio": 0.50,
            },
        )
        # Direct labor income doubles when direct jobs double
        assert scaled_proj["direct_labor_income"] == pytest.approx(
            base_proj["direct_labor_income"] * 2.0
        )
        # Host tax tiers scale by direct_ratio (2.0) * multiplier_scale (1.5) = 3.0
        assert scaled_proj["host_tax_federal"] == int(
            (IO_MATRIX[anchors[0]]["tax_federal"] + IO_MATRIX[anchors[1]]["tax_federal"])
            * 3.0
            * 1.25
        )
        assert scaled_proj["host_tax_municipal"] == scaled_proj["tot_tax"]
        # Halo taxes use overridden halo_tax_ratio (0.50)
        assert scaled_proj["halo_tax_state"] == pytest.approx(scaled_proj["host_tax_state"] * 0.50)
        assert scaled_proj["halo_tax_municipal"] == pytest.approx(scaled_proj["halo_tax"])
        # Local vs Halo indicator split reflects 0.70 / 0.30 capture
        secondary_li = scaled_proj["indirect_labor_income"] + scaled_proj["induced_labor_income"]
        assert scaled_proj["halo_labor_income"] == pytest.approx(secondary_li * 0.30)

    def test_sensitivity_band_and_summary_dataframes(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        proj = compute_tract_io_projection(
            "42003010300", row, ["Medium / Regional-Scale Tech / R&D Campus"]
        )
        band = compute_sensitivity_band(proj)
        for key in (
            "total_labor_income",
            "total_value_added",
            "total_economic_output",
            "total_multi_tier_tax_lift",
        ):
            assert band[key]["low"] == pytest.approx(round(band[key]["base"] * 0.8, 2))
            assert band[key]["high"] == pytest.approx(round(band[key]["base"] * 1.2, 2))
            assert band[key]["base"] > 0

        sens_local = build_sensitivity_summary_df(proj, focus="local")
        sens_halo = build_sensitivity_summary_df(proj, focus="halo")
        for df in (sens_local, sens_halo):
            metrics = set(df["Metric"])
            assert "Total Labor Income" in metrics
            assert "Total Value Added (GDP)" in metrics
            assert "Total Economic Output" in metrics
            assert "Total Multi-Tier Tax Lift" in metrics

        ind_df = build_economic_indicator_summary_df(proj)
        assert list(ind_df.index) == ["Direct", "Indirect", "Induced", "Total"]
        assert list(ind_df.columns) == [
            "Employment",
            "Labor Income ($)",
            "Value Added ($)",
            "Economic Output ($)",
        ]
        assert ind_df.loc["Total", "Labor Income ($)"] == pytest.approx(proj["total_labor_income"])
        assert ind_df.loc["Total", "Value Added ($)"] == pytest.approx(proj["total_value_added"])
        assert ind_df.loc["Total", "Economic Output ($)"] == pytest.approx(
            proj["total_economic_output"]
        )

        fiscal_df = build_fiscal_impact_summary_df(proj)
        assert list(fiscal_df.index) == ["Federal", "State", "County", "Municipal", "Total"]
        assert list(fiscal_df.columns) == [
            "Host Tract ($)",
            "Regional Halo ($)",
            "Combined Total ($)",
        ]
        assert fiscal_df.loc["Municipal", "Host Tract ($)"] == pytest.approx(proj["tot_tax"])
        assert fiscal_df.loc["Total", "Combined Total ($)"] == pytest.approx(
            proj["total_multi_tier_tax"]
        )

    @pytest.mark.parametrize(
        "local_capture_override,expected_halo_capture",
        [
            (None, DEFAULT_HALO_CAPTURE),
            (MIN_LOCAL_CAPTURE, round(1.0 - MIN_LOCAL_CAPTURE, 4)),
            (0.50, 0.50),
            (MAX_LOCAL_CAPTURE, round(1.0 - MAX_LOCAL_CAPTURE, 4)),
        ],
    )
    def test_economic_indicator_summary_halo_scope_and_capture_scaling(
        self, local_capture_override, expected_halo_capture
    ):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        overrides = (
            {"local_capture": local_capture_override}
            if local_capture_override is not None
            else None
        )
        proj = compute_tract_io_projection(
            "42003010300",
            row,
            ["Medium / Regional-Scale Tech / R&D Campus"],
            overrides=overrides,
        )
        assert proj["halo_capture"] == pytest.approx(expected_halo_capture)

        halo_df = build_economic_indicator_summary_df(proj, scope="halo")
        combined_df = build_economic_indicator_summary_df(proj, scope="combined")

        # Halo scope omits Host-tract Direct row
        assert list(halo_df.index) == ["Indirect", "Induced", "Total"]
        assert "Direct" not in halo_df.index
        assert list(halo_df.columns) == [
            "Employment",
            "Labor Income ($)",
            "Value Added ($)",
            "Economic Output ($)",
        ]

        # Halo employment rows match halo_indirect, halo_induced + halo_retail, and halo_total_jobs
        assert halo_df.loc["Indirect", "Employment"] == pytest.approx(
            round(proj["halo_indirect"], 1)
        )
        assert halo_df.loc["Induced", "Employment"] == pytest.approx(
            round(proj["halo_induced"] + proj["halo_retail"], 1)
        )
        assert halo_df.loc["Total", "Employment"] == pytest.approx(
            round(proj["halo_total_jobs"], 1)
        )

        # Indirect and Induced dollars scale combined values by halo_capture
        for col, indirect_key, induced_key, total_key in (
            (
                "Labor Income ($)",
                "indirect_labor_income",
                "induced_labor_income",
                "halo_labor_income",
            ),
            (
                "Value Added ($)",
                "indirect_value_added",
                "induced_value_added",
                "halo_value_added",
            ),
            (
                "Economic Output ($)",
                "indirect_economic_output",
                "induced_economic_output",
                "halo_economic_output",
            ),
        ):
            expected_indirect = round(proj[indirect_key] * expected_halo_capture, 2)
            expected_induced = round(proj[induced_key] * expected_halo_capture, 2)
            assert halo_df.loc["Indirect", col] == pytest.approx(expected_indirect)
            assert halo_df.loc["Induced", col] == pytest.approx(expected_induced)
            assert halo_df.loc["Total", col] == pytest.approx(proj[total_key])
            assert halo_df.loc["Indirect", col] + halo_df.loc["Induced", col] == pytest.approx(
                halo_df.loc["Total", col], abs=0.01
            )
            # Confirm halo dollars are strictly scaled vs combined Indirect/Induced
            assert halo_df.loc["Indirect", col] == pytest.approx(
                round(combined_df.loc["Indirect", col] * expected_halo_capture, 2)
            )
            assert halo_df.loc["Induced", col] == pytest.approx(
                round(combined_df.loc["Induced", col] * expected_halo_capture, 2)
            )

    def test_economic_indicator_summary_invalid_scope_raises(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010300"].iloc[0]
        proj = compute_tract_io_projection(
            "42003010300", row, ["Medium / Regional-Scale Tech / R&D Campus"]
        )
        for bad_scope in ("local", "regional", "", "HALO"):
            with pytest.raises(ValueError, match="Unsupported scope"):
                build_economic_indicator_summary_df(proj, scope=bad_scope)

    def test_exports_and_memoization_include_indicators_and_4tier_taxes(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010300": ["Medium / Regional-Scale Hospital / Medical Center"],
            "42101000100": ["Small / Community-Scale Tech / R&D Campus"],
        }
        session_state: dict = {}
        records, csv_text, json_text, html_text = get_memoized_scenario_exports(
            session_state=session_state,
            gdf_mapped=gdf,
            tract_modifications=mods,
            selected_geoid="42003010300",
            selected_region="Pittsburgh <Test>",
            scope="all",
            include_html=True,
        )
        assert len(records) == 2

        # CSV includes new columns and legacy columns
        csv_rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert len(csv_rows) == 2
        for col in (
            "total_labor_income",
            "total_value_added",
            "total_economic_output",
            "host_tax_federal",
            "host_tax_state",
            "host_tax_county",
            "host_tax_municipal",
            "total_multi_tier_tax_yield",
            "host_tax_lift",
            "total_annual_tax_yield",
        ):
            assert col in csv_rows[0]

        # JSON summary includes new totals and sensitivity bands
        parsed = json.loads(json_text)
        summary = parsed["summary"]
        assert summary["total_labor_income"] > 0
        assert summary["total_value_added"] >= summary["total_labor_income"]
        assert summary["total_economic_output"] >= summary["total_value_added"]
        assert summary["total_tax_federal"] > 0
        assert summary["total_tax_state"] > 0
        assert summary["total_tax_county"] > 0
        assert summary["total_tax_municipal"] == pytest.approx(summary["total_annual_tax_yield"])
        assert summary["total_multi_tier_tax_yield"] > summary["total_tax_municipal"]
        assert "total_labor_income" in summary["sensitivity_band"]
        assert "total_multi_tier_tax_lift" in summary["sensitivity_band"]

        # HTML brief includes indicator & 4-tier fiscal tables and escapes dynamic labels
        assert "Economic Indicator Summary (Direct, Indirect &amp; Induced)" in html_text
        assert "4-Tier Fiscal Impact Summary" in html_text
        assert "Federal" in html_text and "State" in html_text and "County" in html_text
        assert "Pittsburgh &lt;Test&gt;" in html_text
        assert "Pittsburgh <Test>" not in html_text

        # Memoization updates when overrides change
        records2, _, json_text2, html_text2 = get_memoized_scenario_exports(
            session_state=session_state,
            gdf_mapped=gdf,
            tract_modifications=mods,
            selected_geoid="42003010300",
            selected_region="Pittsburgh <Test>",
            scope="all",
            tract_input_overrides={"42003010300": {"multiplier_scale": 1.5}},
            include_html=True,
        )
        assert (
            json.loads(json_text2)["summary"]["total_multi_tier_tax_yield"]
            > summary["total_multi_tier_tax_yield"]
        )
        assert html_text2 != html_text
        assert records2 != records


class TestTradeAreaCatchment:
    def _make_concentric_tracts(self) -> gpd.GeoDataFrame:
        """Build 4 tracts at ~1.1 km, ~3.9 km, and ~6.7 km (EPSG:3857) east of host tract."""
        # In EPSG:3857, 1 deg lon == 111,319.5 m; host eastern edge is -79.995
        host = Polygon([(-80.005, 40.435), (-79.995, 40.435), (-79.995, 40.445), (-80.005, 40.445)])
        near_1mi = Polygon(
            [(-79.985, 40.435), (-79.975, 40.435), (-79.975, 40.445), (-79.985, 40.445)]
        )
        mid_3mi = Polygon(
            [(-79.960, 40.435), (-79.950, 40.435), (-79.950, 40.445), (-79.960, 40.445)]
        )
        far_5mi = Polygon(
            [(-79.935, 40.435), (-79.925, 40.435), (-79.925, 40.445), (-79.935, 40.445)]
        )
        distant = Polygon(
            [(-75.190, 39.930), (-75.140, 39.930), (-75.140, 39.970), (-75.190, 39.970)]
        )
        return gpd.GeoDataFrame(
            {
                "GEOID": [
                    "42003020100",
                    "42003020200",
                    "42003020300",
                    "42003020400",
                    "42101000100",
                ]
            },
            geometry=[host, near_1mi, mid_3mi, far_5mi, distant],
            crs="EPSG:4326",
        )

    def test_selected_tract_returns_host_only_without_ring(self):
        gdf = self._make_concentric_tracts()
        lookup = build_spillover_spatial_lookup(gdf)
        res = compute_trade_area_catchment(
            gdf, "42003020100", "Selected Tract", spatial_lookup=lookup
        )
        assert res["is_ring"] is False
        assert res["radius_miles"] == 0
        assert res["radius_m"] == 0.0
        assert res["ring_geometry"] is None
        assert res["intersecting_geoids"] == ["42003020100"]
        assert res["neighbor_geoids"] == []
        assert res["tract_count"] == 1
        assert res["error"] is None

    def test_ring_radii_expand_intersecting_tracts_via_strtree_without_anchors(self):
        gdf = self._make_concentric_tracts()
        lookup = build_spillover_spatial_lookup(gdf)

        assert TRADE_AREA_SCOPE_OPTIONS == (
            "Selected Tract",
            "1-Mile Ring",
            "3-Mile Ring",
            "5-Mile Ring",
        )
        assert TRADE_AREA_RING_RADIUS_METERS["1-Mile Ring"] == pytest.approx(1609.34)
        assert TRADE_AREA_RING_RADIUS_METERS["3-Mile Ring"] == pytest.approx(4828.03)
        assert TRADE_AREA_RING_RADIUS_METERS["5-Mile Ring"] == pytest.approx(8046.72)

        r1 = compute_trade_area_catchment(gdf, "42003020100", "1-Mile Ring", spatial_lookup=lookup)
        r3 = compute_trade_area_catchment(gdf, "42003020100", "3-Mile Ring", spatial_lookup=lookup)
        r5 = compute_trade_area_catchment(gdf, "42003020100", "5-Mile Ring", spatial_lookup=lookup)

        assert r1["is_ring"] is True and r1["ring_geometry"] is not None
        assert set(r1["intersecting_geoids"]) == {"42003020100", "42003020200"}
        assert r1["neighbor_geoids"] == ["42003020200"]
        assert r1["tract_count"] == 2

        assert set(r3["intersecting_geoids"]) == {"42003020100", "42003020200", "42003020300"}
        assert r3["tract_count"] == 3

        assert set(r5["intersecting_geoids"]) == {
            "42003020100",
            "42003020200",
            "42003020300",
            "42003020400",
        }
        assert "42101000100" not in r5["intersecting_geoids"]
        assert r5["tract_count"] == 4

        # Verify spillover halo remains independent (empty when no anchors deployed)
        halo = compute_spillover_halo(gdf, "42003020100", [], spatial_lookup=lookup)
        assert halo["spillover_geoids"] == []


class TestIncentivePackageAndFiscalROI:
    @staticmethod
    def _sample_row() -> pd.Series:
        return pd.Series(
            {
                "GEOID": "42003010300",
                "baseline_jobs": 1200,
                "C000_21": 1200,
                "median_home_value": 240000.0,
                "job_growth": 35,
                "high_wage_growth": 18,
            }
        )

    def test_sanitize_tract_overrides_clamps_incentive_bounds_and_ignores_invalid(self):
        cleaned = sanitize_tract_overrides(
            {
                "abatement_pct": 150.0,
                "abatement_years": 25.6,
                "job_grant_total": -5000.0,
                "infrastructure_outlay": 500000.129,
            }
        )
        assert cleaned["abatement_pct"] == 100.0
        assert cleaned["abatement_years"] == 20
        assert isinstance(cleaned["abatement_years"], int)
        assert cleaned["job_grant_total"] == 0.0
        assert cleaned["infrastructure_outlay"] == 500000.13

        lower_cleaned = sanitize_tract_overrides(
            {
                "abatement_pct": -10.0,
                "abatement_years": -3,
                "job_grant_total": float("nan"),
                "infrastructure_outlay": True,
            }
        )
        assert lower_cleaned["abatement_pct"] == 0.0
        assert lower_cleaned["abatement_years"] == 0
        assert "job_grant_total" not in lower_cleaned
        assert "infrastructure_outlay" not in lower_cleaned

        fractional_years = sanitize_tract_overrides({"abatement_years": 4.6})
        assert fractional_years["abatement_years"] == 5
        assert isinstance(fractional_years["abatement_years"], int)

    def test_projection_zero_incentives_preserves_gross_4tier_tax_and_returns_none_ratios(self):
        row = self._sample_row()
        anchors = ["Small / Community-Scale Hospital / Medical Center"]
        base_proj = compute_tract_io_projection("42003010300", row, anchors)
        zero_proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={
                "abatement_pct": 0.0,
                "abatement_years": 0,
                "job_grant_total": 0.0,
                "infrastructure_outlay": 0.0,
            },
        )

        for key in (
            "host_tax_federal",
            "host_tax_state",
            "host_tax_county",
            "host_tax_municipal",
            "host_tax_total",
            "halo_tax_federal",
            "halo_tax_state",
            "halo_tax_county",
            "halo_tax_municipal",
            "halo_tax_total",
            "total_multi_tier_tax",
        ):
            assert zero_proj[key] == base_proj[key]

        assert base_proj["abated_municipal_tax_total"] == 0.0
        assert base_proj["total_public_outlay"] == 0.0
        assert base_proj["gross_fiscal_impact_10yr"] == pytest.approx(4_500_000.0)
        assert base_proj["net_fiscal_impact_10yr"] == pytest.approx(4_500_000.0)
        assert base_proj["benefit_cost_ratio"] is None
        assert base_proj["public_roi_pct"] is None
        assert base_proj["simple_payback_years"] is None

    def test_projection_incentive_package_computes_outlay_bcr_roi_and_payback(self):
        row = self._sample_row()
        anchors = ["Small / Community-Scale Hospital / Medical Center"]
        proj = compute_tract_io_projection(
            "42003010300",
            row,
            anchors,
            overrides={
                "abatement_pct": 50.0,
                "abatement_years": 5,
                "job_grant_total": 250_000.0,
                "infrastructure_outlay": 500_000.0,
            },
        )

        # Host municipal tax = $450,000/yr
        # Abated tax = 450,000 * 0.50 * 5 = $1,125,000
        # Total public outlay = 1,125,000 + 250,000 + 500,000 = $1,875,000
        # 10-yr gross = $4,500,000; 10-yr net = $2,625,000
        assert proj["host_tax_municipal"] == 450_000
        assert proj["abated_municipal_tax_total"] == pytest.approx(1_125_000.0)
        assert proj["total_public_outlay"] == pytest.approx(1_875_000.0)
        assert proj["gross_fiscal_impact_10yr"] == pytest.approx(4_500_000.0)
        assert proj["net_fiscal_impact_10yr"] == pytest.approx(2_625_000.0)
        assert proj["benefit_cost_ratio"] == pytest.approx(2.4)
        assert proj["public_roi_pct"] == pytest.approx(140.0)
        assert proj["simple_payback_years"] == pytest.approx(4.17)

        comp_df = build_incentive_roi_comparison_df(proj)
        assert list(comp_df.index) == ["10-Year Gross Fiscal Gain", "Total Public Outlay"]
        assert comp_df.loc["10-Year Gross Fiscal Gain", "Amount ($)"] == pytest.approx(4_500_000.0)
        assert comp_df.loc["Total Public Outlay", "Amount ($)"] == pytest.approx(1_875_000.0)

    def test_projection_guards_division_by_zero_when_annual_tax_is_zero(self):
        row = self._sample_row()
        proj = compute_tract_io_projection(
            "42003010300",
            row,
            [],
            overrides={"job_grant_total": 250_000.0, "infrastructure_outlay": 500_000.0},
        )
        assert proj["total_public_outlay"] == pytest.approx(750_000.0)
        assert proj["gross_fiscal_impact_10yr"] == 0.0
        assert proj["net_fiscal_impact_10yr"] == pytest.approx(-750_000.0)
        assert proj["benefit_cost_ratio"] == 0.0
        assert proj["public_roi_pct"] == -100.0
        assert proj["simple_payback_years"] is None

    def test_url_state_roundtrip_preserves_incentive_overrides(self):
        overrides = {
            "42003010300": {
                "abatement_pct": 50.0,
                "abatement_years": 5,
                "job_grant_total": 250_000.0,
                "infrastructure_outlay": 500_000.0,
            }
        }
        encoded = encode_scenario_url_state(
            selected_region="Pittsburgh / Allegheny County",
            selected_geoid="42003010300",
            tract_modifications={
                "42003010300": ["Small / Community-Scale Hospital / Medical Center"]
            },
            tract_input_overrides=overrides,
        )
        decoded = decode_scenario_url_state(
            encoded["params"],
            valid_regions=["Pittsburgh / Allegheny County"],
        )
        assert decoded["tract_input_overrides"]["42003010300"] == overrides["42003010300"]

    def test_export_scenario_html_brief_renders_incentive_roi_and_zero_outlay_states(self):
        row = self._sample_row()
        gdf = gpd.GeoDataFrame(
            [row.to_dict()],
            geometry=[Polygon([(-80.0, 40.4), (-79.99, 40.4), (-79.99, 40.41), (-80.0, 40.41)])],
            crs="EPSG:4326",
        )
        mods = {"42003010300": ["Small / Community-Scale Hospital / Medical Center"]}
        overrides = {
            "42003010300": {
                "abatement_pct": 50.0,
                "abatement_years": 5,
                "job_grant_total": 250_000.0,
                "infrastructure_outlay": 500_000.0,
            }
        }
        records = build_scenario_export_records(
            gdf,
            mods,
            selected_geoid="42003010300",
            selected_region="Pittsburgh <script>alert(1)</script>",
            scope="active",
            tract_input_overrides=overrides,
        )
        html_out = export_scenario_html_brief(
            records,
            selected_region="Pittsburgh <script>alert(1)</script>",
            scope="active",
        )
        assert "Incentive Package &amp; Public ROI" in html_out
        assert "$1.9M" in html_out  # Total public outlay $1,875,000
        assert "+$2.6M" in html_out  # 10-year net fiscal impact $2,625,000
        assert "2.40x" in html_out
        assert "+140.0%" in html_out
        assert "Year 4.2" in html_out
        assert "<script>alert(1)</script>" not in html_out

        # Zero-outlay neutral state
        zero_records = build_scenario_export_records(
            gdf,
            mods,
            selected_geoid="42003010300",
            selected_region="Pittsburgh",
            scope="active",
        )
        zero_html = export_scenario_html_brief(
            zero_records,
            selected_region="Pittsburgh",
            scope="active",
        )
        assert "Incentive Package &amp; Public ROI" in zero_html
        assert "No incentives modeled" in zero_html
        assert ">N/A<" in zero_html
