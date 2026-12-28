import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import requests
from shapely.geometry import Polygon

from simulation_utils import (
    build_halo_breakdown_df,
    build_io_breakdown_df,
    build_phase_timeline_df,
    build_scenario_export_records,
    build_tract_labels,
    clamp_value,
    compute_multi_tract_spillover,
    compute_percentile_bounds,
    compute_spillover_halo,
    compute_tract_io_projection,
    export_scenario_csv,
    export_scenario_json,
    fetch_federal_boundaries,
    fetch_osm_regional,
    fetch_osm_tract,
    fetch_permit_data,
    filter_counterfactual_tracts,
    format_status_warning,
    get_memoized_scenario_exports,
    make_loader_status,
    resolve_region_geoid,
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
            "NAMELSAD": ["Census Tract 103", "Census Tract 104", "Census Tract 1", "Census Tract 2"],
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
        values = pd.Series([-10000] + list(range(-50, 51)) + [50000])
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

    def test_build_tract_labels(self):
        gdf = _make_sample_gdf()
        geoids, labels = build_tract_labels(gdf)
        assert geoids == ["42003010300", "42003010400", "42101000100", "42101000200"]
        assert labels["42101000100"] == "42101000100 — Census Tract 1"


class TestExternalLoaders:
    @patch("simulation_utils.requests.get")
    def test_fetch_permit_data_failure_returns_status(self, mock_get):
        mock_get.side_effect = requests.Timeout("WPRDC timed out")
        gdf, status = fetch_permit_data()
        assert gdf.empty
        assert status["ok"] is False
        assert status["source"] == "WPRDC Commercial Permits"
        assert "timed out" in status["error"]
        assert "WPRDC Commercial Permits" in format_status_warning(status)

    def test_fetch_osm_regional_empty_vs_error(self):
        class InsufficientResponseError(Exception):
            pass

        fake_ox_empty = SimpleNamespace(
            _errors=SimpleNamespace(InsufficientResponseError=InsufficientResponseError),
            features_from_place=MagicMock(side_effect=InsufficientResponseError("No matching features")),
        )
        gdf_empty, status_empty = fetch_osm_regional("Allegheny County, PA", fake_ox_empty)
        assert gdf_empty.empty
        assert status_empty["ok"] is True
        assert format_status_warning(status_empty) is None

        fake_ox_err = SimpleNamespace(
            _errors=SimpleNamespace(InsufficientResponseError=InsufficientResponseError),
            features_from_place=MagicMock(side_effect=requests.ConnectionError("Overpass 504")),
        )
        gdf_err, status_err = fetch_osm_regional("Allegheny County, PA", fake_ox_err)
        assert gdf_err.empty
        assert status_err["ok"] is False
        assert "Overpass 504" in status_err["error"]
        assert "OpenStreetMap (Regional)" in format_status_warning(status_err)

    def test_fetch_osm_tract_handles_network_error(self):
        fake_ox_err = SimpleNamespace(
            _errors=SimpleNamespace(),
            features_from_polygon=MagicMock(side_effect=TimeoutError("Overpass timeout")),
        )
        poly_wkt = "POLYGON ((-80.02 40.42, -79.97 40.42, -79.97 40.46, -80.02 40.46, -80.02 40.42))"
        gdf, status = fetch_osm_tract(poly_wkt, fake_ox_err)
        assert gdf.empty
        assert status["ok"] is False
        assert status["source"] == "OpenStreetMap (Tract)"
        assert "Overpass timeout" in status["error"]

    @patch("simulation_utils.requests.get")
    def test_fetch_federal_boundaries_partial_load(self, mock_get):
        feature = {
            "type": "Feature",
            "properties": {"GEOID": "42003010300", "TRACT": "010300", "NAME": "103"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [[[-80.02, 40.42], [-79.97, 40.42], [-79.97, 40.46], [-80.02, 40.46], [-80.02, 40.42]]],
            },
        }
        page1 = MagicMock(ok=True, status_code=200)
        page1.json.return_value = {"features": [feature] * 1000}
        page2 = MagicMock(ok=False, status_code=503)
        mock_get.side_effect = [page1, page2]

        gdf, status = fetch_federal_boundaries("QCT")
        assert len(gdf) == 1000
        assert status["ok"] is False
        assert status["partial"] is True
        assert status["source"] == "ArcGIS HUD QCT"
        assert "HTTP 503" in status["error"]
        warning = format_status_warning(status)
        assert "Partial Load" in warning
        assert "ArcGIS HUD QCT" in warning

    def test_format_status_warning_strips_html_tags(self):
        status = make_loader_status(
            "OpenStreetMap (Regional)",
            ok=False,
            error="413 Request Entity Too Large <html><head><title>413</title></head><body>nginx</body></html>",
        )
        warning = format_status_warning(status)
        assert "<html>" not in warning
        assert "413 Request Entity Too Large" in warning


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

        filtered_only, _ = filter_counterfactual_tracts(gdf, sim_ids, halo_ids, "Modified Tracts Only")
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
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",       # transit, stretch (<500), 3 yrs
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

        records_all = build_scenario_export_records(gdf, mods, "42101000100", "Philadelphia", scope="all")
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
        proj_phl = compute_tract_io_projection("42101000100", row_phl, mods["42101000100"], halo_phl)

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
        proj_phl = compute_tract_io_projection("42101000100", row_phl, mods["42101000100"], halo_phl)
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
