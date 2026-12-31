from unittest import mock

import geopandas as gpd
import pandas as pd
from shapely.geometry import Polygon

import app
import scenario_snapshots
import simulation_utils


def _make_tracts_gdf() -> gpd.GeoDataFrame:
    return gpd.GeoDataFrame(
        {
            "GEOID": ["42003000100", "42003000200", "42003000300", "42003000400"],
            "NAMELSAD": ["Census Tract 1", "Census Tract 2", "Census Tract 3", "Census Tract 4"],
            "job_growth": [-15.0, 30.0, 5.0, -40.0],
            "high_wage_growth": [0.0, 40.0, 10.0, -10.0],
            "baseline_jobs": [500.0, 1200.0, 800.0, 400.0],
            "C000_21": [500.0, 1200.0, 800.0, 400.0],
            "baseline_home_value": [210000.0, 340000.0, 195000.0, 150000.0],
        },
        geometry=[
            Polygon([(-80.00, 40.44), (-79.99, 40.44), (-79.99, 40.45), (-80.00, 40.45)]),
            Polygon([(-79.99, 40.44), (-79.98, 40.44), (-79.98, 40.45), (-79.99, 40.45)]),
            Polygon([(-79.98, 40.44), (-79.97, 40.44), (-79.97, 40.45), (-79.98, 40.45)]),
            Polygon([(-79.97, 40.44), (-79.96, 40.44), (-79.96, 40.45), (-79.97, 40.45)]),
        ],
        crs="EPSG:4326",
    )


def test_load_scored_core_bundle_caches_scoring_and_reuses_same_sindex(tmp_path):
    app.load_scored_core_bundle.clear()
    missing_manifest = str(tmp_path / "missing_manifest.json")
    sample_tracts = _make_tracts_gdf()
    sample_acs = {
        "status": "live",
        "data": pd.DataFrame(
            {
                "GEOID": ["42003000100", "42003000200"],
                "acs_home_value": [210000.0, 340000.0],
            }
        ),
        "loaded_at": "2026-12-30 18:00 UTC",
        "error": None,
    }
    sample_qct = gpd.GeoDataFrame(
        {"GEOID": ["42003000100"]},
        geometry=[sample_tracts.geometry.iloc[0]],
        crs="EPSG:4326",
    )
    sample_oz = gpd.GeoDataFrame(
        {"TRACT": ["42003000400"]},
        geometry=[sample_tracts.geometry.iloc[3]],
        crs="EPSG:4326",
    )

    args = (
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
    )

    with (
        mock.patch.object(
            app, "load_census_data", return_value=(sample_tracts, "2026-12-30 18:00 UTC")
        ),
        mock.patch.object(app, "load_acs_home_values", return_value=sample_acs),
        mock.patch.object(
            app,
            "load_federal_boundaries",
            side_effect=lambda layer_type, _url, **_kwargs: (
                (sample_qct, "2026-12-30 18:01 UTC")
                if layer_type == "QCT"
                else (sample_oz, "2026-12-30 18:02 UTC")
            ),
        ),
        mock.patch.object(
            app, "merge_acs_home_values", wraps=app.merge_acs_home_values
        ) as spy_merge,
        mock.patch.object(
            app, "score_investment_risk", wraps=app.score_investment_risk
        ) as spy_score,
        mock.patch.object(
            app,
            "build_spillover_spatial_lookup",
            wraps=simulation_utils.build_spillover_spatial_lookup,
        ) as spy_lookup,
    ):
        first = app.load_scored_core_bundle(
            *args, _api_key="secret", manifest_path=missing_manifest
        )
        second = app.load_scored_core_bundle(
            *args, _api_key="secret", manifest_path=missing_manifest
        )

    assert spy_merge.call_count == 1
    assert spy_score.call_count == 1
    assert spy_lookup.call_count == 1

    assert first is second
    assert first["gdf_mapped"] is second["gdf_mapped"]
    assert first["spatial_lookup"]["sindex"] is not None
    assert first["spatial_lookup"]["sindex"] is second["spatial_lookup"]["sindex"]

    expected_merged = app.merge_acs_home_values(sample_tracts, sample_acs, "2023")
    expected_scored, expected_opp, expected_risk = app.score_investment_risk(
        expected_merged, sample_qct, sample_oz
    )
    assert (
        first["gdf_mapped"]["Investment_Rating"].tolist()
        == expected_scored["Investment_Rating"].tolist()
    )
    assert (
        first["gdf_mapped"]["home_value_display"].tolist()
        == expected_scored["home_value_display"].tolist()
    )
    assert first["gdf_high_opp"]["GEOID"].tolist() == expected_opp["GEOID"].tolist()
    assert first["gdf_high_risk"]["GEOID"].tolist() == expected_risk["GEOID"].tolist()
    app.load_scored_core_bundle.clear()


def test_load_scored_core_bundle_uses_local_snapshots_with_zero_http_calls():
    app.load_scored_core_bundle.clear()
    app.load_census_snapshot.clear()
    app.load_federal_boundaries.clear()
    app.load_federal_boundaries_snapshot.clear()
    config = app.build_data_config()

    with (
        mock.patch.object(
            app, "load_census_data", side_effect=AssertionError("Live Census must not be called")
        ),
        mock.patch.object(
            app, "load_acs_home_values", side_effect=AssertionError("Live ACS must not be called")
        ),
        mock.patch.object(
            app, "get_http_session", side_effect=AssertionError("HTTP session must not be called")
        ),
        mock.patch.object(
            app.requests, "get", side_effect=AssertionError("requests.get must not be called")
        ),
    ):
        bundle = app.load_scored_core_bundle(
            config["lodes_xwalk_url"],
            config["lodes_start_wac_url"],
            config["lodes_end_wac_url"],
            config["tiger_tract_url"],
            config["acs_api_url"],
            config["acs_year"],
            config["acs_timeout_seconds"],
            bool(config["census_api_key"]),
            config["qct_service_url"],
            config["oz_service_url"],
            _api_key=config["census_api_key"],
        )

    assert len(bundle["gdf_mapped"]) == 3446
    assert bundle["qct_status"]["status"] == "ok"
    assert bundle["oz_status"]["status"] == "ok"
    assert bundle["spatial_lookup"]["sindex"] is not None
    app.load_scored_core_bundle.clear()


def test_compute_multi_tract_spillover_reuses_lookup_and_precomputed_primary_halo():
    gdf = _make_tracts_gdf()
    mods = {
        "42003000100": ["Small / Community-Scale Grocery Store / Supermarket"],
        "42003000300": ["Small / Community-Scale Bank / Financial Institution"],
    }
    baseline_sim, baseline_halo = simulation_utils.compute_multi_tract_spillover(gdf, mods)

    shared_lookup = simulation_utils.build_spillover_spatial_lookup(gdf)
    primary_halo = simulation_utils.compute_spillover_halo(
        gdf,
        "42003000100",
        mods["42003000100"],
        spatial_lookup=shared_lookup,
    )

    with (
        mock.patch.object(
            simulation_utils,
            "build_spillover_spatial_lookup",
            wraps=simulation_utils.build_spillover_spatial_lookup,
        ) as spy_lookup,
        mock.patch.object(
            simulation_utils,
            "compute_spillover_halo",
            wraps=simulation_utils.compute_spillover_halo,
        ) as spy_halo,
    ):
        reused_sim, reused_halo = simulation_utils.compute_multi_tract_spillover(
            gdf,
            mods,
            spatial_lookup=shared_lookup,
            precomputed_halos={"42003000100": primary_halo},
        )

    assert spy_lookup.call_count == 0
    assert spy_halo.call_count == 1
    assert spy_halo.call_args_list[0].args[1] == "42003000300"
    assert reused_sim == baseline_sim
    assert reused_halo == baseline_halo


def test_get_memoized_spillover_results_single_pass_and_cache_invalidation():
    gdf = _make_tracts_gdf()
    shared_lookup = simulation_utils.build_spillover_spatial_lookup(gdf)
    mods = {
        "42003000100": ["Small / Community-Scale Grocery Store / Supermarket"],
        "42003000300": ["Small / Community-Scale Bank / Financial Institution"],
    }
    state: dict = {}

    with (
        mock.patch.object(
            simulation_utils,
            "build_spillover_spatial_lookup",
            wraps=simulation_utils.build_spillover_spatial_lookup,
        ) as spy_lookup,
        mock.patch.object(
            simulation_utils,
            "compute_spillover_halo",
            wraps=simulation_utils.compute_spillover_halo,
        ) as spy_halo,
    ):
        res1 = simulation_utils.get_memoized_spillover_results(
            state, gdf, "2026-12-30 18:00 UTC", "42003000100", mods, spatial_lookup=shared_lookup
        )
        # Identical rerun hits session memoization with zero calls
        res2 = simulation_utils.get_memoized_spillover_results(
            state, gdf, "2026-12-30 18:00 UTC", "42003000100", mods, spatial_lookup=shared_lookup
        )
        assert spy_lookup.call_count == 0
        # Called once per unique modified tract (2 tracts total, primary_geoid not recomputed)
        assert spy_halo.call_count == 2
        assert res1 == res2

        # Changing dataset timestamp invalidates cache
        simulation_utils.get_memoized_spillover_results(
            state, gdf, "2026-12-30 19:00 UTC", "42003000100", mods, spatial_lookup=shared_lookup
        )
        assert spy_halo.call_count == 4


def test_build_scenario_comparison_with_geoid_to_pos_makes_zero_lookup_calls():
    gdf = _make_tracts_gdf()
    snapshots = {
        "Baseline": {
            "created_at": "2026-12-30T18:00:00Z",
            "tract_modifications": {
                "42003000100": ["Small / Community-Scale Grocery Store / Supermarket"],
            },
        },
        "Expansion A": {
            "created_at": "2026-12-30T18:05:00Z",
            "tract_modifications": {
                "42003000100": ["Medium / Regional-Scale Hospital / Medical Center"],
                "42003000200": ["Small / Community-Scale Bank / Financial Institution"],
            },
        },
        "Expansion B": {
            "created_at": "2026-12-30T18:10:00Z",
            "tract_modifications": {
                "42003000300": ["Medium / Regional-Scale Tech / R&D Campus"],
            },
        },
    }

    expected = scenario_snapshots.build_scenario_comparison(
        gdf, snapshots, "Baseline", ["Expansion A", "Expansion B"]
    )
    geoid_to_pos = simulation_utils.build_spillover_spatial_lookup(gdf)["geoid_to_pos"]

    with mock.patch.object(
        scenario_snapshots,
        "build_spillover_spatial_lookup",
        wraps=simulation_utils.build_spillover_spatial_lookup,
    ) as spy_lookup:
        actual = scenario_snapshots.build_scenario_comparison(
            gdf,
            snapshots,
            "Baseline",
            ["Expansion A", "Expansion B"],
            geoid_to_pos=geoid_to_pos,
        )

    assert spy_lookup.call_count == 0
    assert actual["comparison_records"] == expected["comparison_records"]
    assert actual["comparison_df"].equals(expected["comparison_df"])


def test_get_memoized_scenario_comparison_skips_recomputation_and_serialization():
    gdf = _make_tracts_gdf()
    geoid_to_pos = simulation_utils.build_spillover_spatial_lookup(gdf)["geoid_to_pos"]
    snapshots = {
        "Baseline": {
            "created_at": "2026-12-30T18:00:00Z",
            "tract_modifications": {
                "42003000100": ["Small / Community-Scale Grocery Store / Supermarket"],
            },
        },
        "Growth": {
            "created_at": "2026-12-30T18:05:00Z",
            "tract_modifications": {
                "42003000200": ["Medium / Regional-Scale Hospital / Medical Center"],
            },
        },
    }
    state: dict = {}

    with (
        mock.patch.object(
            scenario_snapshots,
            "build_scenario_comparison",
            wraps=scenario_snapshots.build_scenario_comparison,
        ) as spy_cmp,
        mock.patch.object(
            scenario_snapshots,
            "export_comparison_csv",
            wraps=scenario_snapshots.export_comparison_csv,
        ) as spy_csv,
        mock.patch.object(
            scenario_snapshots,
            "export_scenarios_json",
            wraps=scenario_snapshots.export_scenarios_json,
        ) as spy_json,
    ):
        cmp1, csv1, json1 = scenario_snapshots.get_memoized_scenario_comparison(
            state,
            gdf,
            snapshots,
            "Baseline",
            ["Growth"],
            geoid_to_pos=geoid_to_pos,
            dataset_timestamp="2026-12-30 18:00 UTC",
        )
        cmp2, csv2, json2 = scenario_snapshots.get_memoized_scenario_comparison(
            state,
            gdf,
            snapshots,
            "Baseline",
            ["Growth"],
            geoid_to_pos=geoid_to_pos,
            dataset_timestamp="2026-12-30 18:00 UTC",
        )
        assert spy_cmp.call_count == 1
        assert spy_csv.call_count == 1
        assert spy_json.call_count == 1
        assert cmp1 is cmp2
        assert csv1 == csv2
        assert json1 == json2

        # Mutating snapshot content invalidates the fingerprint and recomputes
        snapshots["Growth"]["tract_modifications"]["42003000300"] = [
            "Small / Community-Scale Bank / Financial Institution"
        ]
        _cmp3, csv3, json3 = scenario_snapshots.get_memoized_scenario_comparison(
            state,
            gdf,
            snapshots,
            "Baseline",
            ["Growth"],
            geoid_to_pos=geoid_to_pos,
            dataset_timestamp="2026-12-30 18:00 UTC",
        )
        assert spy_cmp.call_count == 2
        assert spy_csv.call_count == 2
        assert spy_json.call_count == 2
        assert csv3 != csv1
        assert json3 != json1


def test_render_data_load_error_banner_clears_data_and_resource_caches():
    with (
        mock.patch.object(app.st, "error"),
        mock.patch.object(app.st, "button", return_value=True),
        mock.patch.object(app.st.cache_data, "clear") as mock_clear_data,
        mock.patch.object(app.st.cache_resource, "clear") as mock_clear_resource,
        mock.patch.object(app.st, "rerun") as mock_rerun,
    ):
        app.render_data_load_error_banner(
            title="Error",
            summary="Summary",
            setup_hints=["Hint 1"],
            retry_key="retry_test",
        )

    mock_clear_data.assert_called_once()
    mock_clear_resource.assert_called_once()
    mock_rerun.assert_called_once()
