import csv
import io
import json
import tomllib
from pathlib import Path
from unittest.mock import patch

import folium
import geopandas as gpd
import pytest
from shapely.geometry import Polygon

from scenario_snapshots import (
    COMPARISON_METRIC_SPECS,
    MAX_ANCHORS_PER_TRACT,
    MAX_IMPORT_BYTES,
    MAX_SCENARIO_NAME_LEN,
    MAX_SCENARIOS,
    MAX_TRACTS_PER_SCENARIO,
    SCENARIO_SCHEMA_VERSION,
    build_intervention_marker_labels,
    build_scenario_comparison,
    compute_scenario_portfolio,
    delete_scenario_snapshot,
    export_comparison_csv,
    export_scenarios_json,
    import_scenarios_json,
    load_scenario_snapshot,
    normalize_tract_modifications,
    save_scenario_snapshot,
)
from simulation_utils import IO_MATRIX, compute_spillover_halo, compute_tract_io_projection


def _make_sample_gdf() -> gpd.GeoDataFrame:
    """Create a synthetic PA GeoDataFrame matching app.py's baseline_jobs schema."""
    pgh_poly = Polygon([(-80.02, 40.42), (-79.97, 40.42), (-79.97, 40.46), (-80.02, 40.46)])
    pgh_neighbor = Polygon([(-79.97, 40.42), (-79.92, 40.42), (-79.92, 40.46), (-79.97, 40.46)])
    phl_poly = Polygon([(-75.19, 39.93), (-75.14, 39.93), (-75.14, 39.97), (-75.19, 39.97)])

    return gpd.GeoDataFrame(
        {
            "GEOID": ["42003010301", "42003010400", "42101000100"],
            "NAMELSAD": ["Census Tract 103.01", "Census Tract 104", "Census Tract 1"],
            "baseline_jobs": [2000.0, 400.0, 3500.0],
            "job_growth": [50, -40, 120],
            "high_wage_growth": [30, -15, 80],
            "baseline_home_value": [250000.0, 160000.0, 320000.0],
        },
        geometry=[pgh_poly, pgh_neighbor, phl_poly],
        crs="EPSG:4326",
    )


class TestSnapshotCRUDAndIsolation:
    def test_save_rejects_empty_and_duplicate_names_without_overwriting(self):
        snapshots = {}
        ok_empty, msg_empty = save_scenario_snapshot(
            snapshots,
            "   ",
            {"42003010301": ["Small / Community-Scale Bank / Financial Institution"]},
        )
        assert ok_empty is False
        assert "non-empty" in msg_empty.lower()
        assert snapshots == {}

        active_mods = {"42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]}
        ok1, _ = save_scenario_snapshot(snapshots, "Hospital Package", active_mods)
        assert ok1 is True
        assert "Hospital Package" in snapshots
        assert snapshots["Hospital Package"]["created_at"]

        # Duplicate name (different case and extra whitespace) must be rejected without overwriting
        ok_dup, msg_dup = save_scenario_snapshot(
            snapshots,
            "  hospital package  ",
            {"42003010301": ["Small / Community-Scale Grocery Store / Supermarket"]},
        )
        assert ok_dup is False
        assert "already exists" in msg_dup.lower()
        assert snapshots["Hospital Package"]["tract_modifications"] == {
            "42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]
        }

    def test_deep_copy_isolation_on_save_and_load(self):
        snapshots = {}
        working_mods = {
            "42003010301": ["Medium / Regional-Scale Hospital / Medical Center"],
            "42003010400": [],  # empty lists should be stripped
        }
        ok, _ = save_scenario_snapshot(snapshots, "Transit Hospital", working_mods)
        assert ok is True

        # Mutate working state (simulating submitting sim_form_{geoid})
        working_mods["42003010301"].append("Medium / Regional Bus Rapid Transit (BRT) Corridor")
        working_mods["42101000100"] = ["Large / Enterprise Mega-Scale Tech / R&D Campus"]

        # Saved snapshot must be completely unaffected
        assert snapshots["Transit Hospital"]["tract_modifications"] == {
            "42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]
        }

        # Loading returns a deep copy; mutating loaded result must not mutate saved snapshot
        loaded = load_scenario_snapshot(snapshots, "Transit Hospital")
        assert loaded == {"42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]}
        loaded["42003010301"].append("Small / Community-Scale Bank / Financial Institution")
        assert snapshots["Transit Hospital"]["tract_modifications"] == {
            "42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]
        }

    def test_load_snapshot_restores_overrides_and_handles_legacy_snapshots(self):
        snapshots = {}
        saved_mods = {
            "42003010301": ["Medium / Regional-Scale Hospital / Medical Center"],
        }
        saved_overrides = {
            "42003010301": {
                "capex": 210.5,
                "direct": 420.0,
                "multiplier_scale": 1.35,
                "local_capture": 0.55,
            }
        }
        ok, _ = save_scenario_snapshot(
            snapshots,
            "Calibrated Hospital",
            saved_mods,
            tract_input_overrides=saved_overrides,
        )
        assert ok is True

        # Default call preserves legacy return type (tract_modifications dict only)
        legacy_loaded = load_scenario_snapshot(snapshots, "Calibrated Hospital")
        assert legacy_loaded == saved_mods

        # include_overrides=True returns deep-copied (mods, overrides)
        loaded_state = load_scenario_snapshot(
            snapshots, "Calibrated Hospital", include_overrides=True
        )
        assert loaded_state is not None
        loaded_mods, loaded_overrides = loaded_state
        assert loaded_mods == saved_mods
        assert loaded_overrides == saved_overrides

        # Mutating returned overrides must not mutate stored snapshot
        loaded_overrides["42003010301"]["capex"] = 999.0
        assert (
            snapshots["Calibrated Hospital"]["tract_input_overrides"]["42003010301"]["capex"]
            == 210.5
        )

        # Legacy snapshot without tract_input_overrides loads cleanly with empty overrides dict
        snapshots["Legacy Snapshot"] = {
            "name": "Legacy Snapshot",
            "created_at": "2025-01-01T00:00:00+00:00",
            "tract_modifications": {
                "42003010400": ["Small / Community-Scale Bank / Financial Institution"]
            },
        }
        legacy_state = load_scenario_snapshot(snapshots, "Legacy Snapshot", include_overrides=True)
        assert legacy_state == (
            {"42003010400": ["Small / Community-Scale Bank / Financial Institution"]},
            {},
        )

        # Missing snapshot returns None even with include_overrides=True
        assert load_scenario_snapshot(snapshots, "Missing", include_overrides=True) is None

    def test_delete_snapshot(self):
        snapshots = {}
        save_scenario_snapshot(
            snapshots,
            "Temp",
            {"42003010301": ["Small / Community-Scale Bank / Financial Institution"]},
        )
        ok_del, _ = delete_scenario_snapshot(snapshots, "Temp")
        assert ok_del is True
        assert "Temp" not in snapshots
        ok_missing, _ = delete_scenario_snapshot(snapshots, "Temp")
        assert ok_missing is False


class TestExtractedIOCalculatorAndPortfolio:
    def test_compute_tract_io_projection_works_with_baseline_jobs_column(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010301"].iloc[0]
        anchors = [
            "Medium / Regional-Scale Hospital / Medical Center",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
        ]
        proj = compute_tract_io_projection("42003010301", row, anchors)
        assert proj["baseline_jobs"] == 2000
        assert proj["synergy_active"] is True
        # direct = int((300 + 150) * 1.25) = 562
        assert proj["tot_direct"] == 562
        assert proj["tot_capex"] == 270.0
        assert proj["max_build_years"] == 3

    def test_multi_tract_portfolio_aggregation(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010301": [
                "Medium / Regional-Scale Hospital / Medical Center",
                "Medium / Regional Bus Rapid Transit (BRT) Corridor",
            ],
            "42101000100": [
                "Large / Enterprise Mega-Scale Advanced Manufacturing",
            ],
        }
        portfolio = compute_scenario_portfolio(gdf, mods)
        assert portfolio["modified_tract_count"] == 2
        assert portfolio["anchor_count"] == 3
        assert len(portfolio["tract_breakdowns"]) == 2
        assert portfolio["missing_geoids"] == []

        # Tract 1 (Hospital + BRT with 1.25x TOD synergy): capex=270, const=800, direct=562, indirect=225, induced=300, retail=343, tax=6250000, build=3
        # Tract 2 (Mega Manufacturing, no synergy): capex=400, const=1100, direct=600, indirect=550, induced=320, retail=140, tax=3800000, build=5
        assert portfolio["capex_millions"] == pytest.approx(670.0)
        assert portfolio["construction_jobs"] == 1900
        assert portfolio["direct_jobs"] == 562 + 600
        assert portfolio["indirect_jobs"] == 225 + 550
        assert portfolio["induced_jobs"] == 300 + 320
        assert portfolio["retail_jobs"] == 343 + 140
        assert portfolio["host_tax_lift"] == 6250000 + 3800000
        assert portfolio["halo_tax_lift"] == pytest.approx((6250000 + 3800000) * 0.35)
        assert portfolio["total_tax_lift"] == pytest.approx((6250000 + 3800000) * 1.35)
        assert portfolio["max_build_years"] == 5
        # Average housing lift % across the 2 tracts: ((0.16 * 1.25 * 100) + (0.14 * 100)) / 2 = (20.0 + 14.0) / 2 = 17.0
        assert portfolio["housing_lift_pct"] == pytest.approx(17.0)

    def test_empty_portfolio_and_missing_geoid_handling(self):
        gdf = _make_sample_gdf()
        empty_port = compute_scenario_portfolio(gdf, {})
        assert empty_port["modified_tract_count"] == 0
        assert empty_port["capex_millions"] == 0.0
        assert empty_port["max_build_years"] == 0

        missing_port = compute_scenario_portfolio(
            gdf, {"99999999999": ["Small / Community-Scale Bank / Financial Institution"]}
        )
        assert missing_port["modified_tract_count"] == 0
        assert missing_port["missing_geoids"] == ["99999999999"]


class TestComparisonDeltasAndSerialization:
    def test_comparison_deltas_and_csv_export(self):
        gdf = _make_sample_gdf()
        snapshots = {}
        save_scenario_snapshot(
            snapshots,
            "Transit Hospital",
            {
                "42003010301": [
                    "Medium / Regional-Scale Hospital / Medical Center",
                    "Medium / Regional Bus Rapid Transit (BRT) Corridor",
                ]
            },
        )
        save_scenario_snapshot(
            snapshots,
            "Logistics & Mfg",
            {
                "42003010301": [
                    "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub",
                    "Medium / Regional-Scale Advanced Manufacturing",
                ]
            },
        )

        comp = build_scenario_comparison(
            gdf, snapshots, baseline_name="Transit Hospital", comparison_names=["Logistics & Mfg"]
        )
        assert comp["baseline_name"] == "Transit Hospital"
        assert comp["scenario_names"] == ["Transit Hospital", "Logistics & Mfg"]
        assert len(comp["comparison_records"]) == 2

        base_rec, comp_rec = comp["comparison_records"]
        assert base_rec["role"] == "Baseline"
        assert comp_rec["role"] == "Comparison"

        for metric_key, _ in COMPARISON_METRIC_SPECS:
            assert base_rec[f"delta_{metric_key}"] == 0
            expected_delta = round(comp_rec[metric_key] - base_rec[metric_key], 2)
            assert comp_rec[f"delta_{metric_key}"] == pytest.approx(expected_delta)

        # Verify display DataFrame has delta column
        assert "Δ Logistics & Mfg vs Baseline" in comp["comparison_df"].columns

        # Verify UTF-8 CSV export
        csv_text = export_comparison_csv(comp["comparison_records"])
        csv_bytes = csv_text.encode("utf-8")
        reader = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
        assert len(reader) == 2
        assert reader[0]["scenario_name"] == "Transit Hospital"
        assert reader[1]["scenario_name"] == "Logistics & Mfg"
        assert reader[0]["modified_tract_count"] == "1"
        assert "Hospital" in reader[0]["anchors"]
        assert "delta_capex_millions" in reader[1]
        assert "delta_total_tax_lift" in reader[1]
        assert "delta_halo_jobs" in reader[1]

    def test_json_export_and_import_roundtrip_and_error_handling(self):
        gdf = _make_sample_gdf()
        snapshots = {}
        save_scenario_snapshot(
            snapshots,
            "Scenario A",
            {"42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]},
            created_at="2026-01-15T12:00:00+00:00",
        )
        save_scenario_snapshot(
            snapshots,
            "Scenario B",
            {
                "42003010301": ["Small / Community-Scale Grocery Store / Supermarket"],
                "42101000100": ["Medium / Regional-Scale Tech / R&D Campus"],
            },
            created_at="2026-01-15T12:05:00+00:00",
        )

        json_text = export_scenarios_json(gdf, snapshots)
        parsed = json.loads(json_text)
        assert parsed["schema_version"] == SCENARIO_SCHEMA_VERSION
        assert parsed["scenario_count"] == 2
        assert parsed["scenarios"][0]["portfolio_totals"]["capex_millions"] == 150.0
        assert parsed["scenarios"][1]["portfolio_totals"]["modified_tract_count"] == 2

        # Restore into an empty session
        restored, imported_names, warnings = import_scenarios_json(json_text, {})
        assert imported_names == ["Scenario A", "Scenario B"]
        assert warnings == []
        assert restored["Scenario A"]["created_at"] == "2026-01-15T12:00:00+00:00"
        assert restored["Scenario B"]["tract_modifications"] == {
            "42003010301": ["Small / Community-Scale Grocery Store / Supermarket"],
            "42101000100": ["Medium / Regional-Scale Tech / R&D Campus"],
        }

        # Re-importing the same JSON into already-populated session skips duplicates with warnings
        restored_again, imported_again, dup_warnings = import_scenarios_json(json_text, restored)
        assert imported_again == []
        assert len(dup_warnings) == 2
        assert set(restored_again.keys()) == {"Scenario A", "Scenario B"}

        # Malformed JSON raises ValueError
        with pytest.raises(ValueError, match="Invalid JSON"):
            import_scenarios_json("{not valid json", {})

        # Missing 'scenarios' list raises ValueError
        with pytest.raises(ValueError, match="scenarios"):
            import_scenarios_json(json.dumps({"foo": "bar"}), {})


class TestPerformanceRegressions:
    def test_compute_tract_io_projection_identical_without_halo_info(self):
        gdf = _make_sample_gdf()
        row = gdf[gdf["GEOID"] == "42003010301"].iloc[0]
        anchors = [
            "Medium / Regional-Scale Hospital / Medical Center",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
        ]
        halo = compute_spillover_halo(gdf, "42003010301", anchors)
        with_halo = compute_tract_io_projection("42003010301", row, anchors, halo)
        without_halo = compute_tract_io_projection("42003010301", row, anchors)

        halo_only_keys = {"zone_type", "halo_radius_miles", "spillover_geoids"}
        for key, value in with_halo.items():
            if key in halo_only_keys:
                continue
            assert without_halo[key] == value

    def test_portfolio_and_comparison_make_zero_spillover_halo_calls(self):
        gdf = _make_sample_gdf()
        snapshots = {}
        save_scenario_snapshot(
            snapshots,
            "Transit Hospital",
            {
                "42003010301": [
                    "Medium / Regional-Scale Hospital / Medical Center",
                    "Medium / Regional Bus Rapid Transit (BRT) Corridor",
                ]
            },
        )
        save_scenario_snapshot(
            snapshots,
            "Manufacturing Push",
            {
                "42101000100": ["Large / Enterprise Mega-Scale Advanced Manufacturing"],
            },
        )

        with patch("simulation_utils.compute_spillover_halo") as mock_halo:
            portfolio = compute_scenario_portfolio(
                gdf, snapshots["Transit Hospital"]["tract_modifications"]
            )
            comparison = build_scenario_comparison(
                gdf,
                snapshots,
                baseline_name="Transit Hospital",
                comparison_names=["Manufacturing Push"],
            )
            assert mock_halo.call_count == 0
            assert portfolio["modified_tract_count"] == 1
            assert len(comparison["portfolios"]) == 2

    def test_export_scenarios_json_reuses_precomputed_portfolios(self):
        gdf = _make_sample_gdf()
        snapshots = {}
        save_scenario_snapshot(
            snapshots,
            "Scenario A",
            {"42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]},
            created_at="2026-01-15T12:00:00+00:00",
        )
        save_scenario_snapshot(
            snapshots,
            "Scenario B",
            {"42101000100": ["Medium / Regional-Scale Tech / R&D Campus"]},
            created_at="2026-01-15T12:05:00+00:00",
        )

        comparison = build_scenario_comparison(
            gdf,
            snapshots,
            baseline_name="Scenario A",
            comparison_names=["Scenario B"],
        )
        baseline_json = json.loads(
            export_scenarios_json(gdf, snapshots, selected_names=comparison["scenario_names"])
        )

        with patch("scenario_snapshots.compute_scenario_portfolio") as mock_portfolio:
            reused_json = json.loads(
                export_scenarios_json(
                    gdf,
                    snapshots,
                    selected_names=comparison["scenario_names"],
                    portfolios=comparison["portfolios"],
                )
            )
            assert mock_portfolio.call_count == 0

        assert reused_json["scenarios"] == baseline_json["scenarios"]

        # Partial portfolios dict only computes missing scenarios
        with patch(
            "scenario_snapshots.compute_scenario_portfolio",
            wraps=compute_scenario_portfolio,
        ) as wrapped_portfolio:
            partial_json = json.loads(
                export_scenarios_json(
                    gdf,
                    snapshots,
                    selected_names=comparison["scenario_names"],
                    portfolios={"Scenario A": comparison["portfolios"]["Scenario A"]},
                )
            )
            assert wrapped_portfolio.call_count == 1
            assert partial_json["scenarios"] == baseline_json["scenarios"]


class TestAnchorAllowlistAndMarkerEscaping:
    def test_import_drops_unrecognized_and_html_anchors_with_warning(self):
        marker = '<span data-test="xss-marker">INERT</span>'
        valid_anchor = "Medium / Regional-Scale Tech / R&D Campus"
        raw = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {
                        "name": "Only Unrecognized",
                        "tract_modifications": {"42003020100": [marker, "Unknown Anchor"]},
                    },
                    {
                        "name": "Mixed Anchors",
                        "tract_modifications": {"42003020100": [valid_anchor, marker]},
                    },
                ],
            }
        )

        snaps, imported_names, warnings = import_scenarios_json(raw, {})
        assert imported_names == ["Only Unrecognized", "Mixed Anchors"]
        assert len(warnings) == 2
        assert all("skipped unrecognized anchor" in w.lower() for w in warnings)

        loaded_only_unknown = load_scenario_snapshot(snaps, "Only Unrecognized")
        assert loaded_only_unknown == {}
        assert marker not in (loaded_only_unknown or {}).get("42003020100", [])

        loaded_mixed = load_scenario_snapshot(snaps, "Mixed Anchors")
        assert loaded_mixed == {"42003020100": [valid_anchor]}

    def test_normalize_and_load_filter_out_non_io_matrix_anchors(self):
        marker = '<img src=x onerror="alert(1)">'
        valid_anchor = "Medium / Regional-Scale Hospital / Medical Center"
        normalized = normalize_tract_modifications(
            {
                "42003010301": [valid_anchor, marker, "Not In Matrix"],
                "42003010400": [marker],
            }
        )
        assert normalized == {"42003010301": [valid_anchor]}

        # Even if a snapshot dict is mutated directly, load_scenario_snapshot filters it.
        raw_snapshots = {
            "Tampered": {
                "name": "Tampered",
                "created_at": "2026-01-15T12:00:00+00:00",
                "tract_modifications": {"42003010301": [marker, valid_anchor]},
            }
        }
        assert load_scenario_snapshot(raw_snapshots, "Tampered") == {"42003010301": [valid_anchor]}

    def test_folium_marker_labels_escape_html_without_double_escaping(self):
        xss_marker = '<span data-test="xss-marker">INERT</span>'
        valid_anchor = "Medium / Regional-Scale Tech / R&D Campus"
        tract_label = 'Census Tract 42003020100 <script>alert("x")</script>'

        popup_html, tooltip_html, alt_text = build_intervention_marker_labels(
            tract_label, [xss_marker, valid_anchor]
        )

        assert "<span" not in popup_html
        assert "<script>" not in popup_html
        assert "&lt;span data-test=&quot;xss-marker&quot;&gt;INERT&lt;/span&gt;" in popup_html
        assert "Tech / R&amp;D Campus" in popup_html
        assert "R&amp;amp;D" not in popup_html

        assert "<span" not in tooltip_html
        assert "<script>" not in tooltip_html
        assert "&lt;span data-test=&quot;xss-marker&quot;&gt;INERT&lt;/span&gt;" in tooltip_html
        assert "Tech / R&amp;D Campus" in tooltip_html
        assert "R&amp;amp;D" not in tooltip_html

        assert valid_anchor in alt_text

        m = folium.Map(location=[40.44, -79.99], zoom_start=12)
        folium.Marker(
            location=[40.44, -79.99],
            popup=popup_html,
            tooltip=tooltip_html,
            alt=alt_text,
            icon=folium.Icon(color="green", icon="industry", prefix="fa"),
        ).add_to(m)

        rendered = m.get_root().render()
        assert xss_marker not in rendered
        assert '<script>alert("x")</script>' not in rendered
        assert "&lt;span data-test=&quot;xss-marker&quot;&gt;INERT&lt;/span&gt;" in rendered
        assert "Tech / R&amp;D Campus" in rendered
        assert "R&amp;amp;D" not in rendered


class TestCsvFormulaInjectionProtection:
    def test_import_and_comparison_csv_neutralizes_formula_prefixes_and_preserves_deltas(self):
        formula_prefixes = ("=", "+", "-", "@", "\t", "\r")
        valid_anchor = "Small / Community-Scale Bank / Financial Institution"
        bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {
                        "name": "=1+1",
                        "created_at": "@SUM(1,1)",
                        "tract_modifications": {"+42003000000": [valid_anchor]},
                    },
                    {
                        "name": "-1+1",
                        "created_at": "\t=1+1",
                        "tract_modifications": {"42003010301": [valid_anchor]},
                    },
                ],
            }
        )
        snapshots, imported_names, _ = import_scenarios_json(bundle, {})
        assert imported_names == ["=1+1", "-1+1"]
        # Control characters such as \t are stripped from created_at on import
        assert snapshots["-1+1"]["created_at"] == "=1+1"
        # In-memory names stay unescaped for UI/JSON fidelity
        assert "=1+1" in snapshots

        comp = build_scenario_comparison(
            gpd.GeoDataFrame(columns=["GEOID", "geometry"]),
            snapshots,
            baseline_name="=1+1",
            comparison_names=["-1+1"],
        )
        # Inject a negative numeric delta to confirm numeric deltas are preserved
        comp["comparison_records"][1]["delta_capex_millions"] = -12.5

        comp_csv = export_comparison_csv(comp["comparison_records"])
        rows = list(csv.DictReader(io.StringIO(comp_csv)))
        assert len(rows) == 2

        assert rows[0]["scenario_name"] == "'=1+1"
        assert rows[0]["baseline_scenario"] == "'=1+1"
        assert rows[0]["created_at"] == "'@SUM(1,1)"
        assert rows[0]["anchors"] == f"'+42003000000: {valid_anchor}"

        assert rows[1]["scenario_name"] == "'-1+1"
        assert rows[1]["baseline_scenario"] == "'=1+1"
        assert rows[1]["created_at"] == "'=1+1"
        assert rows[1]["delta_capex_millions"] == "-12.5"

        # None of the string cells may start with a formula trigger character
        string_cols = {"scenario_name", "role", "baseline_scenario", "created_at", "anchors"}
        for row in rows:
            for col in string_cols:
                assert not row[col].startswith(formula_prefixes), (
                    f"Unescaped formula prefix in column {col}: {row[col]!r}"
                )

        # JSON export remains unescaped
        exported_json = json.loads(
            export_scenarios_json(gpd.GeoDataFrame(columns=["GEOID", "geometry"]), snapshots)
        )
        assert exported_json["scenarios"][0]["name"] == "=1+1"

    def test_import_scenarios_json_strips_control_chars_from_created_at(self):
        bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {
                        "name": "Clean Timestamp",
                        "created_at": "\t\r\n2026-01-15T12:00:00+00:00\x00",
                        "tract_modifications": {},
                    },
                    {
                        "name": "Only Control Chars",
                        "created_at": "\t\r\n\x00",
                        "tract_modifications": {},
                    },
                ],
            }
        )
        snapshots, imported, _ = import_scenarios_json(bundle, {})
        assert imported == ["Clean Timestamp", "Only Control Chars"]
        assert snapshots["Clean Timestamp"]["created_at"] == "2026-01-15T12:00:00+00:00"
        assert "T" in snapshots["Only Control Chars"]["created_at"]
        assert "\t" not in snapshots["Only Control Chars"]["created_at"]
        assert "\r" not in snapshots["Only Control Chars"]["created_at"]


class TestPortfolioOverridesAndSensitivity:
    def test_compute_scenario_portfolio_applies_tract_input_overrides(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010301": ["Medium / Regional-Scale Hospital / Medical Center"],
        }
        overrides = {
            "42003010301": {
                "capex": 42.0,
                "direct": 140,
                "local_capture": 0.55,
            }
        }
        portfolio = compute_scenario_portfolio(gdf, mods, tract_input_overrides=overrides)
        assert portfolio["capex_millions"] == pytest.approx(42.0)
        assert portfolio["direct_jobs"] == 140
        assert portfolio["overrides_applied"]["42003010301"]["capex"] == pytest.approx(42.0)
        assert portfolio["sensitivity_band"]["local_jobs_created"]["low"] == pytest.approx(
            round(portfolio["local_jobs_created"] * 0.8, 2)
        )
        assert portfolio["sensitivity_band"]["local_jobs_created"]["high"] == pytest.approx(
            round(portfolio["local_jobs_created"] * 1.2, 2)
        )
        breakdown = portfolio["tract_breakdowns"][0]
        assert breakdown["overrides_active"] is True
        assert breakdown["local_capture_share"] == pytest.approx(0.55)
        assert breakdown["halo_capture_share"] == pytest.approx(0.45)

    def test_snapshot_json_roundtrip_preserves_tract_input_overrides(self):
        gdf = _make_sample_gdf()
        snapshots = {}
        ok, _ = save_scenario_snapshot(
            snapshots,
            "Calibrated Hospital",
            {"42003010301": ["Medium / Regional-Scale Hospital / Medical Center"]},
            tract_input_overrides={
                "42003010301": {"capex": 42.0, "direct": 140, "local_capture": 0.55}
            },
        )
        assert ok is True

        exported = export_scenarios_json(gdf, snapshots)
        parsed = json.loads(exported)
        assert parsed["scenarios"][0]["portfolio_totals"]["capex_millions"] == pytest.approx(42.0)
        assert parsed["scenarios"][0]["tract_input_overrides"]["42003010301"]["direct"] == 140.0

        restored, imported_names, warnings = import_scenarios_json(exported, {})
        assert imported_names == ["Calibrated Hospital"]
        assert warnings == []
        assert restored["Calibrated Hospital"]["tract_input_overrides"]["42003010301"][
            "capex"
        ] == pytest.approx(42.0)


class TestScenarioImportBounds:
    def test_import_rejects_oversized_payload_before_json_loads(self):
        valid_anchor = next(iter(IO_MATRIX.keys()))
        payload_large = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {
                        "name": f"Scenario {i}",
                        "tract_modifications": {"42003010300": [valid_anchor] * 50},
                    }
                    for i in range(1500)
                ],
            }
        )
        assert len(payload_large.encode("utf-8")) > MAX_IMPORT_BYTES

        with patch("scenario_snapshots.json.loads") as mock_loads:
            with pytest.raises(ValueError, match="maximum allowed size"):
                import_scenarios_json(payload_large, {})
            mock_loads.assert_not_called()

    def test_import_measures_utf8_byte_length_not_char_length(self):
        # 4-byte UTF-8 character: char count < MAX_IMPORT_BYTES, byte count > MAX_IMPORT_BYTES.
        filler = "\U0001f680" * (MAX_IMPORT_BYTES // 4 + 10)
        assert len(filler) < MAX_IMPORT_BYTES
        assert len(filler.encode("utf-8")) > MAX_IMPORT_BYTES

        with patch("scenario_snapshots.json.loads") as mock_loads:
            with pytest.raises(ValueError, match="maximum allowed size"):
                import_scenarios_json(filler, {})
            mock_loads.assert_not_called()

    def test_import_rejects_bundle_with_too_many_scenarios(self):
        payload = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {"name": f"Scenario {i}", "tract_modifications": {}}
                    for i in range(MAX_SCENARIOS + 1)
                ],
            }
        )
        assert len(payload.encode("utf-8")) <= MAX_IMPORT_BYTES

        with pytest.raises(ValueError, match="exceeding the maximum allowed"):
            import_scenarios_json(payload, {})

    def test_import_enforces_combined_max_scenarios_across_repeated_uploads(self):
        existing = {}
        for i in range(MAX_SCENARIOS - 2):
            ok, _ = save_scenario_snapshot(existing, f"Existing {i}", {})
            assert ok is True

        bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {"name": f"Imported {i}", "tract_modifications": {}} for i in range(5)
                ],
            }
        )
        updated, imported_names, warnings = import_scenarios_json(bundle, existing)
        assert len(updated) == MAX_SCENARIOS
        assert imported_names == ["Imported 0", "Imported 1"]
        assert any("maximum" in w.lower() for w in warnings)

        # A subsequent upload when already at capacity imports nothing.
        updated2, imported2, warnings2 = import_scenarios_json(
            json.dumps(
                {
                    "schema_version": SCENARIO_SCHEMA_VERSION,
                    "scenarios": [{"name": "Overflow", "tract_modifications": {}}],
                }
            ),
            updated,
        )
        assert len(updated2) == MAX_SCENARIOS
        assert imported2 == []
        assert any("maximum" in w.lower() for w in warnings2)

    def test_save_scenario_snapshot_enforces_max_scenarios_and_name_length(self):
        snapshots = {}
        ok_long, msg_long = save_scenario_snapshot(snapshots, "A" * (MAX_SCENARIO_NAME_LEN + 1), {})
        assert ok_long is False
        assert str(MAX_SCENARIO_NAME_LEN) in msg_long
        assert snapshots == {}

        for i in range(MAX_SCENARIOS):
            ok, _ = save_scenario_snapshot(snapshots, f"Snap {i}", {})
            assert ok is True

        ok_extra, msg_extra = save_scenario_snapshot(snapshots, "One Too Many", {})
        assert ok_extra is False
        assert str(MAX_SCENARIOS) in msg_extra
        assert len(snapshots) == MAX_SCENARIOS

    def test_import_skips_overlong_scenario_name(self):
        bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {"name": "X" * (MAX_SCENARIO_NAME_LEN + 1), "tract_modifications": {}},
                    {"name": "Valid Name", "tract_modifications": {}},
                ],
            }
        )
        updated, imported_names, warnings = import_scenarios_json(bundle, {})
        assert imported_names == ["Valid Name"]
        assert len(updated) == 1
        assert any(str(MAX_SCENARIO_NAME_LEN) in w for w in warnings)

    def test_import_caps_tracts_per_scenario(self):
        valid_anchor = next(iter(IO_MATRIX.keys()))
        tract_mods = {
            f"4200301{i:04d}": [valid_anchor] for i in range(MAX_TRACTS_PER_SCENARIO + 25)
        }
        bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [{"name": "Many Tracts", "tract_modifications": tract_mods}],
            }
        )
        updated, imported_names, warnings = import_scenarios_json(bundle, {})
        assert imported_names == ["Many Tracts"]
        assert len(updated["Many Tracts"]["tract_modifications"]) == MAX_TRACTS_PER_SCENARIO
        assert any("modified tracts" in w.lower() for w in warnings)

    def test_import_deduplicates_and_caps_anchors_per_tract(self):
        all_anchors = list(IO_MATRIX.keys())
        assert len(all_anchors) > MAX_ANCHORS_PER_TRACT

        bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {
                        "name": "Duplicate Anchors",
                        "tract_modifications": {"42003010301": [all_anchors[0]] * 50},
                    },
                    {
                        "name": "Too Many Distinct Anchors",
                        "tract_modifications": {"42003010301": all_anchors},
                    },
                ],
            }
        )
        updated, imported_names, warnings = import_scenarios_json(bundle, {})
        assert imported_names == ["Duplicate Anchors", "Too Many Distinct Anchors"]
        assert updated["Duplicate Anchors"]["tract_modifications"]["42003010301"] == [
            all_anchors[0]
        ]
        assert (
            len(updated["Too Many Distinct Anchors"]["tract_modifications"]["42003010301"])
            == MAX_ANCHORS_PER_TRACT
        )
        assert any("duplicate anchor" in w.lower() for w in warnings)
        assert any(f"at {MAX_ANCHORS_PER_TRACT} anchors" in w.lower() for w in warnings)

    def test_streamlit_config_sets_max_upload_size(self):
        config_path = Path(__file__).resolve().parent.parent / ".streamlit" / "config.toml"
        with config_path.open("rb") as fh:
            config = tomllib.load(fh)
        assert config.get("server", {}).get("maxUploadSize") == 2


class TestPortfolioIndicatorsAndFourTierFiscal:
    def test_portfolio_and_comparison_include_indicators_and_4tier_taxes(self):
        gdf = _make_sample_gdf()
        snapshots: dict = {}
        save_scenario_snapshot(
            snapshots,
            "Community Retail",
            {"42003010301": ["Small / Community-Scale Grocery Store / Supermarket"]},
        )
        save_scenario_snapshot(
            snapshots,
            "Regional Tech & Transit",
            {
                "42003010301": [
                    "Medium / Regional-Scale Tech / R&D Campus",
                    "Medium / Regional Bus Rapid Transit (BRT) Corridor",
                ]
            },
        )

        comp = build_scenario_comparison(
            gdf,
            snapshots,
            baseline_name="Community Retail",
            comparison_names=["Regional Tech & Transit"],
        )
        base_port = comp["portfolios"]["Community Retail"]
        tech_port = comp["portfolios"]["Regional Tech & Transit"]

        for port in (base_port, tech_port):
            assert 0 < port["total_labor_income"] <= port["total_value_added"]
            assert port["total_value_added"] <= port["total_economic_output"]
            assert port["host_tax_municipal"] == port["host_tax_lift"]
            assert port["total_tax_municipal"] == pytest.approx(port["total_tax_lift"])
            assert port["total_multi_tier_tax_lift"] == pytest.approx(
                port["total_tax_federal"]
                + port["total_tax_state"]
                + port["total_tax_county"]
                + port["total_tax_municipal"]
            )
            for band_key in (
                "total_labor_income",
                "total_value_added",
                "total_economic_output",
                "total_multi_tier_tax_lift",
            ):
                assert band_key in port["sensitivity_band"]

        # Comparison records & CSV export include new deltas
        comp_rec = comp["comparison_records"][1]
        assert comp_rec["delta_total_labor_income"] > 0
        assert comp_rec["delta_total_value_added"] > 0
        assert comp_rec["delta_total_economic_output"] > 0
        assert comp_rec["delta_total_multi_tier_tax_lift"] > 0

        csv_text = export_comparison_csv(comp["comparison_records"])
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        assert "delta_total_labor_income" in rows[1]
        assert "delta_total_multi_tier_tax_lift" in rows[1]

        # JSON bundle preserves new portfolio totals
        json_bundle = json.loads(export_scenarios_json(gdf, snapshots))
        totals0 = json_bundle["scenarios"][0]["portfolio_totals"]
        assert totals0["total_labor_income"] == pytest.approx(base_port["total_labor_income"])
        assert totals0["total_multi_tier_tax_lift"] == pytest.approx(
            base_port["total_multi_tier_tax_lift"]
        )


class TestPortfolioIncentivePackageROI:
    def test_multi_tract_portfolio_aggregates_incentive_outlays_and_weighted_roi(self):
        gdf = _make_sample_gdf()
        mods = {
            "42003010301": ["Small / Community-Scale Hospital / Medical Center"],
            "42003010400": ["Small / Community-Scale Fulfillment / Logistics Hub"],
        }
        overrides = {
            "42003010301": {
                "abatement_pct": 50.0,
                "abatement_years": 5,
                "job_grant_total": 250_000.0,
                "infrastructure_outlay": 500_000.0,
            },
            "42003010400": {
                "abatement_pct": 25.0,
                "abatement_years": 4,
                "job_grant_total": 100_000.0,
                "infrastructure_outlay": 0.0,
            },
        }
        portfolio = compute_scenario_portfolio(gdf, mods, tract_input_overrides=overrides)

        # Tract 1: host municipal tax = $450,000 -> abated = 450,000 * 0.50 * 5 = $1,125,000
        # Tract 2: host municipal tax = $400,000 -> abated = 400,000 * 0.25 * 4 = $400,000
        expected_abated = 1_125_000.0 + 400_000.0
        expected_grants = 250_000.0 + 100_000.0
        expected_infra = 500_000.0
        expected_outlay = expected_abated + expected_grants + expected_infra
        expected_annual_muni = 450_000.0 + 400_000.0
        expected_gross_10yr = expected_annual_muni * 10.0
        expected_net_10yr = expected_gross_10yr - expected_outlay

        assert portfolio["abated_municipal_tax_total"] == pytest.approx(expected_abated)
        assert portfolio["job_grant_total"] == pytest.approx(expected_grants)
        assert portfolio["infrastructure_outlay"] == pytest.approx(expected_infra)
        assert portfolio["total_public_outlay"] == pytest.approx(expected_outlay)
        assert portfolio["gross_fiscal_impact_10yr"] == pytest.approx(expected_gross_10yr)
        assert portfolio["net_fiscal_impact_10yr"] == pytest.approx(expected_net_10yr)
        assert portfolio["benefit_cost_ratio"] == pytest.approx(
            round(expected_gross_10yr / expected_outlay, 2)
        )
        assert portfolio["public_roi_pct"] == pytest.approx(
            round((expected_net_10yr / expected_outlay) * 100.0, 2)
        )
        assert portfolio["simple_payback_years"] == pytest.approx(
            round(expected_outlay / expected_annual_muni, 2)
        )
        assert len(portfolio["tract_breakdowns"]) == 2
        assert portfolio["tract_breakdowns"][0]["total_public_outlay"] == pytest.approx(1_875_000.0)
        assert portfolio["tract_breakdowns"][1]["total_public_outlay"] == pytest.approx(500_000.0)

    def test_legacy_snapshot_without_incentive_keys_defaults_to_zero_outlay_and_none_ratios(self):
        gdf = _make_sample_gdf()
        legacy_bundle = json.dumps(
            {
                "schema_version": SCENARIO_SCHEMA_VERSION,
                "scenarios": [
                    {
                        "name": "Legacy Deal",
                        "tract_modifications": {
                            "42003010301": ["Small / Community-Scale Hospital / Medical Center"]
                        },
                        "tract_input_overrides": {"42003010301": {"capex": 20.0}},
                    }
                ],
            }
        )
        snapshots, imported_names, warnings = import_scenarios_json(legacy_bundle, {})
        assert imported_names == ["Legacy Deal"]
        assert warnings == []

        loaded_mods, loaded_overrides = load_scenario_snapshot(
            snapshots, "Legacy Deal", include_overrides=True
        )
        portfolio = compute_scenario_portfolio(
            gdf, loaded_mods, tract_input_overrides=loaded_overrides
        )
        assert portfolio["total_public_outlay"] == 0.0
        assert portfolio["abated_municipal_tax_total"] == 0.0
        assert portfolio["job_grant_total"] == 0.0
        assert portfolio["infrastructure_outlay"] == 0.0
        assert portfolio["gross_fiscal_impact_10yr"] == pytest.approx(4_500_000.0)
        assert portfolio["net_fiscal_impact_10yr"] == pytest.approx(4_500_000.0)
        assert portfolio["benefit_cost_ratio"] is None
        assert portfolio["public_roi_pct"] is None
        assert portfolio["simple_payback_years"] is None

    def test_save_export_and_reimport_preserves_incentive_overrides(self):
        gdf = _make_sample_gdf()
        snapshots: dict = {}
        overrides = {
            "42003010301": {
                "abatement_pct": 50.0,
                "abatement_years": 5,
                "job_grant_total": 250_000.0,
                "infrastructure_outlay": 500_000.0,
            }
        }
        save_scenario_snapshot(
            snapshots,
            "Incentivized Anchor",
            {"42003010301": ["Small / Community-Scale Hospital / Medical Center"]},
            tract_input_overrides=overrides,
        )
        exported_json = export_scenarios_json(gdf, snapshots)
        reimported, names, warnings = import_scenarios_json(exported_json, {})
        assert names == ["Incentivized Anchor"]
        assert warnings == []

        mods, loaded_ovr = load_scenario_snapshot(
            reimported, "Incentivized Anchor", include_overrides=True
        )
        assert loaded_ovr == overrides
        portfolio = compute_scenario_portfolio(gdf, mods, tract_input_overrides=loaded_ovr)
        assert portfolio["total_public_outlay"] == pytest.approx(1_875_000.0)
        assert portfolio["net_fiscal_impact_10yr"] == pytest.approx(2_625_000.0)
