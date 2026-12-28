"""Benchmark 5-scenario comparison and active-tract export reruns on the PA tract dataset.

Usage:
    python scripts/benchmark_scenarios.py --label post_fix --iterations 5
"""

from __future__ import annotations

import argparse
import inspect
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import geopandas as gpd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = REPO_ROOT / "data" / "pa_tracts_lodes8_acs_20261228T164951Z.parquet"


def _load_project_modules() -> Tuple[Any, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import scenario_snapshots
    import simulation_utils

    return scenario_snapshots, simulation_utils


def build_benchmark_fixtures(
    gdf: gpd.GeoDataFrame,
    scenario_snapshots: Any,
) -> Tuple[Dict[str, Dict[str, Any]], str, Dict[str, List[str]]]:
    """Construct 5 multi-tract scenarios and an active-tract fixture from PA tracts."""
    geoids = [str(g) for g in gdf["GEOID"].iloc[:15].tolist()]
    anchors_pool = [
        [
            "Medium / Regional-Scale Hospital / Medical Center",
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
        ],
        [
            "Large / Enterprise Mega-Scale Advanced Manufacturing",
            "Small / Community-Scale Grocery Store / Supermarket",
        ],
        [
            "Medium / Regional-Scale Tech / R&D Campus",
            "Small / Community-Scale Bank / Financial Institution",
        ],
        [
            "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub",
            "Small / Community-Scale Childcare Center",
        ],
        [
            "Large / Enterprise Mega-Scale Hospital / Medical Center",
            "Large / Enterprise High-Speed Rail / Major Transit Hub",
        ],
    ]

    snapshots: Dict[str, Dict[str, Any]] = {}
    for idx in range(5):
        mods = {
            geoids[idx * 3]: anchors_pool[idx],
            geoids[idx * 3 + 1]: anchors_pool[(idx + 1) % 5],
            geoids[idx * 3 + 2]: anchors_pool[(idx + 2) % 5],
        }
        scenario_snapshots.save_scenario_snapshot(
            snapshots,
            name=f"Scenario {idx + 1}",
            tract_modifications=mods,
            created_at=f"2026-01-15T12:0{idx}:00+00:00",
        )

    active_geoid = geoids[0]
    active_mods = {
        geoids[0]: anchors_pool[0],
        geoids[1]: anchors_pool[1],
        geoids[2]: anchors_pool[2],
    }
    return snapshots, active_geoid, active_mods


def run_benchmark(label: str, iterations: int = 5) -> Dict[str, Any]:
    """Run wall-clock benchmarks for 5-scenario comparison and active-tract export reruns."""
    scenario_snapshots, simulation_utils = _load_project_modules()
    gdf = gpd.read_parquet(DATA_PATH)
    if "baseline_home_value" not in gdf.columns and "median_home_value" in gdf.columns:
        gdf["baseline_home_value"] = gdf["median_home_value"].fillna(225000.0)

    snapshots, active_geoid, active_mods = build_benchmark_fixtures(gdf, scenario_snapshots)
    all_names = list(snapshots.keys())
    baseline_name = all_names[0]
    comparison_names = all_names[1:]

    export_sig = inspect.signature(scenario_snapshots.export_scenarios_json)
    supports_portfolios = "portfolios" in export_sig.parameters

    records_sig = inspect.signature(simulation_utils.build_scenario_export_records)
    supports_precomputed = "precomputed_projections" in records_sig.parameters
    supports_memo = hasattr(simulation_utils, "get_memoized_scenario_exports")

    comp_times: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        comparison = scenario_snapshots.build_scenario_comparison(
            gdf_mapped=gdf,
            snapshots=snapshots,
            baseline_name=baseline_name,
            comparison_names=comparison_names,
        )
        scenario_snapshots.export_comparison_csv(comparison["comparison_records"])
        if supports_portfolios:
            scenario_snapshots.export_scenarios_json(
                gdf_mapped=gdf,
                snapshots=snapshots,
                selected_names=comparison["scenario_names"],
                portfolios=comparison["portfolios"],
            )
        else:
            scenario_snapshots.export_scenarios_json(
                gdf_mapped=gdf,
                snapshots=snapshots,
                selected_names=comparison["scenario_names"],
            )
        comp_times.append(time.perf_counter() - t0)

    row_data = gdf[gdf["GEOID"].astype(str) == active_geoid].iloc[0]
    active_halo = simulation_utils.compute_spillover_halo(
        gdf, active_geoid, active_mods[active_geoid]
    )
    projection = simulation_utils.compute_tract_io_projection(
        active_geoid, row_data, active_mods[active_geoid], active_halo
    )

    export_times_uncached: List[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        if supports_precomputed:
            records = simulation_utils.build_scenario_export_records(
                gdf_mapped=gdf,
                tract_modifications=active_mods,
                selected_geoid=active_geoid,
                selected_region="Pittsburgh",
                scope="active",
                precomputed_halos={active_geoid: active_halo},
                precomputed_projections={active_geoid: projection},
            )
        else:
            records = simulation_utils.build_scenario_export_records(
                gdf_mapped=gdf,
                tract_modifications=active_mods,
                selected_geoid=active_geoid,
                selected_region="Pittsburgh",
                scope="active",
            )
        simulation_utils.export_scenario_csv(records)
        simulation_utils.export_scenario_json(records, selected_region="Pittsburgh", scope="active")
        export_times_uncached.append(time.perf_counter() - t0)

    export_times_memoized: List[float] = []
    if supports_memo:
        session_state: Dict[str, Any] = {}
        simulation_utils.get_memoized_scenario_exports(
            session_state=session_state,
            gdf_mapped=gdf,
            tract_modifications=active_mods,
            selected_geoid=active_geoid,
            selected_region="Pittsburgh",
            scope="active",
            precomputed_halos={active_geoid: active_halo},
            precomputed_projections={active_geoid: projection},
        )
        for _ in range(iterations):
            t0 = time.perf_counter()
            simulation_utils.get_memoized_scenario_exports(
                session_state=session_state,
                gdf_mapped=gdf,
                tract_modifications=active_mods,
                selected_geoid=active_geoid,
                selected_region="Pittsburgh",
                scope="active",
                precomputed_halos={active_geoid: active_halo},
                precomputed_projections={active_geoid: projection},
            )
            export_times_memoized.append(time.perf_counter() - t0)

    return {
        "label": label,
        "tract_count": len(gdf),
        "iterations": iterations,
        "comparison_5_scenarios_ms": {
            "median": round(statistics.median(comp_times) * 1000, 3),
            "mean": round(statistics.mean(comp_times) * 1000, 3),
            "runs_ms": [round(t * 1000, 3) for t in comp_times],
        },
        "active_tract_export_ms": {
            "median": round(statistics.median(export_times_uncached) * 1000, 3),
            "mean": round(statistics.mean(export_times_uncached) * 1000, 3),
            "runs_ms": [round(t * 1000, 3) for t in export_times_uncached],
        },
        "active_tract_export_memoized_ms": {
            "median": round(statistics.median(export_times_memoized) * 1000, 4)
            if export_times_memoized
            else None,
            "mean": round(statistics.mean(export_times_memoized) * 1000, 4)
            if export_times_memoized
            else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark scenario comparison and active-tract export reruns."
    )
    parser.add_argument("--label", default="post_fix", help="Label for this benchmark run.")
    parser.add_argument("--iterations", type=int, default=5, help="Number of timed iterations.")
    parser.add_argument("--out", default="", help="Optional JSON output file path.")
    args = parser.parse_args()

    result = run_benchmark(args.label, iterations=args.iterations)
    rendered = json.dumps(result, indent=2)
    if args.out:
        Path(args.out).write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
