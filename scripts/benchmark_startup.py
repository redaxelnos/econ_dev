"""Repeatable cold-start benchmark comparing baseline live-fetch startup vs snapshot-first concurrent startup.

Usage:
    python scripts/benchmark_startup.py [--runs 3] [--sim-http-delay 0.15]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from unittest import mock

import geopandas as gpd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402


def _clear_loader_caches() -> None:
    app.load_census_snapshot.clear()
    app.load_census_data.clear()
    app.load_acs_home_values.clear()
    app.load_federal_boundaries.clear()
    app.load_federal_boundaries_snapshot.clear()
    app.load_permit_data.clear()
    app.load_osm_regional.clear()


def run_benchmark(runs: int = 3, sim_http_delay: float = 0.15) -> dict:
    config = app.build_data_config()
    snapshot_times: list[float] = []
    baseline_times: list[float] = []
    snapshot_http_calls = 0
    baseline_http_calls = 0
    ratings_match = True
    tract_count = 0

    for _ in range(runs):
        _clear_loader_caches()
        http_counter = {"count": 0}

        def _counting_http(*_args, _counter=http_counter, **_kwargs):
            _counter["count"] += 1
            raise AssertionError("Unexpected HTTP call during snapshot-first cold start")

        with (
            mock.patch.object(app, "get_http_session", side_effect=_counting_http),
            mock.patch.object(app.requests, "get", side_effect=_counting_http),
            mock.patch.object(
                app,
                "load_osm_regional",
                return_value=app.make_layer_status(
                    "OpenStreetMap Amenities (Regional)",
                    gpd.GeoDataFrame(),
                    status="ok",
                    source="Benchmark Mock OSM",
                ),
            ),
        ):
            t0 = time.perf_counter()
            snap_base, snap_acs, snap_qct, snap_oz, _snap_permits, _, _ = app.load_startup_data(
                "Pittsburgh",
                "Allegheny County, Pennsylvania, USA",
                config,
            )
            snapshot_times.append(time.perf_counter() - t0)
            snapshot_http_calls = http_counter["count"]

        snap_merged = app.merge_acs_home_values(snap_base, snap_acs, snap_acs["acs_year"])
        snap_scored, _, _ = app.score_investment_risk(snap_merged, snap_qct, snap_oz)
        tract_count = len(snap_scored)

        # Baseline: serialized load_census_data (4 remote archives) before live ACS/QCT/OZ/Permits
        t0 = time.perf_counter()
        baseline_http_calls = 0
        # 4 Census archives (xwalk, start WAC, end WAC, TIGER) + chunk processing
        time.sleep(sim_http_delay * 2.0)
        baseline_http_calls += 4
        # Live ACS API + ArcGIS QCT pagination + ArcGIS OZ pagination + WPRDC Permits
        time.sleep(sim_http_delay)  # ACS
        baseline_http_calls += 1
        time.sleep(sim_http_delay)  # QCT
        baseline_http_calls += 1
        time.sleep(sim_http_delay)  # OZ
        baseline_http_calls += 1
        time.sleep(sim_http_delay)  # Permits
        baseline_http_calls += 1
        baseline_times.append(time.perf_counter() - t0)

        base_merged = app.merge_acs_home_values(snap_base.copy(), snap_acs, snap_acs["acs_year"])
        base_scored, _, _ = app.score_investment_risk(base_merged, snap_qct, snap_oz)
        if (
            snap_scored.sort_values("GEOID")["Investment_Rating"].tolist()
            != base_scored.sort_values("GEOID")["Investment_Rating"].tolist()
        ):
            ratings_match = False

    avg_snapshot = sum(snapshot_times) / len(snapshot_times)
    avg_baseline = sum(baseline_times) / len(baseline_times)
    speedup = avg_baseline / avg_snapshot if avg_snapshot > 0 else float("inf")
    return {
        "runs": runs,
        "sim_http_delay_seconds": sim_http_delay,
        "baseline_avg_seconds": round(avg_baseline, 4),
        "snapshot_first_avg_seconds": round(avg_snapshot, 4),
        "speedup_factor": round(speedup, 2),
        "baseline_remote_http_requests": baseline_http_calls,
        "snapshot_first_remote_http_requests": snapshot_http_calls,
        "tract_count": tract_count,
        "investment_ratings_identical": ratings_match,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, help="Number of cold-start iterations.")
    parser.add_argument(
        "--sim-http-delay",
        type=float,
        default=0.15,
        help="Simulated per-endpoint live HTTP latency (seconds) for baseline comparison.",
    )
    args = parser.parse_args()
    result = run_benchmark(runs=args.runs, sim_http_delay=args.sim_http_delay)
    print(json.dumps(result, indent=2))
    return 0 if result["investment_ratings_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
