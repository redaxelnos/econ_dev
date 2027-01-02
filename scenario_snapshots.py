"""In-session scenario snapshot management, multi-tract portfolio aggregation,
side-by-side comparison deltas, and CSV/JSON serialization for PA Economic Gap Analysis.
"""

from __future__ import annotations

import copy
import hashlib
import html
import itertools
import json
import re
from collections.abc import Iterable, MutableMapping
from datetime import UTC, datetime
from typing import Any

import geopandas as gpd
import pandas as pd

from simulation_utils import (
    DEFAULT_HALO_CAPTURE,
    DEFAULT_HALO_TAX_RATIO,
    DEFAULT_LOCAL_CAPTURE,
    DEFAULT_MULTIPLIER_SCALE,
    FISCAL_ROI_HORIZON_YEARS,
    IO_MATRIX,
    SENSITIVITY_BASE_FACTOR,
    SENSITIVITY_HIGH_FACTOR,
    SENSITIVITY_LOW_FACTOR,
    build_spillover_spatial_lookup,
    compute_tract_io_projection,
    sanitize_dataframe_for_csv,
    sanitize_tract_overrides,
    summarize_incentive_fiscal_roi,
)

SCENARIO_SCHEMA_VERSION = "1.0"
MAX_IMPORT_BYTES = 1_048_576
MAX_SCENARIOS = 25
MAX_TRACTS_PER_SCENARIO = 100
MAX_ANCHORS_PER_TRACT = 20
MAX_SCENARIO_NAME_LEN = 120
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")

# Ordered core I-O metrics for side-by-side comparison and delta computation.
COMPARISON_METRIC_SPECS: list[tuple[str, str]] = [
    ("capex_millions", "CapEx ($M)"),
    ("construction_jobs", "Construction Jobs"),
    ("direct_jobs", "Direct Jobs"),
    ("indirect_jobs", "Indirect Jobs"),
    ("induced_jobs", "Induced Jobs"),
    ("retail_jobs", "Retail Jobs"),
    ("local_jobs_created", "Local Jobs Created"),
    ("halo_jobs", "Halo Jobs"),
    ("total_stabilized_jobs", "Total Stabilized Jobs"),
    ("host_tax_lift", "Host Municipal Tax Lift ($)"),
    ("halo_tax_lift", "Halo Municipal Tax Lift ($)"),
    ("total_tax_lift", "Total Municipal Tax Lift ($)"),
    ("total_labor_income", "Total Labor Income ($)"),
    ("total_value_added", "Total Value Added / GDP ($)"),
    ("total_economic_output", "Total Economic Output ($)"),
    ("total_tax_federal", "Federal Tax Lift ($)"),
    ("total_tax_state", "State Tax Lift ($)"),
    ("total_tax_county", "County Tax Lift ($)"),
    ("total_multi_tier_tax_lift", "Total Multi-Tier Tax Lift ($)"),
    ("housing_lift_pct", "Avg Host Housing Lift (%)"),
    ("max_build_years", "Max Build Duration (Yrs)"),
]


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def normalize_tract_modifications(
    tract_modifications: dict[str, Iterable[str]] | None,
) -> dict[str, list[str]]:
    """Return a deep-copied dict of {geoid_str: [anchor, ...]} containing only IO_MATRIX anchors."""
    if not isinstance(tract_modifications, dict):
        return {}
    normalized: dict[str, list[str]] = {}
    for geoid, anchors in tract_modifications.items():
        if not anchors:
            continue
        cleaned = [
            anchor_str
            for a in anchors
            if (anchor_str := str(a)) and anchor_str.strip() and anchor_str in IO_MATRIX
        ]
        if cleaned:
            normalized[str(geoid)] = list(cleaned)
    return normalized


def build_intervention_marker_labels(
    tract_label: str,
    mods: Iterable[str],
) -> tuple[str, str, str]:
    """Return ``(popup_html, tooltip_html, alt_text)`` for a Folium intervention marker.

    ``popup_html`` and ``tooltip_html`` escape ``tract_label`` and every anchor name
    with ``html.escape(..., quote=True)`` so Folium never renders untrusted HTML.
    ``alt_text`` remains plain text for Leaflet's JSON-encoded ``alt`` option.
    """
    raw_label = str(tract_label)
    raw_mods = [str(mod) for mod in mods]
    safe_label = html.escape(raw_label, quote=True)
    safe_mods = ", ".join(html.escape(mod, quote=True) for mod in raw_mods)
    popup_html = f"{safe_label}: {safe_mods}"
    tooltip_html = f"Simulated intervention marker for {safe_label}: {safe_mods}"
    alt_text = f"Simulated intervention marker for {raw_label}: {', '.join(raw_mods)}"
    return popup_html, tooltip_html, alt_text


def normalize_tract_input_overrides(
    tract_input_overrides: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, float]]:
    """Return a deep-copied dict of {geoid_str: sanitized_overrides} with non-empty entries."""
    if not isinstance(tract_input_overrides, dict):
        return {}
    normalized: dict[str, dict[str, float]] = {}
    for geoid, raw_override in tract_input_overrides.items():
        cleaned = sanitize_tract_overrides(raw_override)
        if cleaned:
            normalized[str(geoid)] = cleaned
    return copy.deepcopy(normalized)


def save_scenario_snapshot(
    snapshots: dict[str, dict[str, Any]],
    name: str,
    tract_modifications: dict[str, Iterable[str]] | None,
    created_at: str | None = None,
    tract_input_overrides: dict[str, dict[str, Any]] | None = None,
    *,
    existing_lower: dict[str, str] | None = None,
) -> tuple[bool, str]:
    """Save a deep-copied named scenario snapshot into ``snapshots`` without overwriting.

    Returns ``(ok, message)``. Rejects empty/whitespace-only, overly long, or duplicate names
    (case-insensitive after trimming), and enforces ``MAX_SCENARIOS``.
    """
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        return False, "Please enter a non-empty scenario name before saving."
    if len(cleaned_name) > MAX_SCENARIO_NAME_LEN:
        return (
            False,
            f"Scenario name must be at most {MAX_SCENARIO_NAME_LEN} characters.",
        )
    if len(snapshots) >= MAX_SCENARIOS:
        return (
            False,
            f"Maximum of {MAX_SCENARIOS} saved scenarios reached. Delete an existing snapshot before saving another.",
        )

    lower_lookup = (
        existing_lower if existing_lower is not None else {k.strip().lower(): k for k in snapshots}
    )
    cleaned_lower = cleaned_name.lower()
    if cleaned_lower in lower_lookup:
        existing_name = lower_lookup[cleaned_lower]
        return (
            False,
            f"A scenario named '{existing_name}' already exists. Choose a unique name or delete the existing snapshot first.",
        )

    snapshot_entry: dict[str, Any] = {
        "name": cleaned_name,
        "created_at": created_at or _utc_now_iso(),
        "tract_modifications": normalize_tract_modifications(tract_modifications),
    }
    normalized_overrides = normalize_tract_input_overrides(tract_input_overrides)
    if normalized_overrides:
        snapshot_entry["tract_input_overrides"] = normalized_overrides

    snapshots[cleaned_name] = snapshot_entry
    if existing_lower is not None:
        existing_lower[cleaned_lower] = cleaned_name
    return True, f"Saved scenario snapshot '{cleaned_name}'."


def load_scenario_snapshot(
    snapshots: dict[str, dict[str, Any]],
    name: str,
    *,
    include_overrides: bool = False,
) -> dict[str, list[str]] | tuple[dict[str, list[str]], dict[str, dict[str, float]]] | None:
    """Return a deep copy of a saved scenario's ``tract_modifications``, or None if missing.

    When ``include_overrides=True``, returns ``(tract_modifications, tract_input_overrides)``
    with both dicts normalized and deep-copied (or ``None`` if the snapshot is missing).
    Legacy snapshots without ``tract_input_overrides`` return an empty overrides dict.
    """
    snapshot = snapshots.get(name)
    if not snapshot:
        return None
    mods = normalize_tract_modifications(snapshot.get("tract_modifications", {}))
    if include_overrides:
        overrides = normalize_tract_input_overrides(snapshot.get("tract_input_overrides"))
        return mods, overrides
    return mods


def delete_scenario_snapshot(
    snapshots: dict[str, dict[str, Any]],
    name: str,
) -> tuple[bool, str]:
    """Delete a saved scenario snapshot by exact name."""
    if name not in snapshots:
        return False, f"Scenario '{name}' was not found."
    del snapshots[name]
    return True, f"Deleted scenario snapshot '{name}'."


def _format_anchors_summary(tract_modifications: dict[str, list[str]]) -> str:
    """Format tract anchor assignments into a concise readable string for tables/CSV."""
    if not tract_modifications:
        return "None (No Anchors)"
    parts = []
    for geoid in sorted(tract_modifications.keys()):
        anchors = tract_modifications[geoid]
        if anchors:
            parts.append(f"{geoid}: {', '.join(anchors)}")
    return " | ".join(parts) if parts else "None (No Anchors)"


def compute_scenario_portfolio(
    gdf_mapped: gpd.GeoDataFrame,
    tract_modifications: dict[str, Iterable[str]] | None,
    tract_input_overrides: dict[str, dict[str, Any]] | None = None,
    geoid_to_pos: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Aggregate tract-level and multi-tract portfolio I-O totals for a scenario.

    Uses ``compute_tract_io_projection`` for every modified tract so formulas
    match single-tract simulation exactly without running unused spatial halo scans.
    """
    mods = normalize_tract_modifications(tract_modifications)
    normalized_overrides = normalize_tract_input_overrides(tract_input_overrides)

    totals: dict[str, Any] = {
        "modified_tract_count": 0,
        "anchor_count": 0,
        "anchors_summary": _format_anchors_summary(mods),
        "capex_millions": 0.0,
        "construction_jobs": 0,
        "direct_jobs": 0,
        "indirect_jobs": 0,
        "induced_jobs": 0,
        "retail_jobs": 0,
        "local_jobs_created": 0.0,
        "halo_jobs": 0.0,
        "total_stabilized_jobs": 0.0,
        "host_tax_lift": 0,
        "halo_tax_lift": 0.0,
        "total_tax_lift": 0.0,
        "direct_labor_income": 0.0,
        "indirect_labor_income": 0.0,
        "induced_labor_income": 0.0,
        "total_labor_income": 0.0,
        "direct_value_added": 0.0,
        "indirect_value_added": 0.0,
        "induced_value_added": 0.0,
        "total_value_added": 0.0,
        "direct_economic_output": 0.0,
        "indirect_economic_output": 0.0,
        "induced_economic_output": 0.0,
        "total_economic_output": 0.0,
        "host_tax_federal": 0,
        "host_tax_state": 0,
        "host_tax_county": 0,
        "host_tax_municipal": 0,
        "halo_tax_federal": 0.0,
        "halo_tax_state": 0.0,
        "halo_tax_county": 0.0,
        "halo_tax_municipal": 0.0,
        "total_tax_federal": 0.0,
        "total_tax_state": 0.0,
        "total_tax_county": 0.0,
        "total_tax_municipal": 0.0,
        "total_multi_tier_tax_lift": 0.0,
        "abated_municipal_tax_total": 0.0,
        "job_grant_total": 0.0,
        "infrastructure_outlay": 0.0,
        "total_public_outlay": 0.0,
        "gross_fiscal_impact_10yr": 0.0,
        "net_fiscal_impact_10yr": 0.0,
        "benefit_cost_ratio": None,
        "public_roi_pct": None,
        "simple_payback_years": None,
        "housing_lift_pct": 0.0,
        "max_build_years": 0,
        "overrides_applied": {},
        "sensitivity_band": {
            "local_jobs_created": {"low": 0.0, "base": 0.0, "high": 0.0},
            "halo_jobs": {"low": 0.0, "base": 0.0, "high": 0.0},
            "total_annual_tax_lift": {"low": 0.0, "base": 0.0, "high": 0.0},
            "total_labor_income": {"low": 0.0, "base": 0.0, "high": 0.0},
            "total_value_added": {"low": 0.0, "base": 0.0, "high": 0.0},
            "total_economic_output": {"low": 0.0, "base": 0.0, "high": 0.0},
            "total_multi_tier_tax_lift": {"low": 0.0, "base": 0.0, "high": 0.0},
        },
        "missing_geoids": [],
        "tract_breakdowns": [],
    }

    if not mods or gdf_mapped is None or gdf_mapped.empty:
        totals["missing_geoids"] = sorted(mods.keys()) if mods else []
        return totals

    if geoid_to_pos is None:
        spatial_lookup = build_spillover_spatial_lookup(gdf_mapped)
        geoid_to_pos = spatial_lookup["geoid_to_pos"]
    housing_pcts: list[float] = []

    for geoid in sorted(mods.keys()):
        anchors = mods[geoid]
        row_pos = geoid_to_pos.get(geoid)
        if row_pos is None:
            totals["missing_geoids"].append(geoid)
            continue

        row_data = gdf_mapped.iloc[row_pos]
        geoid_overrides = normalized_overrides.get(geoid)
        proj = compute_tract_io_projection(
            geoid,
            row_data,
            anchors,
            overrides=geoid_overrides,
        )

        tract_total_stabilized = round(
            float(proj["primary_jobs_created"]) + float(proj["halo_total_jobs"]), 2
        )
        tract_total_tax = round(float(proj["tot_tax"]) + float(proj["halo_tax"]), 2)
        tract_housing_pct = round(float(proj["tot_housing_pct"]) * 100.0, 2)
        applied = proj.get("overrides_applied") or {}
        if applied:
            totals["overrides_applied"][geoid] = dict(applied)

        totals["modified_tract_count"] += 1
        totals["anchor_count"] += len(anchors)
        totals["capex_millions"] += float(proj["tot_capex"])
        totals["construction_jobs"] += int(proj["tot_const"])
        totals["direct_jobs"] += int(proj["tot_direct"])
        totals["indirect_jobs"] += int(proj["tot_indirect"])
        totals["induced_jobs"] += int(proj["tot_induced"])
        totals["retail_jobs"] += int(proj["tot_retail"])
        totals["local_jobs_created"] += float(proj["primary_jobs_created"])
        totals["halo_jobs"] += float(proj["halo_total_jobs"])
        totals["total_stabilized_jobs"] += float(proj["primary_jobs_created"]) + float(
            proj["halo_total_jobs"]
        )
        totals["host_tax_lift"] += int(proj["tot_tax"])
        totals["halo_tax_lift"] += float(proj["halo_tax"])
        totals["total_tax_lift"] += float(proj["tot_tax"]) + float(proj["halo_tax"])
        totals["direct_labor_income"] += float(proj.get("direct_labor_income", 0.0))
        totals["indirect_labor_income"] += float(proj.get("indirect_labor_income", 0.0))
        totals["induced_labor_income"] += float(proj.get("induced_labor_income", 0.0))
        totals["total_labor_income"] += float(proj.get("total_labor_income", 0.0))
        totals["direct_value_added"] += float(proj.get("direct_value_added", 0.0))
        totals["indirect_value_added"] += float(proj.get("indirect_value_added", 0.0))
        totals["induced_value_added"] += float(proj.get("induced_value_added", 0.0))
        totals["total_value_added"] += float(proj.get("total_value_added", 0.0))
        totals["direct_economic_output"] += float(proj.get("direct_economic_output", 0.0))
        totals["indirect_economic_output"] += float(proj.get("indirect_economic_output", 0.0))
        totals["induced_economic_output"] += float(proj.get("induced_economic_output", 0.0))
        totals["total_economic_output"] += float(proj.get("total_economic_output", 0.0))
        totals["host_tax_federal"] += int(proj.get("host_tax_federal", 0))
        totals["host_tax_state"] += int(proj.get("host_tax_state", 0))
        totals["host_tax_county"] += int(proj.get("host_tax_county", 0))
        totals["host_tax_municipal"] += int(proj.get("host_tax_municipal", proj["tot_tax"]))
        totals["halo_tax_federal"] += float(proj.get("halo_tax_federal", 0.0))
        totals["halo_tax_state"] += float(proj.get("halo_tax_state", 0.0))
        totals["halo_tax_county"] += float(proj.get("halo_tax_county", 0.0))
        totals["halo_tax_municipal"] += float(proj.get("halo_tax_municipal", proj["halo_tax"]))
        totals["total_tax_federal"] += float(proj.get("total_tax_federal", 0.0))
        totals["total_tax_state"] += float(proj.get("total_tax_state", 0.0))
        totals["total_tax_county"] += float(proj.get("total_tax_county", 0.0))
        totals["total_tax_municipal"] += float(
            proj.get("total_tax_municipal", float(proj["tot_tax"]) + float(proj["halo_tax"]))
        )
        totals["total_multi_tier_tax_lift"] += float(
            proj.get("total_multi_tier_tax", float(proj["tot_tax"]) + float(proj["halo_tax"]))
        )
        totals["abated_municipal_tax_total"] += float(proj.get("abated_municipal_tax_total", 0.0))
        totals["job_grant_total"] += float(proj.get("job_grant_total", 0.0))
        totals["infrastructure_outlay"] += float(proj.get("infrastructure_outlay", 0.0))
        totals["total_public_outlay"] += float(proj.get("total_public_outlay", 0.0))
        totals["gross_fiscal_impact_10yr"] += float(
            proj.get(
                "gross_fiscal_impact_10yr",
                float(proj.get("host_tax_municipal", proj["tot_tax"])) * FISCAL_ROI_HORIZON_YEARS,
            )
        )
        totals["max_build_years"] = max(totals["max_build_years"], int(proj["max_build_years"]))
        housing_pcts.append(tract_housing_pct)

        totals["tract_breakdowns"].append(
            {
                "geoid": geoid,
                "anchors": "; ".join(anchors),
                "anchor_count": len(anchors),
                "tod_synergy_active": bool(proj["synergy_active"]),
                "overrides_active": bool(applied),
                "overrides_applied": dict(applied),
                "multiplier_scale": proj.get("multiplier_scale", DEFAULT_MULTIPLIER_SCALE),
                "local_capture_share": proj.get("local_capture", DEFAULT_LOCAL_CAPTURE),
                "halo_capture_share": proj.get("halo_capture", DEFAULT_HALO_CAPTURE),
                "halo_tax_ratio": proj.get("halo_tax_ratio", DEFAULT_HALO_TAX_RATIO),
                "capex_millions": round(float(proj["tot_capex"]), 2),
                "construction_jobs": int(proj["tot_const"]),
                "direct_jobs": int(proj["tot_direct"]),
                "indirect_jobs": int(proj["tot_indirect"]),
                "induced_jobs": int(proj["tot_induced"]),
                "retail_jobs": int(proj["tot_retail"]),
                "local_jobs_created": round(float(proj["primary_jobs_created"]), 2),
                "halo_jobs": round(float(proj["halo_total_jobs"]), 2),
                "total_stabilized_jobs": tract_total_stabilized,
                "host_tax_lift": int(proj["tot_tax"]),
                "halo_tax_lift": round(float(proj["halo_tax"]), 2),
                "total_tax_lift": tract_total_tax,
                "total_labor_income": round(float(proj.get("total_labor_income", 0.0)), 2),
                "total_value_added": round(float(proj.get("total_value_added", 0.0)), 2),
                "total_economic_output": round(float(proj.get("total_economic_output", 0.0)), 2),
                "total_tax_federal": round(float(proj.get("total_tax_federal", 0.0)), 2),
                "total_tax_state": round(float(proj.get("total_tax_state", 0.0)), 2),
                "total_tax_county": round(float(proj.get("total_tax_county", 0.0)), 2),
                "total_tax_municipal": round(
                    float(proj.get("total_tax_municipal", tract_total_tax)), 2
                ),
                "total_multi_tier_tax_lift": round(
                    float(proj.get("total_multi_tier_tax", tract_total_tax)), 2
                ),
                "abatement_pct": round(float(proj.get("abatement_pct", 0.0)), 2),
                "abatement_years": int(proj.get("abatement_years", 0)),
                "job_grant_total": round(float(proj.get("job_grant_total", 0.0)), 2),
                "infrastructure_outlay": round(float(proj.get("infrastructure_outlay", 0.0)), 2),
                "abated_municipal_tax_total": round(
                    float(proj.get("abated_municipal_tax_total", 0.0)), 2
                ),
                "total_public_outlay": round(float(proj.get("total_public_outlay", 0.0)), 2),
                "gross_fiscal_impact_10yr": round(
                    float(
                        proj.get(
                            "gross_fiscal_impact_10yr",
                            float(proj.get("host_tax_municipal", proj["tot_tax"]))
                            * FISCAL_ROI_HORIZON_YEARS,
                        )
                    ),
                    2,
                ),
                "net_fiscal_impact_10yr": round(
                    float(
                        proj.get(
                            "net_fiscal_impact_10yr",
                            float(proj.get("host_tax_municipal", proj["tot_tax"]))
                            * FISCAL_ROI_HORIZON_YEARS,
                        )
                    ),
                    2,
                ),
                "benefit_cost_ratio": proj.get("benefit_cost_ratio"),
                "public_roi_pct": proj.get("public_roi_pct"),
                "simple_payback_years": proj.get("simple_payback_years"),
                "housing_lift_pct": tract_housing_pct,
                "sensitivity_band": proj.get("sensitivity_band", {}),
                "max_build_years": int(proj["max_build_years"]),
            }
        )

    totals["capex_millions"] = round(totals["capex_millions"], 2)
    totals["local_jobs_created"] = round(totals["local_jobs_created"], 2)
    totals["halo_jobs"] = round(totals["halo_jobs"], 2)
    totals["total_stabilized_jobs"] = round(totals["total_stabilized_jobs"], 2)
    totals["halo_tax_lift"] = round(totals["halo_tax_lift"], 2)
    totals["total_tax_lift"] = round(totals["total_tax_lift"], 2)
    totals["direct_labor_income"] = round(totals["direct_labor_income"], 2)
    totals["indirect_labor_income"] = round(totals["indirect_labor_income"], 2)
    totals["induced_labor_income"] = round(totals["induced_labor_income"], 2)
    totals["total_labor_income"] = round(totals["total_labor_income"], 2)
    totals["direct_value_added"] = round(totals["direct_value_added"], 2)
    totals["indirect_value_added"] = round(totals["indirect_value_added"], 2)
    totals["induced_value_added"] = round(totals["induced_value_added"], 2)
    totals["total_value_added"] = round(totals["total_value_added"], 2)
    totals["direct_economic_output"] = round(totals["direct_economic_output"], 2)
    totals["indirect_economic_output"] = round(totals["indirect_economic_output"], 2)
    totals["induced_economic_output"] = round(totals["induced_economic_output"], 2)
    totals["total_economic_output"] = round(totals["total_economic_output"], 2)
    totals["halo_tax_federal"] = round(totals["halo_tax_federal"], 2)
    totals["halo_tax_state"] = round(totals["halo_tax_state"], 2)
    totals["halo_tax_county"] = round(totals["halo_tax_county"], 2)
    totals["halo_tax_municipal"] = round(totals["halo_tax_municipal"], 2)
    totals["total_tax_federal"] = round(totals["total_tax_federal"], 2)
    totals["total_tax_state"] = round(totals["total_tax_state"], 2)
    totals["total_tax_county"] = round(totals["total_tax_county"], 2)
    totals["total_tax_municipal"] = round(totals["total_tax_municipal"], 2)
    totals["total_multi_tier_tax_lift"] = round(totals["total_multi_tier_tax_lift"], 2)
    totals["abated_municipal_tax_total"] = round(totals["abated_municipal_tax_total"], 2)
    totals["job_grant_total"] = round(totals["job_grant_total"], 2)
    totals["infrastructure_outlay"] = round(totals["infrastructure_outlay"], 2)
    totals["total_public_outlay"] = round(totals["total_public_outlay"], 2)
    portfolio_incentive_roi = summarize_incentive_fiscal_roi(
        annual_municipal_tax=float(totals["host_tax_municipal"]),
        total_public_outlay=totals["total_public_outlay"],
    )
    totals["gross_fiscal_impact_10yr"] = portfolio_incentive_roi["gross_fiscal_impact_10yr"]
    totals["net_fiscal_impact_10yr"] = portfolio_incentive_roi["net_fiscal_impact_10yr"]
    totals["benefit_cost_ratio"] = portfolio_incentive_roi["benefit_cost_ratio"]
    totals["public_roi_pct"] = portfolio_incentive_roi["public_roi_pct"]
    totals["simple_payback_years"] = portfolio_incentive_roi["simple_payback_years"]
    totals["housing_lift_pct"] = (
        round(sum(housing_pcts) / len(housing_pcts), 2) if housing_pcts else 0.0
    )
    totals["sensitivity_band"] = {
        "local_jobs_created": {
            "low": round(totals["local_jobs_created"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["local_jobs_created"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["local_jobs_created"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
        "halo_jobs": {
            "low": round(totals["halo_jobs"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["halo_jobs"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["halo_jobs"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
        "total_annual_tax_lift": {
            "low": round(totals["total_tax_lift"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["total_tax_lift"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["total_tax_lift"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
        "total_labor_income": {
            "low": round(totals["total_labor_income"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["total_labor_income"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["total_labor_income"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
        "total_value_added": {
            "low": round(totals["total_value_added"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["total_value_added"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["total_value_added"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
        "total_economic_output": {
            "low": round(totals["total_economic_output"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["total_economic_output"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["total_economic_output"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
        "total_multi_tier_tax_lift": {
            "low": round(totals["total_multi_tier_tax_lift"] * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(totals["total_multi_tier_tax_lift"] * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(totals["total_multi_tier_tax_lift"] * SENSITIVITY_HIGH_FACTOR, 2),
        },
    }

    return totals


def build_scenario_comparison(
    gdf_mapped: gpd.GeoDataFrame,
    snapshots: dict[str, dict[str, Any]],
    baseline_name: str,
    comparison_names: list[str] | None = None,
    geoid_to_pos: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Build side-by-side comparison records, display DataFrame, and per-tract breakdowns."""
    if baseline_name not in snapshots:
        raise KeyError(f"Baseline scenario '{baseline_name}' does not exist.")

    ordered_names: list[str] = [baseline_name]
    for name in comparison_names or []:
        if name in snapshots and name != baseline_name and name not in ordered_names:
            ordered_names.append(name)

    resolved_geoid_to_pos = geoid_to_pos
    if resolved_geoid_to_pos is None and gdf_mapped is not None and not gdf_mapped.empty:
        resolved_geoid_to_pos = {}
        for pos, geoid_val in enumerate(gdf_mapped["GEOID"].tolist()):
            resolved_geoid_to_pos.setdefault(str(geoid_val), pos)

    portfolios: dict[str, dict[str, Any]] = {}
    for name in ordered_names:
        snap = snapshots[name]
        portfolios[name] = compute_scenario_portfolio(
            gdf_mapped,
            snap.get("tract_modifications", {}),
            tract_input_overrides=snap.get("tract_input_overrides"),
            geoid_to_pos=resolved_geoid_to_pos,
        )

    base_port = portfolios[baseline_name]
    comparison_records: list[dict[str, Any]] = []
    tract_breakdowns_by_scenario: dict[str, pd.DataFrame] = {}

    for name in ordered_names:
        snap = snapshots[name]
        port = portfolios[name]
        is_baseline = name == baseline_name

        record: dict[str, Any] = {
            "scenario_name": name,
            "role": "Baseline" if is_baseline else "Comparison",
            "baseline_scenario": baseline_name,
            "created_at": snap.get("created_at", ""),
            "modified_tract_count": port["modified_tract_count"],
            "anchor_count": port["anchor_count"],
            "anchors": port["anchors_summary"],
        }

        for metric_key, _ in COMPARISON_METRIC_SPECS:
            val = port[metric_key]
            base_val = base_port[metric_key]
            delta = 0 if is_baseline else round(val - base_val, 2)
            if isinstance(val, int) and isinstance(base_val, int):
                delta = int(delta)
            record[metric_key] = val
            record[f"delta_{metric_key}"] = delta

        comparison_records.append(record)
        tract_breakdowns_by_scenario[name] = pd.DataFrame(port["tract_breakdowns"])

    # Build a clean side-by-side display DataFrame (rows = metrics, columns = scenarios + deltas)
    metric_rows: list[dict[str, Any]] = [
        {
            "Metric": "Modified Tracts",
            baseline_name: base_port["modified_tract_count"],
            **{
                col_key: col_val
                for name in ordered_names[1:]
                for col_key, col_val in [
                    (name, portfolios[name]["modified_tract_count"]),
                    (
                        f"Δ {name} vs Baseline",
                        portfolios[name]["modified_tract_count"]
                        - base_port["modified_tract_count"],
                    ),
                ]
            },
        },
        {
            "Metric": "Deployed Anchors",
            baseline_name: base_port["anchor_count"],
            **{
                col_key: col_val
                for name in ordered_names[1:]
                for col_key, col_val in [
                    (name, portfolios[name]["anchor_count"]),
                    (
                        f"Δ {name} vs Baseline",
                        portfolios[name]["anchor_count"] - base_port["anchor_count"],
                    ),
                ]
            },
        },
    ]

    for metric_key, metric_label in COMPARISON_METRIC_SPECS:
        row: dict[str, Any] = {
            "Metric": metric_label,
            baseline_name: base_port[metric_key],
        }
        for name in ordered_names[1:]:
            comp_val = portfolios[name][metric_key]
            delta_val = round(comp_val - base_port[metric_key], 2)
            if isinstance(comp_val, int) and isinstance(base_port[metric_key], int):
                delta_val = int(delta_val)
            row[name] = comp_val
            row[f"Δ {name} vs Baseline"] = delta_val
        metric_rows.append(row)

    comparison_df = pd.DataFrame(metric_rows)

    return {
        "baseline_name": baseline_name,
        "scenario_names": ordered_names,
        "comparison_records": comparison_records,
        "comparison_df": comparison_df,
        "portfolios": portfolios,
        "tract_breakdowns_by_scenario": tract_breakdowns_by_scenario,
    }


def export_comparison_csv(comparison_records: list[dict[str, Any]]) -> str:
    """Serialize scenario comparison records (totals + deltas) to a UTF-8 CSV string."""
    if not comparison_records:
        return ""
    df = sanitize_dataframe_for_csv(pd.DataFrame(comparison_records))
    return df.to_csv(index=False)


def export_scenarios_json(
    gdf_mapped: gpd.GeoDataFrame,
    snapshots: dict[str, dict[str, Any]],
    selected_names: list[str] | None = None,
    portfolios: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Serialize scenario definitions and computed portfolio metrics to a JSON bundle."""
    names_to_export = (
        [n for n in selected_names if n in snapshots]
        if selected_names is not None
        else list(snapshots.keys())
    )

    exported_scenarios = []
    for name in names_to_export:
        snap = snapshots[name]
        mods = normalize_tract_modifications(snap.get("tract_modifications", {}))
        overrides = normalize_tract_input_overrides(snap.get("tract_input_overrides"))
        if portfolios is not None and name in portfolios:
            portfolio = portfolios[name]
        else:
            portfolio = compute_scenario_portfolio(
                gdf_mapped,
                mods,
                tract_input_overrides=overrides,
            )
        portfolio_summary = {k: v for k, v in portfolio.items() if k != "tract_breakdowns"}
        exported_entry: dict[str, Any] = {
            "name": name,
            "created_at": snap.get("created_at", _utc_now_iso()),
            "tract_modifications": mods,
            "portfolio_totals": portfolio_summary,
            "tract_breakdowns": portfolio["tract_breakdowns"],
        }
        if overrides:
            exported_entry["tract_input_overrides"] = overrides
        exported_scenarios.append(exported_entry)

    payload = {
        "schema_version": SCENARIO_SCHEMA_VERSION,
        "exported_at": _utc_now_iso(),
        "scenario_count": len(exported_scenarios),
        "scenarios": exported_scenarios,
    }
    return json.dumps(payload, indent=2)


def import_scenarios_json(
    raw_json_text: str,
    existing_snapshots: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    """Parse and restore scenario snapshots from an exported JSON bundle.

    Does not mutate ``existing_snapshots`` in place; returns
    ``(updated_snapshots, imported_names, warnings)``.
    Raises ``ValueError`` if the payload exceeds size/count bounds, is malformed JSON,
    or is missing required structure.
    """
    if isinstance(raw_json_text, str):
        raw_byte_len = len(raw_json_text.encode("utf-8"))
    elif isinstance(raw_json_text, (bytes, bytearray)):
        raw_byte_len = len(raw_json_text)
    else:
        raise ValueError("Invalid JSON file: expected a JSON string.")

    if raw_byte_len > MAX_IMPORT_BYTES:
        raise ValueError(
            f"Scenario JSON bundle exceeds the maximum allowed size of {MAX_IMPORT_BYTES:,} bytes."
        )

    try:
        payload = json.loads(raw_json_text)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError(f"Invalid JSON file: {exc}") from exc

    if not isinstance(payload, dict) or "scenarios" not in payload:
        raise ValueError("Invalid scenario bundle: expected a JSON object with a 'scenarios' list.")

    raw_scenarios = payload.get("scenarios")
    if not isinstance(raw_scenarios, list):
        raise ValueError("Invalid scenario bundle: 'scenarios' must be a list.")

    if len(raw_scenarios) > MAX_SCENARIOS:
        raise ValueError(
            f"Scenario bundle contains {len(raw_scenarios)} scenarios, exceeding the maximum allowed ({MAX_SCENARIOS})."
        )

    updated = copy.deepcopy(existing_snapshots)
    existing_lower = {k.strip().lower(): k for k in updated}
    imported_names: list[str] = []
    warnings: list[str] = []

    for idx, item in enumerate(raw_scenarios):
        if len(updated) >= MAX_SCENARIOS:
            warnings.append(
                f"Reached maximum of {MAX_SCENARIOS} saved scenarios; skipped remaining scenario(s) in bundle."
            )
            break

        if not isinstance(item, dict):
            warnings.append(f"Skipped entry #{idx + 1}: expected a scenario object.")
            continue

        name = str(item.get("name", "")).strip()
        if not name:
            warnings.append(f"Skipped entry #{idx + 1}: missing scenario name.")
            continue
        if len(name) > MAX_SCENARIO_NAME_LEN:
            warnings.append(
                f"Skipped entry #{idx + 1}: scenario name exceeds {MAX_SCENARIO_NAME_LEN} characters."
            )
            continue

        raw_mods = item.get("tract_modifications")
        if raw_mods is None:
            raw_mods = {}
        if not isinstance(raw_mods, dict):
            warnings.append(f"Skipped '{name}': 'tract_modifications' must be an object.")
            continue

        if len(raw_mods) > MAX_TRACTS_PER_SCENARIO:
            warnings.append(
                f"Scenario '{name}' exceeded the maximum of {MAX_TRACTS_PER_SCENARIO} modified tracts; "
                f"only the first {MAX_TRACTS_PER_SCENARIO} tract entries were processed."
            )

        cleaned_mods: dict[str, list[str]] = {}
        unknown_anchors: list[str] = []
        duplicate_anchor_count = 0
        capped_anchor_tracts = 0
        for geoid, anchors in itertools.islice(raw_mods.items(), MAX_TRACTS_PER_SCENARIO):
            if not isinstance(anchors, list):
                continue
            seen_anchors: set[str] = set()
            valid_list: list[str] = []
            tract_capped = False
            for anchor in anchors:
                anchor_str = str(anchor)
                if anchor_str not in IO_MATRIX:
                    unknown_anchors.append(anchor_str)
                    continue
                if anchor_str in seen_anchors:
                    duplicate_anchor_count += 1
                    continue
                if len(valid_list) >= MAX_ANCHORS_PER_TRACT:
                    tract_capped = True
                    break
                seen_anchors.add(anchor_str)
                valid_list.append(anchor_str)
            if tract_capped:
                capped_anchor_tracts += 1
            if valid_list:
                cleaned_mods[str(geoid)] = valid_list

        if unknown_anchors:
            warnings.append(
                f"Scenario '{name}' skipped unrecognized anchor(s): {', '.join(sorted(set(unknown_anchors)))}."
            )
        if duplicate_anchor_count:
            warnings.append(
                f"Scenario '{name}' removed {duplicate_anchor_count} duplicate anchor(s)."
            )
        if capped_anchor_tracts:
            warnings.append(
                f"Scenario '{name}' capped {capped_anchor_tracts} tract(s) at {MAX_ANCHORS_PER_TRACT} anchors."
            )

        created_at = item.get("created_at")
        cleaned_created_at = _CONTROL_CHAR_RE.sub("", str(created_at)).strip() if created_at else ""
        created_at_str = cleaned_created_at or _utc_now_iso()

        raw_overrides = item.get("tract_input_overrides")
        cleaned_overrides = normalize_tract_input_overrides(raw_overrides)

        ok, msg = save_scenario_snapshot(
            updated,
            name=name,
            tract_modifications=cleaned_mods,
            created_at=created_at_str,
            tract_input_overrides=cleaned_overrides or None,
            existing_lower=existing_lower,
        )
        if ok:
            imported_names.append(name)
        else:
            warnings.append(msg)

    return updated, imported_names, warnings


def _snapshot_content_fingerprint(
    snapshots: dict[str, dict[str, Any]],
    ordered_names: list[str],
) -> str:
    """Return a deterministic SHA-256 fingerprint for the selected scenario snapshots."""
    payload = [
        {
            "name": name,
            "created_at": snapshots[name].get("created_at", ""),
            "tract_modifications": normalize_tract_modifications(
                snapshots[name].get("tract_modifications", {})
            ),
            "tract_input_overrides": normalize_tract_input_overrides(
                snapshots[name].get("tract_input_overrides")
            ),
        }
        for name in ordered_names
        if name in snapshots
    ]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def get_memoized_scenario_comparison(
    session_state: MutableMapping[str, Any],
    gdf_mapped: gpd.GeoDataFrame,
    snapshots: dict[str, dict[str, Any]],
    baseline_name: str,
    comparison_names: list[str] | None = None,
    geoid_to_pos: dict[str, int] | None = None,
    dataset_timestamp: str | None = None,
) -> tuple[dict[str, Any], bytes, bytes]:
    """Memoize scenario comparison tables and CSV/JSON export bytes in session_state."""
    ordered_names: list[str] = [baseline_name]
    for name in comparison_names or []:
        if name in snapshots and name != baseline_name and name not in ordered_names:
            ordered_names.append(name)

    fingerprint = _snapshot_content_fingerprint(snapshots, ordered_names)
    memo_key = (
        dataset_timestamp,
        baseline_name,
        tuple(ordered_names[1:]),
        fingerprint,
    )

    if (
        session_state.get("_scenario_comparison_memo_key") == memo_key
        and "_scenario_comparison_memo_value" in session_state
    ):
        return session_state["_scenario_comparison_memo_value"]

    comparison = build_scenario_comparison(
        gdf_mapped=gdf_mapped,
        snapshots=snapshots,
        baseline_name=baseline_name,
        comparison_names=comparison_names,
        geoid_to_pos=geoid_to_pos,
    )
    csv_payload = export_comparison_csv(comparison["comparison_records"]).encode("utf-8-sig")
    json_payload = export_scenarios_json(
        gdf_mapped=gdf_mapped,
        snapshots=snapshots,
        selected_names=comparison["scenario_names"],
        portfolios=comparison["portfolios"],
    ).encode("utf-8")
    result = (comparison, csv_payload, json_payload)
    session_state["_scenario_comparison_memo_key"] = memo_key
    session_state["_scenario_comparison_memo_value"] = result
    return result
