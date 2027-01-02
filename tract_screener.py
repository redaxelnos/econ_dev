"""Weighted multi-criteria census tract screening, overlay intersection,
suitability scoring, county action profiling, and human-centered Decision Pack
exports (clean CSV, multi-sheet Excel .xlsx, and ZIP bundles) for PA Economic Gap Analysis.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from simulation_utils import sanitize_dataframe_for_csv

try:
    import openpyxl
    from openpyxl.chart import BarChart, Reference
    from openpyxl.formatting.rule import CellIsRule, ColorScaleRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    OPENPYXL_AVAILABLE = True
except ImportError:  # pragma: no cover - graceful fallback when openpyxl is absent
    OPENPYXL_AVAILABLE = False

CRITERION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "job_growth",
        "label": "Total Job Growth",
        "data_source_label": "LODES 5-Year Net Job Change (All Wages)",
        "default_weight": 30.0,
        "default_direction": "higher",
        "step": 10,
        "format": "signed_int",
    },
    {
        "key": "high_wage_growth",
        "label": "High-Wage Job Growth",
        "data_source_label": "LODES 5-Year High-Wage Job Change (>$40k/yr)",
        "default_weight": 35.0,
        "default_direction": "higher",
        "step": 10,
        "format": "signed_int",
    },
    {
        "key": "baseline_jobs",
        "label": "Baseline Jobs",
        "data_source_label": "LODES Baseline Workplace Employment",
        "default_weight": 20.0,
        "default_direction": "higher",
        "step": 25,
        "format": "int",
    },
    {
        "key": "median_home_value",
        "label": "Median Home Value ($)",
        "data_source_label": "Census ACS 5-Year Median Home Value",
        "default_weight": 15.0,
        "default_direction": "lower",
        "step": 5000,
        "format": "currency",
    },
)

CRITERION_KEYS: tuple[str, ...] = tuple(spec["key"] for spec in CRITERION_SPECS)

DEFAULT_WEIGHTS: dict[str, float] = {
    spec["key"]: float(spec["default_weight"]) for spec in CRITERION_SPECS
}

DEFAULT_DIRECTIONS: dict[str, str] = {
    spec["key"]: str(spec["default_direction"]) for spec in CRITERION_SPECS
}

OVERLAY_FLAG_BY_KEY: dict[str, str] = {
    "qct": "is_qct",
    "oz": "is_oz",
    "high_opp": "is_high_opp",
    "high_risk": "is_high_risk",
}

OVERLAY_FLAG_COLUMNS: tuple[str, ...] = tuple(OVERLAY_FLAG_BY_KEY.values())

OVERLAY_DISPLAY_LABELS: dict[str, str] = {
    "qct": "HUD QCT",
    "oz": "Opportunity Zones",
    "high_opp": "High-Opportunity",
    "high_risk": "High-Risk",
}

CRITERION_SPEC_BY_KEY: dict[str, dict[str, Any]] = {spec["key"]: spec for spec in CRITERION_SPECS}


def _format_criterion_bound(value: float, fmt: str) -> str:
    if fmt == "currency":
        return f"${round(value):,}"
    if fmt == "signed_int":
        return f"{round(value):+,}"
    return f"{round(value):,}"


def build_active_filter_summary(
    *,
    screener_enabled: bool,
    numeric_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
    county_fps: Iterable[str] | None = None,
    county_name_map: Mapping[str, str] | None = None,
    filter_by_overlays: bool = False,
    active_overlays: Iterable[str] | None = None,
    overlay_logic: str = "AND",
    include_missing_home_value: bool = True,
) -> list[str]:
    """Return plain-language descriptions of active overlay and screener filters."""
    parts: list[str] = []

    if filter_by_overlays and active_overlays:
        overlay_labels = [
            OVERLAY_DISPLAY_LABELS.get(str(o).strip(), str(o).strip())
            for o in active_overlays
            if str(o).strip()
        ]
        if overlay_labels:
            logic_label = (
                "ANY" if str(overlay_logic or "AND").strip().upper() in {"ANY", "OR"} else "ALL"
            )
            parts.append(f"Overlays ({logic_label}): {', '.join(overlay_labels)}")

    if screener_enabled:
        counties = [str(c).strip().zfill(3) for c in (county_fps or ()) if str(c).strip()]
        if counties:
            cmap = county_name_map or {}
            names = [cmap.get(c, f"County {c}") for c in counties]
            if len(names) <= 3:
                parts.append(f"Counties: {', '.join(names)}")
            else:
                parts.append(f"Counties: {', '.join(names[:2])} +{len(names) - 2} more")

        if numeric_ranges:
            for key in CRITERION_KEYS:
                bounds = numeric_ranges.get(key)
                if not bounds:
                    continue
                lo, hi = bounds
                if lo is None and hi is None:
                    continue
                spec = CRITERION_SPEC_BY_KEY[key]
                fmt = str(spec["format"])
                label = str(spec["label"])
                if lo is not None and hi is not None:
                    range_text = (
                        f"{_format_criterion_bound(lo, fmt)} to {_format_criterion_bound(hi, fmt)}"
                    )
                elif lo is not None:
                    range_text = f">= {_format_criterion_bound(lo, fmt)}"
                else:
                    range_text = f"<= {_format_criterion_bound(hi, fmt)}"
                if key == "median_home_value" and not include_missing_home_value:
                    range_text += " (excluding missing ACS)"
                parts.append(f"{label}: {range_text}")

    return parts


SHORTLIST_EXPORT_COLUMNS: tuple[str, ...] = (
    "suitability_rank",
    "suitability_score",
    "GEOID",
    "tract_display_name",
    "county_name",
    "COUNTYFP",
    "baseline_jobs",
    "job_growth",
    "high_wage_growth",
    "median_home_value",
    "home_value_display",
    "is_qct",
    "is_oz",
    "is_high_opp",
    "is_high_risk",
    "Investment_Rating",
)

COUNTY_SUMMARY_COLUMNS: tuple[str, ...] = (
    "county_rank",
    "COUNTYFP",
    "county_name",
    "county_archetype",
    "recommended_strategy",
    "shortlisted_tracts",
    "avg_suitability_score",
    "max_suitability_score",
    "total_baseline_jobs",
    "net_job_growth",
    "net_high_wage_growth",
    "median_acs_home_value",
    "acs_suppressed_tracts",
    "qct_tracts",
    "oz_tracts",
    "high_opp_tracts",
    "high_risk_tracts",
    "top_tract_name",
    "top_tract_geoid",
)

_NON_ASCII_RE = re.compile(r"[^\x20-\x7E\n\r\t]+")


def clean_export_text(value: Any) -> str:
    """Convert display strings to clean ASCII text free of emojis or mojibake-prone symbols."""
    if value is None or pd.isna(value):
        return ""
    text = str(value)
    text = (
        text.replace("\u2014", " - ")
        .replace("\u2013", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00d7", "x")
        .replace("\u00a0", " ")
    )
    text = _NON_ASCII_RE.sub("", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text


def extract_rating_tier(rating_text: Any) -> str:
    """Extract clean ASCII rating tier name from an Investment_Rating string."""
    cleaned = clean_export_text(rating_text)
    if not cleaned:
        return "Unclassified"
    return cleaned.split("|", 1)[0].strip() or "Unclassified"


def classify_score_band(
    score: float | None,
    p50: float,
    p75: float,
    p95: float,
) -> str:
    """Translate a 0-100 suitability score into a relative human-readable band."""
    if score is None or pd.isna(score):
        return "Unscored"
    val = float(score)
    if val >= p95 and p95 > p50:
        return "Top 5% Standout"
    if val >= p75 and p75 > p50:
        return "Above Typical (Top 25%)"
    if val >= p50:
        return "Core Cluster (Upper Half)"
    return "Below Median / Turnaround Watch"


def classify_county_archetype(
    *,
    shortlisted_tracts: int,
    total_baseline_jobs: float,
    net_job_growth: float,
    net_high_wage_growth: float,
    qct_tracts: int,
    oz_tracts: int,
    high_opp_tracts: int,
    high_risk_tracts: int,
) -> tuple[str, str]:
    """Classify a county shortlist profile into a human-focused archetype and action strategy."""
    n = max(int(shortlisted_tracts), 1)
    distressed_share = min(1.0, (int(qct_tracts) + int(oz_tracts)) / n)
    high_opp_share = int(high_opp_tracts) / n
    high_risk_share = int(high_risk_tracts) / n

    if total_baseline_jobs >= 150_000 and shortlisted_tracts >= 30:
        return (
            "Anchor Metro Hub",
            "Pair transit/corridor capacity with targeted QCT/OZ catalytic anchors to connect distressed neighborhoods to core high-wage growth.",
        )
    if high_opp_share >= 0.45 and net_job_growth > 0 and high_risk_share < 0.15:
        return (
            "High-Growth Expansion Market",
            "Prioritize workforce housing, childcare, and transit/utility capacity to sustain high-wage momentum without displacing local residents.",
        )
    if (
        net_job_growth < 0
        or high_risk_share >= 0.25
        or (distressed_share >= 0.65 and high_opp_share < 0.20)
    ):
        return (
            "Distressed Turnaround Priority",
            "Stack LIHTC (QCT), Opportunity Zone equity, and community-scale anchors (clinics, grocery, childcare, skills hubs) to arrest job leakage.",
        )
    if high_opp_tracts > 0 and (qct_tracts > 0 or oz_tracts > 0):
        return (
            "Mixed Transition Corridor",
            "Bridge adjacent High-Opportunity hubs and federally distressed tracts via transit links, site-ready infill, and employer workforce pipelines.",
        )
    return (
        "Stable / Community Market",
        "Focus on right-sized community investments (small-scale healthcare, childcare, EV/micro-grid hubs, or niche manufacturing) matched to local job scale.",
    )


def extract_county_fp_series(df: pd.DataFrame) -> pd.Series:
    """Return a Series of 3-digit zero-padded county FIPS strings from COUNTYFP or GEOID."""
    if df.empty:
        return pd.Series(dtype=object, index=df.index)

    if "COUNTYFP" in df.columns:
        raw_cfp = df["COUNTYFP"]
        non_empty = raw_cfp.notna() & (raw_cfp.astype(str).str.strip() != "")
        from_col = raw_cfp.astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(3)
    else:
        non_empty = pd.Series(False, index=df.index)
        from_col = pd.Series("", index=df.index, dtype=object)

    if "GEOID" in df.columns:
        geoid_s = df["GEOID"].astype(str).str.strip()
        from_geoid = geoid_s.where(geoid_s.str.len() >= 5, "").str.slice(2, 5)
    else:
        from_geoid = pd.Series("", index=df.index, dtype=object)

    return from_col.where(non_empty, from_geoid)


def resolve_home_value_series(df: pd.DataFrame) -> pd.Series:
    """Return numeric home values from median_home_value (preserving NaNs) or baseline_home_value."""
    if df.empty:
        return pd.Series(dtype=float, index=df.index)
    if "median_home_value" in df.columns:
        return pd.to_numeric(df["median_home_value"], errors="coerce")
    if "baseline_home_value" in df.columns:
        return pd.to_numeric(df["baseline_home_value"], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _resolve_criterion_series(df: pd.DataFrame, key: str) -> pd.Series:
    if key == "median_home_value":
        return resolve_home_value_series(df)
    if key in df.columns:
        return pd.to_numeric(df[key], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _match_oz_mask(geoid_s: pd.Series, gdf_oz: pd.DataFrame | None) -> pd.Series:
    """Match Opportunity Zones by exact 11-digit GEOID first to avoid 6-digit cross-county collisions."""
    empty_mask = pd.Series(False, index=geoid_s.index, dtype=bool)
    if gdf_oz is None or gdf_oz.empty:
        return empty_mask

    for id_col in ("GEOID", "GEOID10"):
        if id_col in gdf_oz.columns:
            full_ids = {v for v in gdf_oz[id_col].dropna().astype(str).str.strip() if len(v) >= 11}
            if full_ids:
                return geoid_s.isin(full_ids)

    if "TRACT" in gdf_oz.columns:
        oz_tokens = {v for v in gdf_oz["TRACT"].dropna().astype(str).str.strip() if v}
        if oz_tokens:
            if all(len(t) >= 11 for t in oz_tokens):
                return geoid_s.isin(oz_tokens)
            mask = empty_mask.copy()
            oz_by_len: dict[int, set[str]] = {}
            for token in oz_tokens:
                oz_by_len.setdefault(len(token), set()).add(token)
            for length, tokens in oz_by_len.items():
                mask = mask | (
                    (geoid_s.str.len() >= length) & geoid_s.str.slice(-length).isin(tokens)
                )
            return mask

    return empty_mask


def compute_designation_flags(
    gdf_mapped: pd.DataFrame,
    gdf_qct: pd.DataFrame | None = None,
    gdf_oz: pd.DataFrame | None = None,
    qct_available: bool = True,
    oz_available: bool = True,
) -> pd.DataFrame:
    """Attach boolean designation flags (is_qct, is_oz, is_high_opp, is_high_risk) without mutating input."""
    result = gdf_mapped.copy()
    if result.empty:
        for col in OVERLAY_FLAG_COLUMNS:
            result[col] = pd.Series(dtype=bool, index=result.index)
        return result

    geoid_s = (
        result["GEOID"].astype(str).str.strip()
        if "GEOID" in result.columns
        else pd.Series("", index=result.index, dtype=object)
    )

    if not qct_available:
        is_qct = pd.Series(False, index=result.index, dtype=bool)
    elif gdf_qct is not None:
        qct_ids = (
            {v for v in gdf_qct["GEOID"].dropna().astype(str).str.strip() if v}
            if not gdf_qct.empty and "GEOID" in gdf_qct.columns
            else set()
        )
        is_qct = geoid_s.isin(qct_ids) if qct_ids else pd.Series(False, index=result.index)
    elif "is_qct" in result.columns:
        is_qct = result["is_qct"].fillna(False).astype(bool)
    else:
        is_qct = pd.Series(False, index=result.index, dtype=bool)

    if not oz_available:
        is_oz = pd.Series(False, index=result.index, dtype=bool)
    elif gdf_oz is not None:
        is_oz = _match_oz_mask(geoid_s, gdf_oz)
    elif "is_oz" in result.columns:
        is_oz = result["is_oz"].fillna(False).astype(bool)
    else:
        is_oz = pd.Series(False, index=result.index, dtype=bool)

    if "is_high_opp" in result.columns:
        is_high_opp = result["is_high_opp"].fillna(False).astype(bool)
    elif "Investment_Rating" in result.columns:
        is_high_opp = (
            result["Investment_Rating"].astype(str).str.contains("High Opportunity", na=False)
        )
    else:
        is_high_opp = pd.Series(False, index=result.index, dtype=bool)

    if "is_high_risk" in result.columns:
        is_high_risk = result["is_high_risk"].fillna(False).astype(bool)
    elif "Investment_Rating" in result.columns:
        is_high_risk = result["Investment_Rating"].astype(str).str.contains("High-Risk", na=False)
    else:
        is_high_risk = pd.Series(False, index=result.index, dtype=bool)

    result["is_qct"] = is_qct.astype(bool)
    result["is_oz"] = is_oz.astype(bool)
    result["is_high_opp"] = is_high_opp.astype(bool)
    result["is_high_risk"] = is_high_risk.astype(bool)
    return result


def get_metric_bounds(df: pd.DataFrame, column: str) -> tuple[float, float] | None:
    """Return finite (min, max) bounds for a screening criterion, or None if unavailable."""
    if df is None or df.empty:
        return None
    series = _resolve_criterion_series(df, column)
    finite = series[np.isfinite(series.to_numpy(dtype=float, na_value=np.nan))]
    if finite.empty:
        return None
    return float(finite.min()), float(finite.max())


def normalize_weights(
    weights: Mapping[str, float] | None,
    available_criteria: Sequence[str] | None = None,
) -> dict[str, float]:
    """Normalize non-negative criterion weights to sum to 1.0, with equal-weight fallback."""
    keys = tuple(available_criteria) if available_criteria is not None else CRITERION_KEYS
    if not keys:
        return {}

    source = DEFAULT_WEIGHTS if weights is None else weights
    cleaned: dict[str, float] = {}
    for key in keys:
        raw = source.get(key, 0.0)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = 0.0
        cleaned[key] = max(0.0, val) if np.isfinite(val) else 0.0

    total = sum(cleaned.values())
    if total <= 0.0:
        equal = 1.0 / len(keys)
        return dict.fromkeys(keys, equal)

    return {key: val / total for key, val in cleaned.items()}


def filter_tracts_by_criteria(
    df: pd.DataFrame,
    *,
    numeric_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
    county_fps: Iterable[str] | None = None,
    active_overlays: Iterable[str] | None = None,
    overlay_logic: str = "AND",
    available_overlays: Mapping[str, bool] | None = None,
    include_missing_home_value: bool = True,
) -> pd.DataFrame:
    """Evaluate composable range, county, and overlay intersection predicates over tracts."""
    if df is None or df.empty:
        return df.copy() if df is not None else pd.DataFrame()

    mask = pd.Series(True, index=df.index, dtype=bool)

    if numeric_ranges:
        for col, bounds in numeric_ranges.items():
            if bounds is None:
                continue
            low, high = bounds
            if low is None and high is None:
                continue
            series = _resolve_criterion_series(df, col)
            is_missing = series.isna()
            col_mask = pd.Series(True, index=df.index, dtype=bool)
            if low is not None:
                col_mask = col_mask & (series >= float(low))
            if high is not None:
                col_mask = col_mask & (series <= float(high))

            if col == "median_home_value" and include_missing_home_value:
                col_mask = col_mask | is_missing
            else:
                col_mask = col_mask & (~is_missing)

            mask = mask & col_mask

    if county_fps:
        normalized_counties = {str(c).strip().zfill(3) for c in county_fps if str(c).strip()}
        if normalized_counties:
            cfp_series = extract_county_fp_series(df)
            mask = mask & cfp_series.isin(normalized_counties)

    if active_overlays:
        avail_map = available_overlays or {}
        flag_cols: list[str] = []
        for item in active_overlays:
            key = str(item).strip()
            if key in OVERLAY_FLAG_BY_KEY:
                if not avail_map.get(key, True):
                    continue
                flag_col = OVERLAY_FLAG_BY_KEY[key]
            elif key in OVERLAY_FLAG_COLUMNS:
                short_key = key.removeprefix("is_")
                if not avail_map.get(short_key, True):
                    continue
                flag_col = key
            else:
                continue
            if flag_col in df.columns:
                flag_cols.append(flag_col)

        if flag_cols:
            logic_upper = str(overlay_logic or "AND").strip().upper()
            if logic_upper in {"ANY", "OR"}:
                overlay_mask = pd.Series(False, index=df.index, dtype=bool)
                for flag_col in flag_cols:
                    overlay_mask = overlay_mask | df[flag_col].fillna(False).astype(bool)
            else:
                overlay_mask = pd.Series(True, index=df.index, dtype=bool)
                for flag_col in flag_cols:
                    overlay_mask = overlay_mask & df[flag_col].fillna(False).astype(bool)
            mask = mask & overlay_mask

    return df.loc[mask].copy()


def score_and_rank_tracts(
    df: pd.DataFrame,
    *,
    weights: Mapping[str, float] | None = None,
    directions: Mapping[str, str] | None = None,
    reference_bounds: Mapping[str, tuple[float, float] | None] | None = None,
) -> pd.DataFrame:
    """Compute deterministic 0-100 weighted suitability scores and 1-based ranks."""
    result = df.copy()
    if result.empty:
        result["suitability_score"] = pd.Series(dtype=float, index=result.index)
        result["suitability_rank"] = pd.Series(dtype=int, index=result.index)
        return result

    dir_map = dict(DEFAULT_DIRECTIONS)
    if directions:
        for key, val in directions.items():
            if key in CRITERION_KEYS:
                dir_map[key] = "lower" if str(val).strip().lower() == "lower" else "higher"

    raw_weights = normalize_weights(weights, CRITERION_KEYS)

    n_rows = len(result)
    weighted_sum = np.zeros(n_rows, dtype=float)
    active_weight_sum = np.zeros(n_rows, dtype=float)

    for key in CRITERION_KEYS:
        weight = raw_weights.get(key, 0.0)
        if weight <= 0.0:
            continue
        series = _resolve_criterion_series(result, key)
        values = series.to_numpy(dtype=float, na_value=np.nan)
        finite_mask = np.isfinite(values)
        if not np.any(finite_mask):
            continue

        ref = reference_bounds.get(key) if reference_bounds else None
        if ref is not None:
            vmin, vmax = float(ref[0]), float(ref[1])
        else:
            vmin = float(np.nanmin(values[finite_mask]))
            vmax = float(np.nanmax(values[finite_mask]))

        norm = np.full(n_rows, np.nan, dtype=float)
        if vmax > vmin:
            norm[finite_mask] = np.clip((values[finite_mask] - vmin) / (vmax - vmin), 0.0, 1.0)
        else:
            norm[finite_mask] = 0.5

        if dir_map.get(key, "higher") == "lower":
            norm[finite_mask] = 1.0 - norm[finite_mask]

        weighted_sum = np.where(finite_mask, weighted_sum + weight * norm, weighted_sum)
        active_weight_sum = np.where(finite_mask, active_weight_sum + weight, active_weight_sum)

    scores = np.where(
        active_weight_sum > 0.0,
        np.clip(
            (weighted_sum / np.where(active_weight_sum > 0.0, active_weight_sum, 1.0)) * 100.0,
            0.0,
            100.0,
        ),
        0.0,
    )
    scores = np.round(scores, 1)
    result["suitability_score"] = scores

    hw_tie = (
        pd.to_numeric(result["high_wage_growth"], errors="coerce")
        .fillna(-np.inf)
        .to_numpy(dtype=float)
        if "high_wage_growth" in result.columns
        else np.zeros(n_rows, dtype=float)
    )
    jg_tie = (
        pd.to_numeric(result["job_growth"], errors="coerce").fillna(-np.inf).to_numpy(dtype=float)
        if "job_growth" in result.columns
        else np.zeros(n_rows, dtype=float)
    )
    geoid_tie = (
        result["GEOID"].astype(str).tolist()
        if "GEOID" in result.columns
        else [str(idx) for idx in result.index]
    )

    order = sorted(
        range(n_rows),
        key=lambda i: (-float(scores[i]), -float(hw_tie[i]), -float(jg_tie[i]), geoid_tie[i]),
    )
    ranks = np.empty(n_rows, dtype=int)
    for rank_idx, pos in enumerate(order, start=1):
        ranks[pos] = rank_idx
    result["suitability_rank"] = ranks
    return result


def build_screener_cache_key(
    *,
    screener_enabled: bool,
    numeric_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
    county_fps: Iterable[str] | None = None,
    filter_by_overlays: bool = False,
    active_overlays: Iterable[str] | None = None,
    overlay_logic: str = "AND",
    weights: Mapping[str, float] | None = None,
    directions: Mapping[str, str] | None = None,
    include_missing_home_value: bool = True,
) -> str:
    """Return a deterministic short cache-key digest for active screening and scoring settings."""
    payload = {
        "enabled": bool(screener_enabled),
        "ranges": {
            k: [
                None if v[0] is None else round(float(v[0]), 4),
                None if v[1] is None else round(float(v[1]), 4),
            ]
            for k, v in sorted((numeric_ranges or {}).items())
            if v is not None
        },
        "counties": sorted({str(c).strip().zfill(3) for c in (county_fps or ()) if str(c).strip()}),
        "filter_by_overlays": bool(filter_by_overlays),
        "overlays": sorted({str(o).strip() for o in (active_overlays or ()) if str(o).strip()}),
        "overlay_logic": str(overlay_logic or "AND").strip().upper(),
        "weights": {k: round(float(v), 4) for k, v in sorted((weights or DEFAULT_WEIGHTS).items())},
        "directions": {
            k: str(v).strip().lower() for k, v in sorted((directions or DEFAULT_DIRECTIONS).items())
        },
        "include_missing_hv": bool(include_missing_home_value),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def build_shortlist_dataframe(df: pd.DataFrame, *, ascii_clean: bool = True) -> pd.DataFrame:
    """Build an ordered, export-ready shortlist DataFrame for all matching screened tracts."""
    if df is None or df.empty:
        return pd.DataFrame(columns=list(SHORTLIST_EXPORT_COLUMNS))

    export_df = pd.DataFrame(index=df.index)
    export_df["suitability_rank"] = (
        df["suitability_rank"].astype(int)
        if "suitability_rank" in df.columns
        else range(1, len(df) + 1)
    )
    export_df["suitability_score"] = (
        pd.to_numeric(df["suitability_score"], errors="coerce").round(1)
        if "suitability_score" in df.columns
        else np.nan
    )
    export_df["GEOID"] = df["GEOID"].astype(str).str.strip() if "GEOID" in df.columns else ""
    export_df["tract_display_name"] = (
        df["tract_display_name"].astype(str)
        if "tract_display_name" in df.columns
        else export_df["GEOID"]
    )
    export_df["county_name"] = df["county_name"].astype(str) if "county_name" in df.columns else ""
    export_df["COUNTYFP"] = extract_county_fp_series(df)
    export_df["baseline_jobs"] = (
        pd.to_numeric(df["baseline_jobs"], errors="coerce")
        if "baseline_jobs" in df.columns
        else np.nan
    )
    export_df["job_growth"] = (
        pd.to_numeric(df["job_growth"], errors="coerce") if "job_growth" in df.columns else np.nan
    )
    export_df["high_wage_growth"] = (
        pd.to_numeric(df["high_wage_growth"], errors="coerce")
        if "high_wage_growth" in df.columns
        else np.nan
    )
    export_df["median_home_value"] = resolve_home_value_series(df)
    raw_hv_display = (
        df["home_value_display"].astype(str) if "home_value_display" in df.columns else ""
    )
    raw_rating = df["Investment_Rating"].astype(str) if "Investment_Rating" in df.columns else ""

    if ascii_clean:
        export_df["tract_display_name"] = export_df["tract_display_name"].map(clean_export_text)
        export_df["county_name"] = export_df["county_name"].map(clean_export_text)
        export_df["home_value_display"] = (
            raw_hv_display.map(clean_export_text)
            if isinstance(raw_hv_display, pd.Series)
            else clean_export_text(raw_hv_display)
        )
        export_df["Investment_Rating"] = (
            raw_rating.map(clean_export_text)
            if isinstance(raw_rating, pd.Series)
            else clean_export_text(raw_rating)
        )
    else:
        export_df["home_value_display"] = raw_hv_display
        export_df["Investment_Rating"] = raw_rating

    for flag_col in OVERLAY_FLAG_COLUMNS:
        export_df[flag_col] = (
            df[flag_col].fillna(False).astype(bool) if flag_col in df.columns else False
        )
    return export_df[list(SHORTLIST_EXPORT_COLUMNS)]


def build_county_summary_dataframe(
    df: pd.DataFrame,
    *,
    shortlist_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Roll up a screened tract shortlist into county-level metrics, archetypes, and strategies."""
    if shortlist_df is None:
        shortlist_df = build_shortlist_dataframe(df, ascii_clean=True)
    if shortlist_df.empty:
        return pd.DataFrame(columns=list(COUNTY_SUMMARY_COLUMNS))

    rows: list[dict[str, Any]] = []
    for (cfp, county_name), grp in shortlist_df.groupby(["COUNTYFP", "county_name"], sort=False):
        ordered = grp.sort_values(
            by=["suitability_score", "high_wage_growth", "job_growth"],
            ascending=[False, False, False],
            na_position="last",
        )
        top_row = ordered.iloc[0]
        shortlisted_count = len(grp)
        avg_score = (
            round(float(grp["suitability_score"].mean()), 1)
            if grp["suitability_score"].notna().any()
            else 0.0
        )
        max_score = (
            round(float(grp["suitability_score"].max()), 1)
            if grp["suitability_score"].notna().any()
            else 0.0
        )
        tot_jobs = round(float(grp["baseline_jobs"].fillna(0).sum()))
        net_jg = round(float(grp["job_growth"].fillna(0).sum()))
        net_hw = round(float(grp["high_wage_growth"].fillna(0).sum()))
        valid_hv = grp["median_home_value"].dropna()
        med_hv = round(float(valid_hv.median()), 0) if not valid_hv.empty else np.nan
        suppressed_hv = int(grp["median_home_value"].isna().sum())
        qct_n = int(grp["is_qct"].sum())
        oz_n = int(grp["is_oz"].sum())
        opp_n = int(grp["is_high_opp"].sum())
        risk_n = int(grp["is_high_risk"].sum())

        archetype, strategy = classify_county_archetype(
            shortlisted_tracts=shortlisted_count,
            total_baseline_jobs=tot_jobs,
            net_job_growth=net_jg,
            net_high_wage_growth=net_hw,
            qct_tracts=qct_n,
            oz_tracts=oz_n,
            high_opp_tracts=opp_n,
            high_risk_tracts=risk_n,
        )
        rows.append(
            {
                "COUNTYFP": str(cfp).zfill(3),
                "county_name": str(county_name) or f"County {str(cfp).zfill(3)}",
                "county_archetype": archetype,
                "recommended_strategy": strategy,
                "shortlisted_tracts": shortlisted_count,
                "avg_suitability_score": avg_score,
                "max_suitability_score": max_score,
                "total_baseline_jobs": tot_jobs,
                "net_job_growth": net_jg,
                "net_high_wage_growth": net_hw,
                "median_acs_home_value": med_hv,
                "acs_suppressed_tracts": suppressed_hv,
                "qct_tracts": qct_n,
                "oz_tracts": oz_n,
                "high_opp_tracts": opp_n,
                "high_risk_tracts": risk_n,
                "top_tract_name": str(top_row["tract_display_name"]),
                "top_tract_geoid": str(top_row["GEOID"]),
            }
        )

    county_df = (
        pd.DataFrame(rows)
        .sort_values(
            by=["shortlisted_tracts", "net_high_wage_growth", "avg_suitability_score"],
            ascending=[False, False, False],
        )
        .reset_index(drop=True)
    )
    county_df.insert(0, "county_rank", range(1, len(county_df) + 1))
    return county_df[list(COUNTY_SUMMARY_COLUMNS)]


def export_shortlist_csv(
    df: pd.DataFrame,
    *,
    shortlist_df: pd.DataFrame | None = None,
) -> str:
    """Serialize the screened tract shortlist to a clean ASCII, formula-injection-safe CSV string."""
    if shortlist_df is None:
        shortlist_df = build_shortlist_dataframe(df, ascii_clean=True)
    sanitized = sanitize_dataframe_for_csv(shortlist_df)
    return sanitized.to_csv(index=False)


def export_county_summary_csv(
    df: pd.DataFrame,
    *,
    shortlist_df: pd.DataFrame | None = None,
    county_df: pd.DataFrame | None = None,
) -> str:
    """Serialize the county action summary to a clean ASCII, formula-injection-safe CSV string."""
    if county_df is None:
        county_df = build_county_summary_dataframe(df, shortlist_df=shortlist_df)
    sanitized = sanitize_dataframe_for_csv(county_df)
    return sanitized.to_csv(index=False)


def build_score_and_data_guide_markdown(
    df: pd.DataFrame,
    *,
    active_filters_summary: str | None = None,
    data_vintages: Mapping[str, str] | None = None,
    shortlist_df: pd.DataFrame | None = None,
    county_df: pd.DataFrame | None = None,
) -> str:
    """Generate a plain-English Markdown companion guide explaining scores, ratings, and county strategies."""
    if shortlist_df is None:
        shortlist_df = build_shortlist_dataframe(df, ascii_clean=True)
    if county_df is None:
        county_df = build_county_summary_dataframe(df, shortlist_df=shortlist_df)
    vintages = dict(data_vintages or {})
    lodes_v = vintages.get("lodes8", "2019-2024 (Census LEHD LODES8)")
    acs_v = vintages.get("acs_b25077", "2024 ACS 5-Year (B25077_001E)")
    tiger_v = vintages.get("tiger_tracts", "2026 TIGER/Line Tracts")
    qct_v = vintages.get("hud_qct", "HUD Qualified Census Tracts")
    oz_v = vintages.get(
        "opportunity_zones", "Federal Qualified Opportunity Zones (2018 Designation)"
    )

    n_tracts = len(shortlist_df)
    n_counties = len(county_df)
    scores = (
        shortlist_df["suitability_score"].dropna()
        if not shortlist_df.empty
        else pd.Series(dtype=float)
    )
    p25 = float(scores.quantile(0.25)) if not scores.empty else 0.0
    p50 = float(scores.quantile(0.50)) if not scores.empty else 0.0
    p75 = float(scores.quantile(0.75)) if not scores.empty else 0.0
    p95 = float(scores.quantile(0.95)) if not scores.empty else 0.0
    s_max = float(scores.max()) if not scores.empty else 0.0
    suppressed_n = (
        int(shortlist_df["median_home_value"].isna().sum()) if not shortlist_df.empty else 0
    )

    lines = [
        "# Pennsylvania Economic & Infrastructure Shortlist - Companion Guide",
        "",
        f"Generated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Scope: {n_tracts:,} shortlisted census tracts across {n_counties:,} Pennsylvania counties.",
    ]
    if active_filters_summary:
        lines.append(f"Active Filters: {clean_export_text(active_filters_summary)}")

    lines.extend(
        [
            "",
            "## 1. How to Read the Suitability Score (0-100)",
            "- Each tract is scored across four indicators using min-max normalization against statewide Pennsylvania bounds:",
            "  - **High-Wage Job Growth (default 35%, higher is better):** Net change in jobs paying >$40k/yr (`CE03`).",
            "  - **Total Job Growth (default 30%, higher is better):** Net change in all workplace jobs (`C000`).",
            "  - **Baseline Jobs (default 20%, higher is better):** Current workplace employment scale.",
            "  - **Median Home Value (default 15%, lower is better):** ACS `B25077_001E` owner-occupied median home value (rewards affordability).",
            f"- **Why scores cluster tightly (Current IQR: {p25:.1f} to {p75:.1f}; Median: {p50:.1f}; Top 5%: {p95:.1f}+; Max: {s_max:.1f}):** "
            "Linear min-max scaling anchors 0 and 100 on extreme statewide outliers (such as Downtown Pittsburgh or major job-loss tracts). "
            "A score in the low-to-mid 40s represents a typical tract; scores above the 75th or 95th percentile represent meaningful standouts.",
            f"- **Missing / Suppressed ACS Home Values ({suppressed_n:,} tracts in this shortlist):** "
            "When Census suppresses `B25077_001E` (e.g., commercial/airport/campus tracts with few owner-occupied homes), the tract is not penalized; "
            "its weights are renormalized across the three job criteria, and tooltips disclose the job-based proxy estimate.",
            "",
            "## 2. Investment Rating & Federal Designation Definitions",
            "- **High Opportunity Hub:** Top 25% of PA high-wage job growth and > +10 net jobs, outside QCT/OZ distress zones.",
            "- **Distressed / High-Growth:** Federally designated QCT or Opportunity Zone with >= +20 net jobs (strong catalyst momentum).",
            "- **Distressed / Stagnant:** Federally designated QCT or Opportunity Zone with net job change between -10 and +19.",
            "- **High-Risk / Caution:** Federally designated QCT or Opportunity Zone with net job change between -29 and -11.",
            "- **Severely Disadvantaged:** Any census tract experiencing <= -30 net job loss over the 5-year window.",
            "- **HUD QCT (`is_qct`):** Qualified Census Tracts (>=50% low-income households or >=25% poverty), eligible for Low-Income Housing Tax Credit (LIHTC) basis boosts.",
            "- **Federal Opportunity Zone (`is_oz`):** Economically distressed tracts eligible for federal capital-gains tax deferral on long-term investments.",
            "",
            "## 3. Data Sources & Vintages",
            f"- **Employment (Jobs & High-Wage):** {lodes_v}",
            f"- **Tract Boundaries:** {tiger_v}",
            f"- **Housing Values:** {acs_v}",
            f"- **Distressed Designations:** {qct_v} and {oz_v}",
            "",
            "## 4. Top Counties in This Shortlist",
        ]
    )

    if not county_df.empty:
        lines.append(
            "| Rank | County | Archetype | Tracts | Net Job Growth | High-Wage Growth | QCT | OZ | Top Tract |"
        )
        lines.append("| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |")
        for _, row in county_df.head(15).iterrows():
            lines.append(
                f"| {int(row['county_rank'])} | {row['county_name']} | {row['county_archetype']} | "
                f"{int(row['shortlisted_tracts']):,} | {int(row['net_job_growth']):+,d} | "
                f"{int(row['net_high_wage_growth']):+,d} | {int(row['qct_tracts']):,} | "
                f"{int(row['oz_tracts']):,} | {row['top_tract_name']} |"
            )

    return "\n".join(lines) + "\n"


def export_shortlist_decision_pack_zip(
    df: pd.DataFrame,
    *,
    active_filters_summary: str | None = None,
    data_vintages: Mapping[str, str] | None = None,
    shortlist_df: pd.DataFrame | None = None,
    county_df: pd.DataFrame | None = None,
) -> bytes:
    """Build a zero-dependency ZIP bundle containing UTF-8-BOM CSVs and a Markdown companion guide."""
    if shortlist_df is None:
        shortlist_df = build_shortlist_dataframe(df, ascii_clean=True)
    if county_df is None:
        county_df = build_county_summary_dataframe(df, shortlist_df=shortlist_df)

    buf = io.BytesIO()
    tract_csv_bytes = export_shortlist_csv(df, shortlist_df=shortlist_df).encode("utf-8-sig")
    county_csv_bytes = export_county_summary_csv(
        df, shortlist_df=shortlist_df, county_df=county_df
    ).encode("utf-8-sig")
    guide_md_bytes = build_score_and_data_guide_markdown(
        df,
        active_filters_summary=active_filters_summary,
        data_vintages=data_vintages,
        shortlist_df=shortlist_df,
        county_df=county_df,
    ).encode("utf-8")

    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("pa_screened_tract_shortlist_clean.csv", tract_csv_bytes)
        zf.writestr("pa_county_action_summary.csv", county_csv_bytes)
        zf.writestr("READ_ME_SCORE_AND_DATA_GUIDE.md", guide_md_bytes)
    return buf.getvalue()


def export_shortlist_decision_pack_xlsx(
    df: pd.DataFrame,
    *,
    active_filters_summary: str | None = None,
    data_vintages: Mapping[str, str] | None = None,
    shortlist_df: pd.DataFrame | None = None,
    county_df: pd.DataFrame | None = None,
) -> bytes:
    """Build a polished 4-tab Excel Decision Pack (.xlsx) for human-centered decision-making."""
    if not OPENPYXL_AVAILABLE:
        raise ImportError(
            "openpyxl is required to generate Excel (.xlsx) Decision Packs. "
            "Install openpyxl or use export_shortlist_decision_pack_zip()."
        )

    if shortlist_df is None:
        shortlist_df = build_shortlist_dataframe(df, ascii_clean=True)
    if county_df is None:
        county_df = build_county_summary_dataframe(df, shortlist_df=shortlist_df)

    scores = (
        shortlist_df["suitability_score"].dropna()
        if not shortlist_df.empty
        else pd.Series(dtype=float)
    )
    p25 = float(scores.quantile(0.25)) if not scores.empty else 0.0
    p50 = float(scores.quantile(0.50)) if not scores.empty else 0.0
    p75 = float(scores.quantile(0.75)) if not scores.empty else 0.0
    p95 = float(scores.quantile(0.95)) if not scores.empty else 0.0

    tracts_enriched = shortlist_df.copy()
    if not tracts_enriched.empty:
        tracts_enriched["Rating_Tier"] = tracts_enriched["Investment_Rating"].map(
            extract_rating_tier
        )
        tracts_enriched["Score_Band"] = tracts_enriched["suitability_score"].map(
            lambda s: classify_score_band(s, p50=p50, p75=p75, p95=p95)
        )
    else:
        tracts_enriched["Rating_Tier"] = pd.Series(dtype=object)
        tracts_enriched["Score_Band"] = pd.Series(dtype=object)

    wb = openpyxl.Workbook()

    navy_fill = PatternFill("solid", fgColor="1B365D")
    teal_fill = PatternFill("solid", fgColor="0F5E59")
    subhdr_fill = PatternFill("solid", fgColor="E8EEF5")
    zebra_fill = PatternFill("solid", fgColor="F7F9FC")
    kpi_fill = PatternFill("solid", fgColor="F0F6F5")
    callout_fill = PatternFill("solid", fgColor="FFF8EB")

    thin_side = Side(style="thin", color="D0D7DE")
    med_navy = Side(style="medium", color="1B365D")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    total_border = Border(top=med_navy, bottom=med_navy, left=thin_side, right=thin_side)

    title_font = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
    section_font = Font(name="Calibri", size=11, bold=True, color="1B365D")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1F2937")
    bold_font = Font(name="Calibri", size=10, bold=True, color="1F2937")
    muted_font = Font(name="Calibri", size=9, italic=True, color="4B5563")
    kpi_val_font = Font(name="Calibri", size=14, bold=True, color="0F5E59")

    align_hdr_center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    align_right = Alignment(horizontal="right", vertical="center")
    align_left = Alignment(horizontal="left", vertical="center")
    align_left_wrap = Alignment(horizontal="left", vertical="center", wrap_text=True)
    align_center = Alignment(horizontal="center", vertical="center")
    align_guide_body = Alignment(horizontal="left", vertical="top", wrap_text=True)

    # =========================================================
    # Sheet 1: Executive_Overview
    # =========================================================
    ws_ov = wb.active
    ws_ov.title = "Executive_Overview"
    ws_ov.views.sheetView[0].showGridLines = True

    ws_ov.merge_cells("A1:H1")
    ws_ov["A1"] = "Pennsylvania Economic & Infrastructure Shortlist - Decision Pack"
    ws_ov["A1"].font = title_font
    ws_ov["A1"].fill = navy_fill
    ws_ov["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_ov.row_dimensions[1].height = 30

    generated_ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    filter_note = (
        clean_export_text(active_filters_summary)
        if active_filters_summary
        else "Current Screened Shortlist"
    )
    ws_ov.merge_cells("A2:H2")
    ws_ov["A2"] = f"Generated {generated_ts} | Scope: {filter_note}"
    ws_ov["A2"].font = muted_font
    ws_ov["A2"].fill = subhdr_fill
    ws_ov["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_ov.row_dimensions[2].height = 20

    county_last_row = max(2, len(county_df) + 1)
    tract_last_row = max(2, len(tracts_enriched) + 1)
    kpi_specs = [
        (
            "A4:B4",
            "A5:B5",
            "Shortlisted Tracts",
            f"=COUNTA(Screened_Tracts!E2:E{tract_last_row})",
            "#,##0",
        ),
        (
            "C4:D4",
            "C5:D5",
            "Counties Represented",
            f"=COUNTA(County_Action_Summary!C2:C{county_last_row})",
            "#,##0",
        ),
        (
            "E4:F4",
            "E5:F5",
            "Net Job Change (Shortlist)",
            f"=SUM(Screened_Tracts!J2:J{tract_last_row})",
            "+#,##0;-#,##0;0",
        ),
        (
            "G4:H4",
            "G5:H5",
            "High-Wage Job Change",
            f"=SUM(Screened_Tracts!K2:K{tract_last_row})",
            "+#,##0;-#,##0;0",
        ),
    ]
    ws_ov.row_dimensions[4].height = 18
    ws_ov.row_dimensions[5].height = 26
    for lbl_rng, val_rng, label, formula, num_fmt in kpi_specs:
        ws_ov.merge_cells(lbl_rng)
        ws_ov.merge_cells(val_rng)
        top_left_lbl = lbl_rng.split(":")[0]
        top_left_val = val_rng.split(":")[0]
        ws_ov[top_left_lbl] = label
        ws_ov[top_left_lbl].font = bold_font
        ws_ov[top_left_lbl].fill = subhdr_fill
        ws_ov[top_left_lbl].alignment = Alignment(horizontal="center", vertical="center")
        ws_ov[top_left_val] = formula if not tracts_enriched.empty else 0
        ws_ov[top_left_val].font = kpi_val_font
        ws_ov[top_left_val].fill = kpi_fill
        ws_ov[top_left_val].number_format = num_fmt
        ws_ov[top_left_val].alignment = Alignment(horizontal="center", vertical="center")

    ws_ov["A7"] = "How to Use This Decision Pack"
    ws_ov["A7"].font = section_font
    guide_steps = [
        (
            "1. Start with County_Action_Summary",
            "Compare counties by archetype (Anchor Metro Hub, High-Growth Expansion, Distressed Turnaround, Mixed Transition, or Stable Community) and review the recommended strategy for each.",
        ),
        (
            "2. Drill into Screened_Tracts",
            "Filter by County, Score_Band, Investment Tier, or federal QCT / Opportunity Zone eligibility. GEOID and County FIPS are stored as text so leading zeros are never lost.",
        ),
        (
            "3. Interpret Scores Accurately",
            f"In this shortlist, typical tracts cluster between {p25:.1f} and {p75:.1f} (median {p50:.1f}); scores >= {p95:.1f} represent the top 5% standouts. Open Score_&_Data_Guide for exact formulas.",
        ),
        (
            "4. Verify Before Grant/Capital Commitments",
            "ACS suppressed tracts (blank Median Home Value) are renormalized across job metrics rather than penalized. Always pair this screening pack with local parcel and zoning due diligence.",
        ),
    ]
    row_cursor = 8
    for step_title, step_desc in guide_steps:
        ws_ov.merge_cells(f"A{row_cursor}:B{row_cursor}")
        ws_ov.merge_cells(f"C{row_cursor}:H{row_cursor}")
        ws_ov[f"A{row_cursor}"] = step_title
        ws_ov[f"A{row_cursor}"].font = bold_font
        ws_ov[f"A{row_cursor}"].fill = callout_fill
        ws_ov[f"A{row_cursor}"].alignment = Alignment(
            horizontal="left", vertical="center", wrap_text=True
        )
        ws_ov[f"C{row_cursor}"] = step_desc
        ws_ov[f"C{row_cursor}"].font = body_font
        ws_ov[f"C{row_cursor}"].fill = callout_fill
        ws_ov[f"C{row_cursor}"].alignment = Alignment(
            horizontal="left", vertical="center", wrap_text=True
        )
        ws_ov.row_dimensions[row_cursor].height = 28
        row_cursor += 1

    arch_start_row = row_cursor + 1
    ws_ov[f"A{arch_start_row}"] = "County Archetype Breakdown"
    ws_ov[f"A{arch_start_row}"].font = section_font
    arch_hdr_row = arch_start_row + 1
    arch_headers = [
        "County Archetype",
        "Counties",
        "Shortlisted Tracts",
        "Net Job Growth",
        "High-Wage Growth",
        "Primary Strategy Focus",
    ]
    for c_idx, h in enumerate(arch_headers, start=1):
        cell = ws_ov.cell(row=arch_hdr_row, column=c_idx, value=h)
        cell.font = hdr_font
        cell.fill = teal_fill
        cell.alignment = Alignment(
            horizontal="center" if c_idx in (2, 3, 4, 5) else "left", vertical="center"
        )
        cell.border = cell_border
    ws_ov.merge_cells(f"F{arch_hdr_row}:H{arch_hdr_row}")

    r = arch_hdr_row + 1
    if not county_df.empty:
        arch_grp = (
            county_df.groupby("county_archetype", as_index=False)
            .agg(
                counties=("county_name", "count"),
                tracts=("shortlisted_tracts", "sum"),
                net_jg=("net_job_growth", "sum"),
                net_hw=("net_high_wage_growth", "sum"),
                strategy=("recommended_strategy", "first"),
            )
            .sort_values("tracts", ascending=False)
        )
        for _, arow in arch_grp.iterrows():
            ws_ov.merge_cells(f"F{r}:H{r}")
            vals = [
                arow["county_archetype"],
                int(arow["counties"]),
                int(arow["tracts"]),
                int(arow["net_jg"]),
                int(arow["net_hw"]),
                arow["strategy"],
            ]
            for c_idx, v in enumerate(vals, start=1):
                cell = ws_ov.cell(row=r, column=c_idx, value=v)
                cell.font = bold_font if c_idx == 1 else body_font
                cell.border = cell_border
                if c_idx in (2, 3):
                    cell.number_format = "#,##0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif c_idx in (4, 5):
                    cell.number_format = "+#,##0;-#,##0;0"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            ws_ov.row_dimensions[r].height = 30
            r += 1

    top10_title_row = r + 1
    ws_ov[f"A{top10_title_row}"] = "Top 10 Counties by Shortlisted Tracts"
    ws_ov[f"A{top10_title_row}"].font = section_font
    top10_hdr_row = top10_title_row + 1
    for c_idx, h in enumerate(
        ["County", "Tracts", "Net High-Wage Growth", "Net Total Job Growth"], start=1
    ):
        cell = ws_ov.cell(row=top10_hdr_row, column=c_idx, value=h)
        cell.font = hdr_font
        cell.fill = navy_fill
        cell.border = cell_border
        cell.alignment = Alignment(horizontal="center" if c_idx > 1 else "left", vertical="center")

    top10 = county_df.head(10)
    t_row = top10_hdr_row + 1
    for _, crow in top10.iterrows():
        ws_ov.cell(row=t_row, column=1, value=crow["county_name"]).font = body_font
        ws_ov.cell(
            row=t_row, column=2, value=int(crow["shortlisted_tracts"])
        ).number_format = "#,##0"
        ws_ov.cell(
            row=t_row, column=3, value=int(crow["net_high_wage_growth"])
        ).number_format = "+#,##0;-#,##0;0"
        ws_ov.cell(
            row=t_row, column=4, value=int(crow["net_job_growth"])
        ).number_format = "+#,##0;-#,##0;0"
        for c_idx in range(1, 5):
            ws_ov.cell(row=t_row, column=c_idx).border = cell_border
        t_row += 1

    if len(top10) > 0:
        chart = BarChart()
        chart.type = "bar"
        chart.style = 10
        chart.title = "Top 10 Counties: High-Wage vs. Total Job Growth"
        chart.y_axis.title = "County"
        chart.x_axis.title = "Net 5-Year Job Change"
        data_ref = Reference(ws_ov, min_col=3, max_col=4, min_row=top10_hdr_row, max_row=t_row - 1)
        cats_ref = Reference(ws_ov, min_col=1, min_row=top10_hdr_row + 1, max_row=t_row - 1)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.width = 16
        chart.height = 10
        ws_ov.add_chart(chart, f"E{top10_hdr_row}")

    for col_idx, width in enumerate([28, 13, 18, 18, 18, 18, 18, 18], start=1):
        ws_ov.column_dimensions[get_column_letter(col_idx)].width = width

    # =========================================================
    # Sheet 2: County_Action_Summary
    # =========================================================
    ws_cty = wb.create_sheet("County_Action_Summary")
    ws_cty.freeze_panes = "A2"

    county_headers = [
        ("county_rank", "Rank", "0", 7),
        ("COUNTYFP", "County FIPS", "@", 12),
        ("county_name", "County", "@", 22),
        ("county_archetype", "County Archetype", "@", 28),
        ("recommended_strategy", "Recommended Action Strategy", "@", 48),
        ("shortlisted_tracts", "Shortlisted Tracts", "#,##0", 14),
        ("avg_suitability_score", "Avg Score", "0.0", 11),
        ("max_suitability_score", "Max Score", "0.0", 11),
        ("total_baseline_jobs", "Baseline Jobs", "#,##0", 15),
        ("net_job_growth", "Net Job Growth", "+#,##0;-#,##0;0", 15),
        ("net_high_wage_growth", "High-Wage Growth", "+#,##0;-#,##0;0", 16),
        ("median_acs_home_value", "Median Home Value", "$#,##0", 18),
        ("acs_suppressed_tracts", "ACS Suppressed", "#,##0", 14),
        ("qct_tracts", "HUD QCT", "#,##0", 10),
        ("oz_tracts", "Federal OZ", "#,##0", 11),
        ("high_opp_tracts", "High Opp", "#,##0", 11),
        ("high_risk_tracts", "High Risk", "#,##0", 11),
        ("top_tract_name", "Top-Ranked Tract", "@", 34),
        ("top_tract_geoid", "Top Tract GEOID", "@", 15),
    ]

    for c_idx, (_, hdr_label, _, col_w) in enumerate(county_headers, start=1):
        cell = ws_cty.cell(row=1, column=c_idx, value=hdr_label)
        cell.font = hdr_font
        cell.fill = navy_fill
        cell.alignment = align_hdr_center
        cell.border = cell_border
        ws_cty.column_dimensions[get_column_letter(c_idx)].width = col_w
    ws_cty.row_dimensions[1].height = 28

    county_col_keys = [col_key for col_key, _, _, _ in county_headers]
    county_col_specs = [
        (
            c_idx,
            bold_font if col_key in ("county_name", "county_archetype") else body_font,
            col_key in ("COUNTYFP", "top_tract_geoid"),
            num_fmt if num_fmt != "@" else None,
            (
                align_right
                if num_fmt != "@"
                else (align_left_wrap if col_key == "recommended_strategy" else align_left)
            ),
        )
        for c_idx, (col_key, _, num_fmt, _) in enumerate(county_headers, start=1)
    ]

    for r_idx, row_vals in enumerate(
        county_df[county_col_keys].itertuples(index=False, name=None), start=2
    ):
        fill = zebra_fill if r_idx % 2 == 1 else None
        for raw_v, (c_idx, font, is_str_id, num_fmt, alignment) in zip(
            row_vals, county_col_specs, strict=True
        ):
            if raw_v is None or (isinstance(raw_v, float) and math.isnan(raw_v)):
                val = None
            elif type(raw_v) not in (str, int, float, bool) and pd.isna(raw_v):
                val = None
            elif is_str_id:
                val = str(raw_v)
            else:
                val = raw_v
            cell = ws_cty.cell(row=r_idx, column=c_idx, value=val)
            cell.font = font
            cell.border = cell_border
            if fill is not None:
                cell.fill = fill
            if num_fmt is not None:
                cell.number_format = num_fmt
            cell.alignment = alignment
        ws_cty.row_dimensions[r_idx].height = 30

    if not county_df.empty:
        tot_r = len(county_df) + 2
        ws_cty.cell(row=tot_r, column=3, value="Statewide Shortlist Total / Avg").font = bold_font
        sum_cols = {6, 9, 10, 11, 13, 14, 15, 16, 17}
        avg_cols = {7, 12}
        max_cols = {8}
        for c_idx in range(1, len(county_headers) + 1):
            cell = ws_cty.cell(row=tot_r, column=c_idx)
            col_ltr = get_column_letter(c_idx)
            if c_idx in sum_cols:
                cell.value = f"=SUM({col_ltr}2:{col_ltr}{tot_r - 1})"
                cell.number_format = county_headers[c_idx - 1][2]
            elif c_idx in avg_cols:
                cell.value = f"=AVERAGE({col_ltr}2:{col_ltr}{tot_r - 1})"
                cell.number_format = county_headers[c_idx - 1][2]
            elif c_idx in max_cols:
                cell.value = f"=MAX({col_ltr}2:{col_ltr}{tot_r - 1})"
                cell.number_format = county_headers[c_idx - 1][2]
            cell.font = bold_font
            cell.fill = subhdr_fill
            cell.border = total_border
        ws_cty.auto_filter.ref = f"A1:{get_column_letter(len(county_headers))}{tot_r - 1}"
        ws_cty.conditional_formatting.add(
            f"J2:K{tot_r - 1}",
            CellIsRule(operator="lessThan", formula=["0"], font=Font(color="9B1C1C", bold=True)),
        )
        ws_cty.conditional_formatting.add(
            f"J2:K{tot_r - 1}",
            CellIsRule(operator="greaterThan", formula=["0"], font=Font(color="0F5E59", bold=True)),
        )

    # =========================================================
    # Sheet 3: Screened_Tracts
    # =========================================================
    ws_tr = wb.create_sheet("Screened_Tracts")
    ws_tr.freeze_panes = "A2"

    tract_headers = [
        ("suitability_rank", "Rank", "0", 7),
        ("suitability_score", "Suitability Score", "0.0", 14),
        ("Score_Band", "Score Band", "@", 24),
        ("Rating_Tier", "Investment Tier", "@", 24),
        ("GEOID", "GEOID", "@", 14),
        ("tract_display_name", "Census Tract & County", "@", 34),
        ("county_name", "County", "@", 20),
        ("COUNTYFP", "County FIPS", "@", 11),
        ("baseline_jobs", "Baseline Jobs", "#,##0", 14),
        ("job_growth", "Total Job Growth", "+#,##0;-#,##0;0", 15),
        ("high_wage_growth", "High-Wage Growth", "+#,##0;-#,##0;0", 16),
        ("median_home_value", "Median Home Value (ACS)", "$#,##0", 20),
        ("home_value_display", "Home Value Source Note", "@", 38),
        ("is_qct", "HUD QCT", "@", 10),
        ("is_oz", "Federal OZ", "@", 11),
        ("is_high_opp", "High Opp", "@", 10),
        ("is_high_risk", "High Risk", "@", 10),
        ("Investment_Rating", "Full Investment Rating", "@", 52),
    ]

    for c_idx, (_, hdr_label, _, col_w) in enumerate(tract_headers, start=1):
        cell = ws_tr.cell(row=1, column=c_idx, value=hdr_label)
        cell.font = hdr_font
        cell.fill = teal_fill
        cell.alignment = align_hdr_center
        cell.border = cell_border
        ws_tr.column_dimensions[get_column_letter(c_idx)].width = col_w
    ws_tr.row_dimensions[1].height = 26

    tract_col_keys = [col_key for col_key, _, _, _ in tract_headers]
    tract_col_specs = [
        (
            c_idx,
            col_key in OVERLAY_FLAG_COLUMNS,
            col_key in ("GEOID", "COUNTYFP"),
            num_fmt if num_fmt != "@" else None,
            (
                align_right
                if num_fmt != "@"
                else (align_center if col_key in OVERLAY_FLAG_COLUMNS else align_left)
            ),
        )
        for c_idx, (col_key, _, num_fmt, _) in enumerate(tract_headers, start=1)
    ]

    for r_idx, row_vals in enumerate(
        tracts_enriched[tract_col_keys].itertuples(index=False, name=None), start=2
    ):
        fill = zebra_fill if r_idx % 2 == 1 else None
        for raw_v, (c_idx, is_overlay_flag, is_str_id, num_fmt, alignment) in zip(
            row_vals, tract_col_specs, strict=True
        ):
            if is_overlay_flag:
                val = "Yes" if bool(raw_v) else "No"
            elif raw_v is None or (isinstance(raw_v, float) and math.isnan(raw_v)):
                val = None
            elif type(raw_v) not in (str, int, float, bool) and pd.isna(raw_v):
                val = None
            elif is_str_id:
                val = str(raw_v)
            else:
                val = raw_v
            cell = ws_tr.cell(row=r_idx, column=c_idx, value=val)
            cell.font = body_font
            cell.border = cell_border
            if fill is not None:
                cell.fill = fill
            if num_fmt is not None:
                cell.number_format = num_fmt
            cell.alignment = alignment

    if not tracts_enriched.empty:
        last_tr = len(tracts_enriched) + 1
        ws_tr.auto_filter.ref = f"A1:{get_column_letter(len(tract_headers))}{last_tr}"
        ws_tr.conditional_formatting.add(
            f"B2:B{last_tr}",
            ColorScaleRule(
                start_type="percentile",
                start_value=10,
                start_color="FDE8E8",
                mid_type="percentile",
                mid_value=50,
                mid_color="FFFBEB",
                end_type="percentile",
                end_value=95,
                end_color="D1FAE5",
            ),
        )

    # =========================================================
    # Sheet 4: Score_&_Data_Guide
    # =========================================================
    ws_gd = wb.create_sheet("Score_&_Data_Guide")
    ws_gd.merge_cells("A1:D1")
    ws_gd["A1"] = "Data Sources, Suitability Score Formula & Rating Dictionary"
    ws_gd["A1"].font = title_font
    ws_gd["A1"].fill = navy_fill
    ws_gd["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_gd.row_dimensions[1].height = 28

    vintages = dict(data_vintages or {})
    guide_rows = [
        ("SECTION", "Topic / Field", "Plain-English Meaning", "Method / Eligibility Rule"),
        (
            "Score Math",
            "Suitability Score (0-100)",
            "Weighted composite ranking across 4 metrics.",
            "Default weights: 35% High-Wage Job Growth (+), 30% Total Job Growth (+), 20% Baseline Jobs (+), 15% Median Home Value (- affordability).",
        ),
        (
            "Score Math",
            "Why Scores Cluster Around 40-45",
            f"Current shortlist median is {p50:.1f} (IQR {p25:.1f}-{p75:.1f}; Top 5% >= {p95:.1f}).",
            "Linear min-max scaling anchors 0 and 100 on statewide extreme outliers. Always compare a tract against the Score_Band column rather than assuming 50 is average.",
        ),
        (
            "Score Math",
            "ACS Suppressed Home Values",
            "Commercial/campus/low-owner tracts have blank median_home_value.",
            "Missing ACS values are NOT treated as $0; weights automatically renormalize across the 3 job metrics. Tooltips show the job-based modeled proxy.",
        ),
        (
            "Rating Tier",
            "High Opportunity Hub",
            "Strong high-wage expansion outside federal distress zones.",
            "Top 25% of PA high-wage job growth AND > +10 net jobs AND not QCT/OZ.",
        ),
        (
            "Rating Tier",
            "Distressed / High-Growth",
            "Federally distressed tract showing strong turnaround momentum.",
            "HUD QCT or Federal OZ AND >= +20 net jobs.",
        ),
        (
            "Rating Tier",
            "Distressed / Stagnant",
            "Federally distressed tract holding roughly flat.",
            "HUD QCT or Federal OZ AND net job change between -10 and +19.",
        ),
        (
            "Rating Tier",
            "High-Risk / Caution",
            "Federally distressed tract actively losing jobs.",
            "HUD QCT or Federal OZ AND net job change between -29 and -11.",
        ),
        (
            "Rating Tier",
            "Severely Disadvantaged",
            "Significant 5-year employment contraction.",
            "Net job change <= -30 (regardless of QCT/OZ status).",
        ),
        (
            "Designation",
            "HUD QCT (is_qct)",
            "Low-Income Qualified Census Tract.",
            "HUD designation (>=50% low-income households or >=25% poverty); unlocks LIHTC 30% eligible basis boost.",
        ),
        (
            "Designation",
            "Federal Opportunity Zone (is_oz)",
            "Tax-advantaged capital-gains investment tract.",
            "Exact 11-digit PA GEOID match against HUD/Treasury 2018 Opportunity Zone designations (300 PA tracts).",
        ),
        (
            "Data Source",
            "Census LEHD LODES8",
            "Workplace jobs (C000) & jobs >$40k/yr (CE03).",
            vintages.get(
                "lodes8", "2019-2024 PA LODES8 WAC aggregated via block-to-tract crosswalk."
            ),
        ),
        (
            "Data Source",
            "Census ACS 5-Year",
            "Owner-occupied median home value (B25077_001E).",
            vintages.get(
                "acs_b25077",
                "2020-2024 (2024 ACS 5-Year); negative sentinel codes converted to blank/NaN.",
            ),
        ),
        (
            "Data Source",
            "Census TIGER/Line",
            "Official Pennsylvania census tract polygons & GEOIDs.",
            vintages.get("tiger_tracts", "2026 TIGER/Line PA tracts (simplified to 0.001 deg)."),
        ),
        (
            "Data Source",
            "HUD QCT & Opportunity Zones",
            "Federal distress & tax-incentive boundary overlays.",
            f"{vintages.get('hud_qct', 'HUD QCT')} | {vintages.get('opportunity_zones', 'Federal OZ')}",
        ),
    ]

    for r_idx, row_tuple in enumerate(guide_rows, start=3):
        is_hdr = r_idx == 3
        for c_idx, text_val in enumerate(row_tuple, start=1):
            cell = ws_gd.cell(row=r_idx, column=c_idx, value=text_val)
            cell.border = cell_border
            if is_hdr:
                cell.font = hdr_font
                cell.fill = teal_fill
                cell.alignment = align_left
            else:
                cell.font = bold_font if c_idx in (1, 2) else body_font
                if r_idx % 2 == 0:
                    cell.fill = zebra_fill
                cell.alignment = align_guide_body
        ws_gd.row_dimensions[r_idx].height = 24 if is_hdr else 34

    for col_idx, width in enumerate([16, 28, 42, 60], start=1):
        ws_gd.column_dimensions[get_column_letter(col_idx)].width = width

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


def export_io_scenario_xlsx(
    records: Sequence[Mapping[str, Any]],
    *,
    tract_display_names: Mapping[str, str] | None = None,
    data_provenance: Mapping[str, str] | None = None,
    selected_region: str = "Statewide View",
    scope: str = "active",
) -> bytes:
    """Build a 4-tab Excel Decision Pack (.xlsx) for stylized Input-Output (I-O) simulation scenarios."""
    if not OPENPYXL_AVAILABLE:
        raise ImportError("openpyxl is required to generate I-O Scenario Excel (.xlsx) workbooks.")

    name_map = dict(tract_display_names or {})
    prov = dict(data_provenance or {})
    rec_list = [dict(r) for r in (records or ())]

    wb = openpyxl.Workbook()

    navy_fill = PatternFill("solid", fgColor="1B365D")
    teal_fill = PatternFill("solid", fgColor="0F5E59")
    subhdr_fill = PatternFill("solid", fgColor="E8EEF5")
    zebra_fill = PatternFill("solid", fgColor="F7F9FC")
    kpi_fill = PatternFill("solid", fgColor="F0F6F5")

    thin_side = Side(style="thin", color="D0D7DE")
    med_navy = Side(style="medium", color="1B365D")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
    total_border = Border(top=med_navy, bottom=med_navy, left=thin_side, right=thin_side)

    title_font = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
    section_font = Font(name="Calibri", size=11, bold=True, color="1B365D")
    hdr_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1F2937")
    bold_font = Font(name="Calibri", size=10, bold=True, color="1F2937")
    muted_font = Font(name="Calibri", size=9, italic=True, color="4B5563")
    kpi_val_font = Font(name="Calibri", size=14, bold=True, color="0F5E59")

    # =========================================================
    # Sheet 1: Scenario_Overview
    # =========================================================
    ws_ov = wb.active
    ws_ov.title = "Scenario_Overview"
    ws_ov.views.sheetView[0].showGridLines = True

    ws_ov.merge_cells("A1:H1")
    ws_ov["A1"] = "Pennsylvania Economic Impact Simulation - I-O Scenario Workbook"
    ws_ov["A1"].font = title_font
    ws_ov["A1"].fill = navy_fill
    ws_ov["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_ov.row_dimensions[1].height = 30

    generated_ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    scope_desc = "All Simulated Tracts" if scope == "all" else "Active Tract"
    ws_ov.merge_cells("A2:H2")
    ws_ov["A2"] = (
        f"Generated {generated_ts} | Region: {clean_export_text(selected_region)} | "
        f"Scope: {scope_desc} ({len(rec_list)} tract(s))"
    )
    ws_ov["A2"].font = muted_font
    ws_ov["A2"].fill = subhdr_fill
    ws_ov["A2"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_ov.row_dimensions[2].height = 20

    last_io_row = max(2, len(rec_list) + 1)
    kpi_specs = [
        (
            "A4:B4",
            "A5:B5",
            "Total Capital Investment ($M)",
            f"=SUM(Tract_IO_Impacts!F2:F{last_io_row})",
            '$#,##0.0"M"',
        ),
        (
            "C4:D4",
            "C5:D5",
            "Total Stabilized Jobs",
            f"=SUM(Tract_IO_Impacts!M2:M{last_io_row})",
            "+#,##0;-#,##0;0",
        ),
        (
            "E4:F4",
            "E5:F5",
            "Total Labor Income ($)",
            f"=SUM(Tract_IO_Impacts!P2:P{last_io_row})",
            "$#,##0",
        ),
        (
            "G4:H4",
            "G5:H5",
            "Total 4-Tier Annual Tax ($)",
            f"=SUM(Fiscal_4Tier_Breakdown!N2:N{last_io_row})",
            "$#,##0",
        ),
    ]
    ws_ov.row_dimensions[4].height = 18
    ws_ov.row_dimensions[5].height = 26
    for lbl_rng, val_rng, label, formula, num_fmt in kpi_specs:
        ws_ov.merge_cells(lbl_rng)
        ws_ov.merge_cells(val_rng)
        tl_lbl = lbl_rng.split(":")[0]
        tl_val = val_rng.split(":")[0]
        ws_ov[tl_lbl] = label
        ws_ov[tl_lbl].font = bold_font
        ws_ov[tl_lbl].fill = subhdr_fill
        ws_ov[tl_lbl].alignment = Alignment(horizontal="center", vertical="center")
        ws_ov[tl_val] = formula if rec_list else 0
        ws_ov[tl_val].font = kpi_val_font
        ws_ov[tl_val].fill = kpi_fill
        ws_ov[tl_val].number_format = num_fmt
        ws_ov[tl_val].alignment = Alignment(horizontal="center", vertical="center")

    ws_ov["A7"] = "Simulated Tracts & Deployed Anchor Packages"
    ws_ov["A7"].font = section_font
    ov_headers = [
        "Census Tract",
        "GEOID",
        "Deployed Anchors",
        "CapEx ($M)",
        "Direct Jobs",
        "Spillover & Multiplier Jobs",
        "TOD Synergy",
        "Build Horizon (Yrs)",
    ]
    for c_idx, h in enumerate(ov_headers, start=1):
        cell = ws_ov.cell(row=8, column=c_idx, value=h)
        cell.font = hdr_font
        cell.fill = teal_fill
        cell.alignment = Alignment(
            horizontal="center" if c_idx >= 4 else "left", vertical="center", wrap_text=True
        )
        cell.border = cell_border
    ws_ov.row_dimensions[8].height = 24

    r_ov = 9
    for rec in rec_list:
        geoid = str(rec.get("geoid", "")).strip()
        t_name = clean_export_text(name_map.get(geoid, f"Census Tract {geoid}"))
        anchors_str = (
            clean_export_text("; ".join(str(a) for a in (rec.get("deployed_anchors") or [])))
            or "None (Baseline Only)"
        )
        direct_j = float(rec.get("direct_jobs") or 0)
        tot_stab = float(rec.get("total_stabilized_jobs") or 0)
        mult_halo_j = max(0.0, tot_stab - direct_j)
        row_vals = [
            t_name,
            geoid,
            anchors_str,
            float(rec.get("capex_millions") or 0.0),
            round(direct_j),
            round(mult_halo_j),
            "Yes (1.25x)" if rec.get("tod_synergy_active") else "No (1.00x)",
            int(rec.get("max_build_years") or 1),
        ]
        for c_idx, val in enumerate(row_vals, start=1):
            cell = ws_ov.cell(row=r_ov, column=c_idx, value=val)
            cell.font = bold_font if c_idx == 1 else body_font
            cell.border = cell_border
            if c_idx == 4:
                cell.number_format = "$#,##0.0"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif c_idx in (5, 6, 8):
                cell.number_format = "#,##0"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif c_idx == 7:
                cell.alignment = Alignment(horizontal="center", vertical="center")
            else:
                cell.alignment = Alignment(
                    horizontal="left", vertical="center", wrap_text=(c_idx == 3)
                )
        ws_ov.row_dimensions[r_ov].height = 28
        r_ov += 1

    if rec_list:
        chart = BarChart()
        chart.type = "bar"
        chart.grouping = "stacked"
        chart.overlap = 100
        chart.style = 10
        chart.title = "Projected Permanent Jobs by Tract (Direct vs. Multiplier & Halo)"
        chart.x_axis.title = "Permanent Jobs"
        data_ref = Reference(ws_ov, min_col=5, max_col=6, min_row=8, max_row=r_ov - 1)
        cats_ref = Reference(ws_ov, min_col=1, min_row=9, max_row=r_ov - 1)
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats_ref)
        chart.width = 18
        chart.height = 9
        ws_ov.add_chart(chart, f"A{r_ov + 1}")

    for col_idx, width in enumerate([30, 14, 42, 13, 13, 20, 13, 16], start=1):
        ws_ov.column_dimensions[get_column_letter(col_idx)].width = width

    # =========================================================
    # Sheet 2: Tract_IO_Impacts
    # =========================================================
    ws_io = wb.create_sheet("Tract_IO_Impacts")
    ws_io.freeze_panes = "A2"

    io_headers = [
        ("GEOID", "@", 14),
        ("Census Tract", "@", 32),
        ("Region", "@", 16),
        ("Deployed Anchors", "@", 38),
        ("Topology / Halo (mi)", "@", 22),
        ("CapEx ($M)", "$#,##0.0", 13),
        ("Construction Jobs", "#,##0", 16),
        ("Direct Jobs", "#,##0", 13),
        ("Local Indirect", "#,##0", 14),
        ("Local Induced", "#,##0", 14),
        ("Local Retail", "#,##0", 13),
        ("Regional Halo Jobs", "#,##0", 17),
        ("Total Stabilized Jobs", "#,##0", 18),
        ("Baseline Home Value", "$#,##0", 18),
        ("Projected Home Value", "$#,##0", 18),
        ("Total Labor Income ($)", "$#,##0", 20),
        ("Total Value Added / GDP ($)", "$#,##0", 22),
        ("Total Economic Output ($)", "$#,##0", 22),
        ("Local Jobs Low (0.8x)", "#,##0", 17),
        ("Local Jobs High (1.2x)", "#,##0", 17),
    ]
    for c_idx, (hdr, _, w) in enumerate(io_headers, start=1):
        cell = ws_io.cell(row=1, column=c_idx, value=hdr)
        cell.font = hdr_font
        cell.fill = navy_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = cell_border
        ws_io.column_dimensions[get_column_letter(c_idx)].width = w
    ws_io.row_dimensions[1].height = 28

    for r_idx, rec in enumerate(rec_list, start=2):
        geoid = str(rec.get("geoid", "")).strip()
        t_name = clean_export_text(name_map.get(geoid, f"Census Tract {geoid}"))
        anchors_str = (
            clean_export_text("; ".join(str(a) for a in (rec.get("deployed_anchors") or [])))
            or "None"
        )
        topo_str = f"{clean_export_text(rec.get('topology_zone_type', ''))} ({rec.get('halo_radius_miles', 0)} mi)"
        vals = [
            geoid,
            t_name,
            clean_export_text(rec.get("region", selected_region)),
            anchors_str,
            topo_str,
            float(rec.get("capex_millions") or 0.0),
            round(float(rec.get("construction_jobs") or 0)),
            round(float(rec.get("direct_jobs") or 0)),
            round(float(rec.get("local_indirect_jobs") or 0)),
            round(float(rec.get("local_induced_jobs") or 0)),
            round(float(rec.get("local_retail_jobs") or 0)),
            round(float(rec.get("halo_total_jobs") or 0)),
            round(float(rec.get("total_stabilized_jobs") or 0)),
            None
            if pd.isna(rec.get("baseline_home_value"))
            else float(rec.get("baseline_home_value")),
            None
            if pd.isna(rec.get("projected_home_value"))
            else float(rec.get("projected_home_value")),
            float(rec.get("total_labor_income") or 0.0),
            float(rec.get("total_value_added") or 0.0),
            float(rec.get("total_economic_output") or 0.0),
            round(float(rec.get("sensitivity_local_jobs_low") or 0)),
            round(float(rec.get("sensitivity_local_jobs_high") or 0)),
        ]
        fill = zebra_fill if r_idx % 2 == 1 else None
        for c_idx, v in enumerate(vals, start=1):
            cell = ws_io.cell(row=r_idx, column=c_idx, value=v)
            cell.font = body_font
            cell.border = cell_border
            if fill is not None:
                cell.fill = fill
            num_fmt = io_headers[c_idx - 1][1]
            if num_fmt != "@":
                cell.number_format = num_fmt
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(
                    horizontal="left", vertical="center", wrap_text=(c_idx == 4)
                )
        ws_io.row_dimensions[r_idx].height = 28

    if rec_list:
        tot_r = len(rec_list) + 2
        ws_io.cell(row=tot_r, column=2, value="Scenario Portfolio Total / Avg").font = bold_font
        sum_cols = {6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 18, 19, 20}
        avg_cols = {14, 15}
        for c_idx in range(1, len(io_headers) + 1):
            cell = ws_io.cell(row=tot_r, column=c_idx)
            col_ltr = get_column_letter(c_idx)
            if c_idx in sum_cols:
                cell.value = f"=SUM({col_ltr}2:{col_ltr}{tot_r - 1})"
                cell.number_format = io_headers[c_idx - 1][1]
            elif c_idx in avg_cols:
                cell.value = f"=AVERAGE({col_ltr}2:{col_ltr}{tot_r - 1})"
                cell.number_format = io_headers[c_idx - 1][1]
            cell.font = bold_font
            cell.fill = subhdr_fill
            cell.border = total_border
        ws_io.auto_filter.ref = f"A1:{get_column_letter(len(io_headers))}{tot_r - 1}"

    # =========================================================
    # Sheet 3: Fiscal_4Tier_Breakdown
    # =========================================================
    ws_fs = wb.create_sheet("Fiscal_4Tier_Breakdown")
    ws_fs.freeze_panes = "A2"

    fs_headers = [
        ("GEOID", "@", 14),
        ("Census Tract", "@", 32),
        ("Host Federal ($)", "$#,##0", 16),
        ("Host State ($)", "$#,##0", 15),
        ("Host County ($)", "$#,##0", 15),
        ("Host Municipal ($)", "$#,##0", 17),
        ("Host Total ($)", "$#,##0", 16),
        ("Halo Federal ($)", "$#,##0", 16),
        ("Halo State ($)", "$#,##0", 15),
        ("Halo County ($)", "$#,##0", 15),
        ("Halo Municipal ($)", "$#,##0", 17),
        ("Halo Total ($)", "$#,##0", 16),
        ("Combined Municipal ($)", "$#,##0", 19),
        ("Combined 4-Tier Total ($)", "$#,##0", 21),
    ]
    for c_idx, (hdr, _, w) in enumerate(fs_headers, start=1):
        cell = ws_fs.cell(row=1, column=c_idx, value=hdr)
        cell.font = hdr_font
        cell.fill = teal_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = cell_border
        ws_fs.column_dimensions[get_column_letter(c_idx)].width = w
    ws_fs.row_dimensions[1].height = 28

    for r_idx, rec in enumerate(rec_list, start=2):
        geoid = str(rec.get("geoid", "")).strip()
        t_name = clean_export_text(name_map.get(geoid, f"Census Tract {geoid}"))
        vals = [
            geoid,
            t_name,
            float(rec.get("host_tax_federal") or 0.0),
            float(rec.get("host_tax_state") or 0.0),
            float(rec.get("host_tax_county") or 0.0),
            float(rec.get("host_tax_municipal") or rec.get("host_tax_lift") or 0.0),
            f"=SUM(C{r_idx}:F{r_idx})",
            float(rec.get("halo_tax_federal") or 0.0),
            float(rec.get("halo_tax_state") or 0.0),
            float(rec.get("halo_tax_county") or 0.0),
            float(rec.get("halo_tax_municipal") or rec.get("halo_tax_lift") or 0.0),
            f"=SUM(H{r_idx}:K{r_idx})",
            f"=F{r_idx}+K{r_idx}",
            f"=G{r_idx}+L{r_idx}",
        ]
        fill = zebra_fill if r_idx % 2 == 1 else None
        for c_idx, v in enumerate(vals, start=1):
            cell = ws_fs.cell(row=r_idx, column=c_idx, value=v)
            cell.font = bold_font if c_idx in (7, 12, 14) else body_font
            cell.border = cell_border
            if fill is not None:
                cell.fill = fill
            num_fmt = fs_headers[c_idx - 1][1]
            if num_fmt != "@":
                cell.number_format = num_fmt
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
        ws_fs.row_dimensions[r_idx].height = 24

    if rec_list:
        tot_r = len(rec_list) + 2
        ws_fs.cell(row=tot_r, column=2, value="Combined 4-Tier Fiscal Total").font = bold_font
        for c_idx in range(1, len(fs_headers) + 1):
            cell = ws_fs.cell(row=tot_r, column=c_idx)
            if c_idx >= 3:
                col_ltr = get_column_letter(c_idx)
                cell.value = f"=SUM({col_ltr}2:{col_ltr}{tot_r - 1})"
                cell.number_format = fs_headers[c_idx - 1][1]
            cell.font = bold_font
            cell.fill = subhdr_fill
            cell.border = total_border
        ws_fs.auto_filter.ref = f"A1:{get_column_letter(len(fs_headers))}{tot_r - 1}"

    # =========================================================
    # Sheet 4: Model_Assumptions_&_Guide
    # =========================================================
    ws_gd = wb.create_sheet("Model_Assumptions_&_Guide")
    ws_gd.merge_cells("A1:C1")
    ws_gd["A1"] = "Stylized Input-Output (I-O) Model Assumptions & Data Provenance"
    ws_gd["A1"].font = title_font
    ws_gd["A1"].fill = navy_fill
    ws_gd["A1"].alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws_gd.row_dimensions[1].height = 28

    guide_rows = [
        ("Topic", "Rule / Parameter", "Plain-English Explanation"),
        (
            "Model Type",
            "Stylized Heuristic I-O Matrix (29 Profiles)",
            "Directional planning estimates calibrated to PA BEA/RIMS-II accounting identities (Labor Income <= Value Added / GDP <= Economic Output), not live IMPLAN/REMI API runs.",
        ),
        (
            "TOD Synergy",
            "1.25x Multiplier",
            "Activated when a commercial/institutional anchor (Hospital, Campus, Hub) is paired with a transit/corridor anchor (Transit, BRT, Complete Streets, Freight).",
        ),
        (
            "Local vs. Halo Split",
            "Default 40% Host / 60% Regional Halo",
            "Indirect (supplier), Induced (worker spending), and Retail jobs split between the host tract and neighboring halo tracts unless calibrated via override sliders.",
        ),
        (
            "Halo Fiscal & Housing",
            "Default 35% of Host Factor",
            "Neighboring halo tracts capture 35% of host municipal tax and housing appreciation factors across the dynamic urban/suburban/rural trade-area radius.",
        ),
        (
            "Sensitivity Band",
            "0.8x (Low) / 1.0x (Base) / 1.2x (High)",
            "Stress-tests secondary multipliers by +/-20% to bracket plausible planning outcomes.",
        ),
        (
            "Employment Data",
            prov.get("lodes_years", "Census LEHD LODES8"),
            "Workplace job counts (C000) and high-wage jobs >$40k/yr (CE03) aggregated to PA Census tracts.",
        ),
        (
            "Housing Data",
            f"ACS {prov.get('acs_year', '5-Year')} ({prov.get('acs_status', 'B25077_001E')})",
            "Owner-occupied median home value; suppressed tracts use the explicitly disclosed job-based modeled proxy.",
        ),
        (
            "Geography",
            f"Census TIGER/Line ({prov.get('tiger_year', 'PA Tracts')})",
            "Official Pennsylvania 11-digit GEOID tract polygons.",
        ),
    ]
    for r_idx, row_tuple in enumerate(guide_rows, start=3):
        is_hdr = r_idx == 3
        for c_idx, val in enumerate(row_tuple, start=1):
            cell = ws_gd.cell(row=r_idx, column=c_idx, value=clean_export_text(val))
            cell.border = cell_border
            if is_hdr:
                cell.font = hdr_font
                cell.fill = teal_fill
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.font = bold_font if c_idx == 1 else body_font
                if r_idx % 2 == 0:
                    cell.fill = zebra_fill
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        ws_gd.row_dimensions[r_idx].height = 24 if is_hdr else 34

    for col_idx, width in enumerate([22, 34, 72], start=1):
        ws_gd.column_dimensions[get_column_letter(col_idx)].width = width

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
