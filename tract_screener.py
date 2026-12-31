"""Weighted multi-criteria census tract screening, overlay intersection,
suitability scoring, and sanitized CSV shortlist export for PA Economic Gap Analysis.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from simulation_utils import sanitize_dataframe_for_csv

CRITERION_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "job_growth",
        "label": "Total Job Growth",
        "default_weight": 30.0,
        "default_direction": "higher",
        "step": 10,
        "format": "signed_int",
    },
    {
        "key": "high_wage_growth",
        "label": "High-Wage Job Growth",
        "default_weight": 35.0,
        "default_direction": "higher",
        "step": 10,
        "format": "signed_int",
    },
    {
        "key": "baseline_jobs",
        "label": "Baseline Jobs",
        "default_weight": 20.0,
        "default_direction": "higher",
        "step": 25,
        "format": "int",
    },
    {
        "key": "median_home_value",
        "label": "Median Home Value ($)",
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


def extract_county_fp_series(df: pd.DataFrame) -> pd.Series:
    """Return a Series of 3-digit zero-padded county FIPS strings from COUNTYFP or GEOID."""
    if df.empty:
        return pd.Series(dtype=object, index=df.index)

    if "COUNTYFP" in df.columns:
        raw_cfp = df["COUNTYFP"]
        non_empty = raw_cfp.notna() & (raw_cfp.astype(str).str.strip() != "")
        from_col = raw_cfp.astype(str).str.strip().str.zfill(3)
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
        oz_tokens: set[str] = set()
        if not gdf_oz.empty:
            if "TRACT" in gdf_oz.columns:
                oz_tokens = {v for v in gdf_oz["TRACT"].dropna().astype(str).str.strip() if v}
            elif "GEOID" in gdf_oz.columns:
                oz_tokens = {v for v in gdf_oz["GEOID"].dropna().astype(str).str.strip() if v}
        is_oz = pd.Series(False, index=result.index, dtype=bool)
        if oz_tokens:
            oz_by_len: dict[int, set[str]] = {}
            for token in oz_tokens:
                oz_by_len.setdefault(len(token), set()).add(token)
            for length, tokens in oz_by_len.items():
                is_oz = is_oz | (
                    (geoid_s.str.len() >= length) & geoid_s.str.slice(-length).isin(tokens)
                )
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

    # Deterministic 1-based rank: highest score, then highest high_wage_growth, job_growth, then GEOID asc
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


def build_shortlist_dataframe(df: pd.DataFrame) -> pd.DataFrame:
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
    export_df["GEOID"] = df["GEOID"].astype(str) if "GEOID" in df.columns else ""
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
    export_df["home_value_display"] = (
        df["home_value_display"].astype(str) if "home_value_display" in df.columns else ""
    )
    for flag_col in OVERLAY_FLAG_COLUMNS:
        export_df[flag_col] = (
            df[flag_col].fillna(False).astype(bool) if flag_col in df.columns else False
        )
    export_df["Investment_Rating"] = (
        df["Investment_Rating"].astype(str) if "Investment_Rating" in df.columns else ""
    )
    return export_df


def export_shortlist_csv(df: pd.DataFrame) -> str:
    """Serialize the screened tract shortlist to a formula-injection-safe CSV string."""
    shortlist_df = build_shortlist_dataframe(df)
    sanitized = sanitize_dataframe_for_csv(shortlist_df)
    return sanitized.to_csv(index=False)
