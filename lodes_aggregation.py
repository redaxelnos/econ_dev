from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

DEFAULT_WAC_COLUMNS: tuple[str, ...] = ("C000", "CE03")

EARNINGS_TIER_COLUMNS: tuple[str, ...] = ("CE01", "CE02", "CE03")
WORKER_AGE_COLUMNS: tuple[str, ...] = ("CA01", "CA02", "CA03")
EDUCATION_COLUMNS: tuple[str, ...] = ("CD01", "CD02", "CD03", "CD04")
NAICS_SECTOR_COLUMNS: tuple[str, ...] = tuple(f"CNS{i:02d}" for i in range(1, 21))

EXPANDED_WAC_COLUMNS: tuple[str, ...] = (
    "C000",
    *EARNINGS_TIER_COLUMNS,
    *WORKER_AGE_COLUMNS,
    *EDUCATION_COLUMNS,
    *NAICS_SECTOR_COLUMNS,
)

EXPANDED_PROFILE_COLUMNS: tuple[str, ...] = (
    *EARNINGS_TIER_COLUMNS,
    *WORKER_AGE_COLUMNS,
    *EDUCATION_COLUMNS,
    *NAICS_SECTOR_COLUMNS,
)

NAICS_SECTOR_LABELS: dict[str, str] = {
    "CNS01": "Agriculture, Forestry, Fishing & Hunting (NAICS 11)",
    "CNS02": "Mining, Quarrying & Oil/Gas Extraction (NAICS 21)",
    "CNS03": "Utilities (NAICS 22)",
    "CNS04": "Construction (NAICS 23)",
    "CNS05": "Manufacturing (NAICS 31-33)",
    "CNS06": "Wholesale Trade (NAICS 42)",
    "CNS07": "Retail Trade (NAICS 44-45)",
    "CNS08": "Transportation & Warehousing (NAICS 48-49)",
    "CNS09": "Information (NAICS 51)",
    "CNS10": "Finance & Insurance (NAICS 52)",
    "CNS11": "Real Estate & Rental/Leasing (NAICS 53)",
    "CNS12": "Professional, Scientific & Technical Services (NAICS 54)",
    "CNS13": "Management of Companies & Enterprises (NAICS 55)",
    "CNS14": "Admin., Support & Waste Management (NAICS 56)",
    "CNS15": "Educational Services (NAICS 61)",
    "CNS16": "Health Care & Social Assistance (NAICS 62)",
    "CNS17": "Arts, Entertainment & Recreation (NAICS 71)",
    "CNS18": "Accommodation & Food Services (NAICS 72)",
    "CNS19": "Other Services (except Public Admin.) (NAICS 81)",
    "CNS20": "Public Administration (NAICS 92)",
}

EARNINGS_TIER_LABELS: dict[str, str] = {
    "CE01": "$1,250/month or less",
    "CE02": "$1,251 to $3,333/month",
    "CE03": "More than $3,333/month",
}

WORKER_AGE_LABELS: dict[str, str] = {
    "CA01": "Age 29 or younger",
    "CA02": "Age 30 to 54",
    "CA03": "Age 55 or older",
}

EDUCATION_LABELS: dict[str, str] = {
    "CD01": "Less than high school",
    "CD02": "High school or equivalent",
    "CD03": "Some college or Associate degree",
    "CD04": "Bachelor's degree or advanced degree",
}

ACS_ESTIMATE_UNAVAILABLE_LABEL = "Unavailable (ACS estimate suppressed or not loaded)"


def build_xwalk_map(xwalk: pd.DataFrame) -> pd.Series:
    """Build a deduplicated block-to-tract lookup Series from a LODES crosswalk DataFrame."""
    return xwalk.drop_duplicates("tabblk2020").set_index("tabblk2020")["trct"]


def aggregate_wac_chunks(
    chunks,
    xwalk_map: pd.Series,
    value_columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Aggregate chunked LODES WAC job counts by census tract using a pre-indexed crosswalk.

    Args:
        chunks: Iterable of WAC DataFrame chunks containing ``w_geocode`` and numeric columns.
        xwalk_map: Pre-indexed Series mapping ``tabblk2020`` block geocodes to ``trct`` tract IDs.
        value_columns: Optional sequence of numeric WAC column names to aggregate. Defaults to
            ``("C000", "CE03")`` for backward compatibility.
    """
    cols = (
        list(DEFAULT_WAC_COLUMNS)
        if value_columns is None
        else list(dict.fromkeys(str(col) for col in value_columns))
    )
    if not cols:
        return pd.DataFrame(columns=["trct"])

    parts: list[pd.DataFrame] = []
    for chunk in chunks:
        if chunk.empty:
            continue
        trct = chunk["w_geocode"].map(xwalk_map)
        present_cols = [col for col in cols if col in chunk.columns]
        if present_cols:
            grouped = chunk.groupby(trct, sort=False, dropna=True)[present_cols].sum()
        else:
            valid_trcts = pd.Index(trct.dropna().unique(), name="trct")
            grouped = pd.DataFrame(0, index=valid_trcts, columns=cols)
        if not grouped.empty:
            if len(present_cols) != len(cols):
                grouped = grouped.reindex(columns=cols, fill_value=0)
            parts.append(grouped)

    if not parts:
        return pd.DataFrame(columns=["trct", *cols])

    result = pd.concat(parts).groupby(level=0).sum().reindex(columns=cols, fill_value=0)
    result.index.name = "trct"
    return result.reset_index()


def _safe_numeric(value: Any) -> float | None:
    """Convert a scalar value to a finite float, or return None if missing/non-numeric."""
    if value is None or pd.isna(value):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(num):
        return None
    return num


def _has_any_columns(row_data: Mapping[str, Any] | pd.Series, cols: Sequence[str]) -> bool:
    if isinstance(row_data, pd.Series):
        keys = set(row_data.index)
    else:
        keys = set(row_data.keys())
    return any(col in keys and pd.notna(row_data[col]) for col in cols)


def build_tract_industry_workforce_profile(
    row_data: Mapping[str, Any] | pd.Series,
    lodes_start_year: str,
    lodes_end_year: str,
    acs_year: str,
    top_n_sectors: int = 5,
) -> dict[str, Any]:
    """Build structured Industry & Workforce Profile data for the Tract Inspector.

    Never invents synthetic proxy values for suppressed ACS income/population estimates and
    handles zero-job tracts and older snapshots lacking expanded LODES8 columns cleanly.
    """
    income_raw = _safe_numeric(
        row_data.get("median_household_income")
        if hasattr(row_data, "get")
        else row_data["median_household_income"]
        if "median_household_income" in row_data
        else None
    )
    if income_raw is None:
        income_raw = _safe_numeric(
            row_data.get("acs_median_household_income") if hasattr(row_data, "get") else None
        )
    has_income = income_raw is not None and income_raw > 0
    income_display = f"${round(income_raw):,}" if has_income else ACS_ESTIMATE_UNAVAILABLE_LABEL

    pop_raw = _safe_numeric(
        row_data.get("total_population")
        if hasattr(row_data, "get")
        else row_data["total_population"]
        if "total_population" in row_data
        else None
    )
    if pop_raw is None:
        pop_raw = _safe_numeric(
            row_data.get("acs_total_population") if hasattr(row_data, "get") else None
        )
    has_population = pop_raw is not None and pop_raw >= 0
    population_display = f"{round(pop_raw):,}" if has_population else ACS_ESTIMATE_UNAVAILABLE_LABEL

    baseline_jobs_raw = _safe_numeric(
        row_data.get("baseline_jobs") if hasattr(row_data, "get") else None
    )
    baseline_jobs = round(baseline_jobs_raw) if baseline_jobs_raw is not None else 0

    has_naics_cols = _has_any_columns(row_data, NAICS_SECTOR_COLUMNS)
    has_earnings_cols = _has_any_columns(row_data, EARNINGS_TIER_COLUMNS)
    has_education_cols = _has_any_columns(row_data, EDUCATION_COLUMNS)

    # Top NAICS sectors
    sector_rows: list[dict[str, Any]] = []
    if has_naics_cols:
        sector_counts: list[tuple[str, int, int | None]] = []
        sector_sum = 0
        for code in NAICS_SECTOR_COLUMNS:
            val = _safe_numeric(row_data.get(code) if hasattr(row_data, "get") else None)
            jobs = max(0, round(val)) if val is not None else 0
            sector_sum += jobs
            change_key = f"{code}_change"
            change_val = _safe_numeric(
                row_data.get(change_key) if hasattr(row_data, "get") else None
            )
            change_int = round(change_val) if change_val is not None else None
            if jobs > 0:
                sector_counts.append((code, jobs, change_int))

        denom = baseline_jobs if baseline_jobs > 0 else sector_sum
        sector_counts.sort(key=lambda item: (-item[1], item[0]))
        for code, jobs, change_int in sector_counts[:top_n_sectors]:
            share_pct = (jobs / denom * 100.0) if denom > 0 else 0.0
            change_display = f"{change_int:+d}" if change_int is not None else "N/A"
            sector_rows.append(
                {
                    "code": code,
                    "sector": NAICS_SECTOR_LABELS[code],
                    "jobs": jobs,
                    "share_pct": round(share_pct, 1),
                    "change_5yr": change_int,
                    "change_display": change_display,
                }
            )

    # Earnings tiers
    earnings_rows: list[dict[str, Any]] = []
    if has_earnings_cols:
        raw_earnings = []
        for code in EARNINGS_TIER_COLUMNS:
            val = _safe_numeric(row_data.get(code) if hasattr(row_data, "get") else None)
            raw_earnings.append((code, max(0, round(val)) if val is not None else 0))
        earnings_total = sum(count for _, count in raw_earnings)
        if earnings_total > 0:
            for code, count in raw_earnings:
                earnings_rows.append(
                    {
                        "code": code,
                        "tier": EARNINGS_TIER_LABELS[code],
                        "jobs": count,
                        "share_pct": round(count / earnings_total * 100.0, 1),
                    }
                )

    # Worker education attainment (LODES8 workers age 30+)
    education_rows: list[dict[str, Any]] = []
    if has_education_cols:
        raw_edu = []
        for code in EDUCATION_COLUMNS:
            val = _safe_numeric(row_data.get(code) if hasattr(row_data, "get") else None)
            raw_edu.append((code, max(0, round(val)) if val is not None else 0))
        edu_total = sum(count for _, count in raw_edu)
        if edu_total > 0:
            for code, count in raw_edu:
                education_rows.append(
                    {
                        "code": code,
                        "level": EDUCATION_LABELS[code],
                        "jobs": count,
                        "share_pct": round(count / edu_total * 100.0, 1),
                    }
                )

    return {
        "lodes_vintage": f"Census LODES8 ({lodes_start_year}-{lodes_end_year})",
        "acs_vintage": f"Census ACS {acs_year} 5-Year",
        "baseline_jobs": baseline_jobs,
        "has_naics_data": has_naics_cols,
        "has_earnings_data": has_earnings_cols,
        "has_education_data": has_education_cols,
        "median_household_income": income_raw if has_income else None,
        "median_household_income_display": income_display,
        "total_population": pop_raw if has_population else None,
        "total_population_display": population_display,
        "top_sectors": sector_rows,
        "earnings_tiers": earnings_rows,
        "education_mix": education_rows,
    }


def _row_get(row: Mapping[str, Any] | pd.Series, key: str) -> Any:
    if hasattr(row, "get"):
        return row.get(key)
    return row[key] if key in row else None


def _compute_population_weighted_mean(
    value_pop_pairs: Sequence[tuple[float, float | None]],
) -> tuple[float | None, int]:
    """Compute a population-weighted average across verified positive observations.

    When positive population weights are available for at least one verified observation,
    weights each value by its tract population and returns (weighted_mean, included_count).
    If no verified observation has positive population, falls back to an unweighted mean
    across all verified positive observations without fabricating suppressed rows.
    """
    if not value_pop_pairs:
        return None, 0

    weighted_pairs = [(val, pop) for val, pop in value_pop_pairs if pop is not None and pop > 0]
    if weighted_pairs:
        total_weight = sum(pop for _, pop in weighted_pairs)
        weighted_sum = sum(val * pop for val, pop in weighted_pairs)
        return weighted_sum / total_weight, len(weighted_pairs)

    unweighted_mean = sum(val for val, _ in value_pop_pairs) / len(value_pop_pairs)
    return unweighted_mean, len(value_pop_pairs)


def build_catchment_industry_workforce_profile(
    rows_df: pd.DataFrame | Sequence[Mapping[str, Any] | pd.Series],
    lodes_start_year: str,
    lodes_end_year: str,
    acs_year: str,
    top_n_sectors: int = 5,
    scope_label: str = "Trade-Area Ring",
    radius_miles: int | None = None,
) -> dict[str, Any]:
    """Aggregate LODES8 and ACS demographics across multiple intersecting catchment tracts.

    Sums ``baseline_jobs``, ``job_growth``, ``total_population``, ``CNS01``-``CNS20``,
    ``CE01``-``CE03``, and ``CD01``-``CD04``. Computes population-weighted
    ``median_household_income`` and ``baseline_home_value`` strictly across tracts with
    verified positive ACS values, never fabricating values for suppressed ACS rows.
    """
    if isinstance(rows_df, pd.DataFrame):
        rows: list[Mapping[str, Any] | pd.Series] = [row for _, row in rows_df.iterrows()]
    else:
        rows = list(rows_df)

    tract_count = len(rows)
    lodes_vintage = f"Census LODES8 ({lodes_start_year}-{lodes_end_year})"
    acs_vintage = f"Census ACS {acs_year} 5-Year"

    if tract_count == 0:
        return {
            "lodes_vintage": lodes_vintage,
            "acs_vintage": acs_vintage,
            "baseline_jobs": 0,
            "job_growth": 0,
            "has_naics_data": False,
            "has_earnings_data": False,
            "has_education_data": False,
            "median_household_income": None,
            "median_household_income_display": ACS_ESTIMATE_UNAVAILABLE_LABEL,
            "total_population": None,
            "total_population_display": ACS_ESTIMATE_UNAVAILABLE_LABEL,
            "baseline_home_value": None,
            "baseline_home_value_display": ACS_ESTIMATE_UNAVAILABLE_LABEL,
            "top_sectors": [],
            "earnings_tiers": [],
            "education_mix": [],
            "is_catchment": True,
            "scope_label": scope_label,
            "radius_miles": radius_miles,
            "tract_count": 0,
            "verified_income_tracts": 0,
            "excluded_income_tracts": 0,
            "verified_population_tracts": 0,
            "excluded_population_tracts": 0,
            "verified_home_value_tracts": 0,
            "excluded_home_value_tracts": 0,
        }

    baseline_jobs_total = 0.0
    job_growth_total = 0.0
    pop_total = 0.0
    verified_pop_tracts = 0

    income_pairs: list[tuple[float, float | None]] = []
    home_value_pairs: list[tuple[float, float | None]] = []

    has_naics_cols = any(_has_any_columns(row, NAICS_SECTOR_COLUMNS) for row in rows)
    has_earnings_cols = any(_has_any_columns(row, EARNINGS_TIER_COLUMNS) for row in rows)
    has_education_cols = any(_has_any_columns(row, EDUCATION_COLUMNS) for row in rows)

    naics_totals: dict[str, int] = dict.fromkeys(NAICS_SECTOR_COLUMNS, 0)
    naics_change_totals: dict[str, int] = dict.fromkeys(NAICS_SECTOR_COLUMNS, 0)
    naics_change_present: dict[str, bool] = dict.fromkeys(NAICS_SECTOR_COLUMNS, False)
    earnings_totals: dict[str, int] = dict.fromkeys(EARNINGS_TIER_COLUMNS, 0)
    education_totals: dict[str, int] = dict.fromkeys(EDUCATION_COLUMNS, 0)

    for row in rows:
        bj = _safe_numeric(_row_get(row, "baseline_jobs"))
        if bj is not None:
            baseline_jobs_total += bj

        jg = _safe_numeric(_row_get(row, "job_growth"))
        if jg is not None:
            job_growth_total += jg

        pop_raw = _safe_numeric(_row_get(row, "total_population"))
        if pop_raw is None:
            pop_raw = _safe_numeric(_row_get(row, "acs_total_population"))
        valid_pop = pop_raw if (pop_raw is not None and pop_raw >= 0) else None
        if valid_pop is not None:
            pop_total += valid_pop
            verified_pop_tracts += 1

        inc_raw = _safe_numeric(_row_get(row, "median_household_income"))
        if inc_raw is None:
            inc_raw = _safe_numeric(_row_get(row, "acs_median_household_income"))
        if inc_raw is not None and inc_raw > 0:
            income_pairs.append((inc_raw, valid_pop))

        hv_verified_flag = _row_get(row, "home_value_is_verified")
        hv_is_allowed = True if hv_verified_flag is None else bool(hv_verified_flag)
        if hv_is_allowed:
            hv_raw = _safe_numeric(_row_get(row, "baseline_home_value"))
            if hv_raw is None:
                hv_raw = _safe_numeric(_row_get(row, "median_home_value"))
            if hv_raw is not None and hv_raw > 0:
                home_value_pairs.append((hv_raw, valid_pop))

        if has_naics_cols:
            for code in NAICS_SECTOR_COLUMNS:
                val = _safe_numeric(_row_get(row, code))
                if val is not None:
                    naics_totals[code] += max(0, round(val))
                chg = _safe_numeric(_row_get(row, f"{code}_change"))
                if chg is not None:
                    naics_change_totals[code] += round(chg)
                    naics_change_present[code] = True

        if has_earnings_cols:
            for code in EARNINGS_TIER_COLUMNS:
                val = _safe_numeric(_row_get(row, code))
                if val is not None:
                    earnings_totals[code] += max(0, round(val))

        if has_education_cols:
            for code in EDUCATION_COLUMNS:
                val = _safe_numeric(_row_get(row, code))
                if val is not None:
                    education_totals[code] += max(0, round(val))

    baseline_jobs = round(baseline_jobs_total)
    job_growth = round(job_growth_total)

    weighted_income, verified_income_tracts = _compute_population_weighted_mean(income_pairs)
    income_display = (
        f"${round(weighted_income):,}"
        if weighted_income is not None
        else ACS_ESTIMATE_UNAVAILABLE_LABEL
    )

    weighted_hv, verified_hv_tracts = _compute_population_weighted_mean(home_value_pairs)
    hv_display = (
        f"${round(weighted_hv):,}" if weighted_hv is not None else ACS_ESTIMATE_UNAVAILABLE_LABEL
    )

    has_population = verified_pop_tracts > 0
    population_display = (
        f"{round(pop_total):,}" if has_population else ACS_ESTIMATE_UNAVAILABLE_LABEL
    )

    sector_rows: list[dict[str, Any]] = []
    if has_naics_cols:
        sector_counts: list[tuple[str, int, int | None]] = []
        sector_sum = 0
        for code in NAICS_SECTOR_COLUMNS:
            jobs = naics_totals[code]
            sector_sum += jobs
            change_int = naics_change_totals[code] if naics_change_present[code] else None
            if jobs > 0:
                sector_counts.append((code, jobs, change_int))

        denom = baseline_jobs if baseline_jobs > 0 else sector_sum
        sector_counts.sort(key=lambda item: (-item[1], item[0]))
        for code, jobs, change_int in sector_counts[:top_n_sectors]:
            share_pct = (jobs / denom * 100.0) if denom > 0 else 0.0
            change_display = f"{change_int:+d}" if change_int is not None else "N/A"
            sector_rows.append(
                {
                    "code": code,
                    "sector": NAICS_SECTOR_LABELS[code],
                    "jobs": jobs,
                    "share_pct": round(share_pct, 1),
                    "change_5yr": change_int,
                    "change_display": change_display,
                }
            )

    earnings_rows: list[dict[str, Any]] = []
    if has_earnings_cols:
        earnings_total = sum(earnings_totals.values())
        if earnings_total > 0:
            for code in EARNINGS_TIER_COLUMNS:
                count = earnings_totals[code]
                earnings_rows.append(
                    {
                        "code": code,
                        "tier": EARNINGS_TIER_LABELS[code],
                        "jobs": count,
                        "share_pct": round(count / earnings_total * 100.0, 1),
                    }
                )

    education_rows: list[dict[str, Any]] = []
    if has_education_cols:
        edu_total = sum(education_totals.values())
        if edu_total > 0:
            for code in EDUCATION_COLUMNS:
                count = education_totals[code]
                education_rows.append(
                    {
                        "code": code,
                        "level": EDUCATION_LABELS[code],
                        "jobs": count,
                        "share_pct": round(count / edu_total * 100.0, 1),
                    }
                )

    return {
        "lodes_vintage": lodes_vintage,
        "acs_vintage": acs_vintage,
        "baseline_jobs": baseline_jobs,
        "job_growth": job_growth,
        "has_naics_data": has_naics_cols,
        "has_earnings_data": has_earnings_cols,
        "has_education_data": has_education_cols,
        "median_household_income": weighted_income,
        "median_household_income_display": income_display,
        "total_population": pop_total if has_population else None,
        "total_population_display": population_display,
        "baseline_home_value": weighted_hv,
        "baseline_home_value_display": hv_display,
        "top_sectors": sector_rows,
        "earnings_tiers": earnings_rows,
        "education_mix": education_rows,
        "is_catchment": True,
        "scope_label": scope_label,
        "radius_miles": radius_miles,
        "tract_count": tract_count,
        "verified_income_tracts": verified_income_tracts,
        "excluded_income_tracts": tract_count - verified_income_tracts,
        "verified_population_tracts": verified_pop_tracts,
        "excluded_population_tracts": tract_count - verified_pop_tracts,
        "verified_home_value_tracts": verified_hv_tracts,
        "excluded_home_value_tracts": tract_count - verified_hv_tracts,
    }
