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
