#!/usr/bin/env python3
"""Companion CLI tool to transform any PA Economic Gap shortlisted tract CSV into
human-focused, Excel-safe county & tract deliverables:
  1. <stem>_decision_pack.xlsx  (4-tab Excel workbook with Executive Overview,
                                 County Action Summary, Screened Tracts & Score Guide)
  2. <stem>_county_summary.csv  (UTF-8-BOM ASCII-clean county action rollup)
  3. <stem>_clean_tracts.csv    (UTF-8-BOM ASCII-clean tract shortlist — zero mojibake)
  4. <stem>_companion_brief.md  (Plain-English Markdown county & score explainer brief)

Usage:
    python scripts/summarize_county_shortlist.py pa_screened_tract_shortlist.csv
    python scripts/summarize_county_shortlist.py pa_screened_tract_shortlist.csv --out-dir ./reports
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow running from repo root or scripts/ directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from tract_screener import (  # noqa: E402
    OPENPYXL_AVAILABLE,
    build_county_summary_dataframe,
    build_score_and_data_guide_markdown,
    export_county_summary_csv,
    export_shortlist_csv,
    export_shortlist_decision_pack_xlsx,
)


def process_shortlist_csv(
    input_csv: Path,
    out_dir: Path | None = None,
    scope_label: str | None = None,
) -> dict[str, Path]:
    """Read a shortlisted tract CSV and write clean CSVs, Markdown brief, and Excel Decision Pack."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    target_dir = out_dir or input_csv.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = input_csv.stem

    df = pd.read_csv(input_csv, dtype={"GEOID": str, "COUNTYFP": str})
    county_df = build_county_summary_dataframe(df)
    filter_summary = scope_label or (
        f"Source: {input_csv.name} | {len(df):,} tracts across {len(county_df):,} PA counties"
    )

    outputs: dict[str, Path] = {}

    clean_tracts_path = target_dir / f"{stem}_clean_tracts.csv"
    clean_tracts_path.write_bytes(export_shortlist_csv(df).encode("utf-8-sig"))
    outputs["clean_tracts_csv"] = clean_tracts_path

    county_csv_path = target_dir / f"{stem}_county_summary.csv"
    county_csv_path.write_bytes(export_county_summary_csv(df).encode("utf-8-sig"))
    outputs["county_summary_csv"] = county_csv_path

    brief_md_path = target_dir / f"{stem}_companion_brief.md"
    brief_md_path.write_text(
        build_score_and_data_guide_markdown(df, active_filters_summary=filter_summary),
        encoding="utf-8",
    )
    outputs["companion_brief_md"] = brief_md_path

    if OPENPYXL_AVAILABLE:
        xlsx_path = target_dir / f"{stem}_decision_pack.xlsx"
        xlsx_bytes = export_shortlist_decision_pack_xlsx(
            df, active_filters_summary=filter_summary
        )
        xlsx_path.write_bytes(xlsx_bytes)
        outputs["decision_pack_xlsx"] = xlsx_path

    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build human-focused PA County & Tract Decision Pack from a shortlist CSV."
    )
    parser.add_argument("input_csv", type=Path, help="Path to downloaded shortlist CSV.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory (defaults to input CSV's directory).",
    )
    parser.add_argument(
        "--scope",
        type=str,
        default=None,
        help="Optional human-readable description of the filters used to create the shortlist.",
    )
    args = parser.parse_args(argv)
    outputs = process_shortlist_csv(args.input_csv, out_dir=args.out_dir, scope_label=args.scope)
    print("Generated companion deliverables:")
    for label, path in outputs.items():
        print(f"  - {label:20s}: {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
