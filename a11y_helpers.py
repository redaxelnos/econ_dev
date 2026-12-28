"""Reusable visualization accessibility helpers for Streamlit applications.

Implements WCAG 2.2 SC 1.1.1 (G95, G74, G92, Situation F), SC 1.4.13 (SCR39),
and SC 4.1.2 (ARIA14, G108) patterns consistently across Streamlit apps.
"""

from __future__ import annotations

import html
import math
from typing import Any, Callable, Mapping, Sequence

import pandas as pd
import streamlit as st


def decorative_icon(emoji: str) -> str:
    """Wrap a decorative emoji so assistive technologies ignore it (WCAG 1.1.1 Situation F)."""
    return f'<span aria-hidden="true">{html.escape(emoji)}</span>'


def render_heading(
    text: str,
    level: int = 2,
    emoji: str | None = None,
    sidebar: bool = False,
) -> None:
    """Render a semantic HTML heading with an optional aria-hidden decorative emoji."""
    clamped_level = max(1, min(6, int(level)))
    escaped_text = html.escape(text)
    prefix = f"{decorative_icon(emoji)} " if emoji else ""
    markup = f'<h{clamped_level} class="a11y-heading a11y-h{clamped_level}">{prefix}{escaped_text}</h{clamped_level}>'
    target = st.sidebar if sidebar else st
    target.markdown(markup, unsafe_allow_html=True)


def get_a11y_css(theme: str = "dark") -> str:
    """Return CSS for accessible visualization summaries and semantic companion tables."""
    if theme == "light":
        return """
        <style>
            .a11y-heading { margin-top: 0.4rem; margin-bottom: 0.5rem; font-weight: 700; }
            .a11y-h1 { font-size: 2.1rem; }
            .a11y-h2 { font-size: 1.5rem; }
            .a11y-h3 { font-size: 1.25rem; }
            .a11y-h4 { font-size: 1.05rem; }
            .a11y-viz-summary {
                background-color: #f8f9fa;
                color: #1f2937;
                border-left: 4px solid #0d6efd;
                border-radius: 6px;
                padding: 12px 16px;
                margin: 10px 0 14px 0;
                font-size: 0.95rem;
                line-height: 1.5;
            }
            .a11y-viz-summary-title {
                font-weight: 700;
                margin-bottom: 4px;
                color: #111827;
            }
            .a11y-table-region {
                overflow-x: auto;
                max-height: 420px;
                border: 1px solid #d1d5db;
                border-radius: 6px;
                background-color: #ffffff;
                margin-bottom: 12px;
            }
            .a11y-table-region:focus {
                outline: 2px solid #0d6efd;
                outline-offset: 2px;
            }
            table.a11y-data-table {
                width: 100%;
                border-collapse: collapse;
                font-size: 0.88rem;
                color: #1f2937;
            }
            table.a11y-data-table caption {
                caption-side: top;
                text-align: left;
                font-weight: 700;
                padding: 10px 12px;
                color: #111827;
                background-color: #f3f4f6;
                border-bottom: 1px solid #d1d5db;
            }
            table.a11y-data-table th {
                position: sticky;
                top: 0;
                background-color: #f9fafb;
                color: #111827;
                text-align: left;
                padding: 8px 12px;
                border-bottom: 2px solid #d1d5db;
                font-weight: 600;
                white-space: nowrap;
            }
            table.a11y-data-table td {
                padding: 8px 12px;
                border-bottom: 1px solid #e5e7eb;
                vertical-align: top;
            }
            table.a11y-data-table tbody tr:nth-child(even) {
                background-color: #f9fafb;
            }
        </style>
        """

    return """
    <style>
        .a11y-heading { margin-top: 0.4rem; margin-bottom: 0.5rem; font-weight: 700; color: #f0f6fc; }
        .a11y-h1 { font-size: 2.1rem; }
        .a11y-h2 { font-size: 1.45rem; }
        .a11y-h3 { font-size: 1.2rem; }
        .a11y-h4 { font-size: 1.02rem; }
        .a11y-viz-summary {
            background-color: #161b22;
            color: #e6edf3;
            border: 1px solid #30363d;
            border-left: 4px solid #58a6ff;
            border-radius: 6px;
            padding: 12px 16px;
            margin: 10px 0 14px 0;
            font-size: 0.94rem;
            line-height: 1.5;
        }
        .a11y-viz-summary-title {
            font-weight: 700;
            margin-bottom: 4px;
            color: #58a6ff;
        }
        .a11y-table-region {
            overflow-x: auto;
            max-height: 420px;
            border: 1px solid #30363d;
            border-radius: 6px;
            background-color: #0d1117;
            margin-bottom: 12px;
        }
        .a11y-table-region:focus {
            outline: 2px solid #58a6ff;
            outline-offset: 2px;
        }
        table.a11y-data-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.87rem;
            color: #e6edf3;
        }
        table.a11y-data-table caption {
            caption-side: top;
            text-align: left;
            font-weight: 700;
            padding: 10px 12px;
            color: #f0f6fc;
            background-color: #161b22;
            border-bottom: 1px solid #30363d;
        }
        table.a11y-data-table th {
            position: sticky;
            top: 0;
            background-color: #161b22;
            color: #f0f6fc;
            text-align: left;
            padding: 8px 12px;
            border-bottom: 2px solid #30363d;
            font-weight: 600;
            white-space: nowrap;
        }
        table.a11y-data-table td {
            padding: 8px 12px;
            border-bottom: 1px solid #21262d;
            vertical-align: top;
        }
        table.a11y-data-table tbody tr:nth-child(even) {
            background-color: #161b22;
        }
    </style>
    """


def inject_a11y_styles(theme: str = "dark") -> None:
    """Inject accessible summary and table CSS into the Streamlit page."""
    st.markdown(get_a11y_css(theme=theme), unsafe_allow_html=True)


def build_summary_html(
    title: str,
    summary_text: str,
    region_label: str | None = None,
) -> str:
    """Build semantic HTML for a visualization text summary (WCAG 1.1.1 G95/G74)."""
    aria_label = html.escape(region_label or title)
    escaped_title = html.escape(title)
    escaped_summary = html.escape(summary_text)
    return (
        f'<section class="a11y-viz-summary" role="region" aria-label="{aria_label}" aria-live="polite">'
        f'<div class="a11y-viz-summary-title">{escaped_title}</div>'
        f"<p style='margin:0;'>{escaped_summary}</p>"
        f"</section>"
    )


def render_viz_summary(
    title: str,
    summary_text: str,
    region_label: str | None = None,
) -> None:
    """Render a dynamic plain-text summary directly beneath a visualization."""
    st.markdown(
        build_summary_html(title, summary_text, region_label=region_label), unsafe_allow_html=True
    )


def build_accessible_table_html(
    df: pd.DataFrame,
    caption: str,
    columns: Sequence[str] | None = None,
    column_labels: Mapping[str, str] | None = None,
    formatters: Mapping[str, Callable[[Any], str]] | None = None,
    empty_message: str = "No records match the current filters.",
    region_label: str | None = None,
) -> str:
    """Build a semantic HTML <table> with caption and <th scope='col'> headers (WCAG 1.1.1 G92)."""
    aria_label = html.escape(region_label or caption)
    escaped_caption = html.escape(caption)

    if df is None or df.empty:
        return (
            f'<div class="a11y-table-region" role="region" tabindex="0" aria-label="{aria_label}">'
            f'<table class="a11y-data-table">'
            f"<caption>{escaped_caption}</caption>"
            f"<tbody><tr><td>{html.escape(empty_message)}</td></tr></tbody>"
            f"</table></div>"
        )

    selected_cols = [c for c in (columns or list(df.columns)) if c in df.columns]
    labels = column_labels or {}
    fmt_map = formatters or {}

    header_cells = "".join(
        f'<th scope="col">{html.escape(str(labels.get(col, col)))}</th>' for col in selected_cols
    )

    body_rows = []
    for _, row in df[selected_cols].iterrows():
        cells = []
        for col in selected_cols:
            val = row[col]
            if col in fmt_map:
                formatted = fmt_map[col](val)
            elif pd.isna(val):
                formatted = "N/A"
            else:
                formatted = str(val)
            cells.append(f"<td>{html.escape(formatted)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    return (
        f'<div class="a11y-table-region" role="region" tabindex="0" aria-label="{aria_label}">'
        f'<table class="a11y-data-table">'
        f"<caption>{escaped_caption}</caption>"
        f"<thead><tr>{header_cells}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )


def render_accessible_table(
    df: pd.DataFrame,
    caption: str,
    columns: Sequence[str] | None = None,
    column_labels: Mapping[str, str] | None = None,
    formatters: Mapping[str, Callable[[Any], str]] | None = None,
    page_size: int = 15,
    key_prefix: str = "a11y_table",
    empty_message: str = "No records match the current filters.",
    region_label: str | None = None,
) -> None:
    """Render a paginated semantic HTML data table beneath a visualization."""
    total_rows = 0 if df is None else len(df)
    if total_rows == 0:
        st.markdown(
            build_accessible_table_html(
                df,
                caption=caption,
                columns=columns,
                column_labels=column_labels,
                formatters=formatters,
                empty_message=empty_message,
                region_label=region_label,
            ),
            unsafe_allow_html=True,
        )
        return

    total_pages = max(1, math.ceil(total_rows / page_size))
    page_num = 1
    if total_pages > 1:
        page_num = int(
            st.number_input(
                f"{caption} — Page (1 to {total_pages}, {total_rows:,} total rows)",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key=f"{key_prefix}_page",
            )
        )

    start_idx = (page_num - 1) * page_size
    end_idx = min(start_idx + page_size, total_rows)
    page_df = df.iloc[start_idx:end_idx]

    full_caption = f"{caption} (Showing rows {start_idx + 1}\u2013{end_idx} of {total_rows:,})"
    st.markdown(
        build_accessible_table_html(
            page_df,
            caption=full_caption,
            columns=columns,
            column_labels=column_labels,
            formatters=formatters,
            empty_message=empty_message,
            region_label=region_label or caption,
        ),
        unsafe_allow_html=True,
    )
