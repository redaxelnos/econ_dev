"""Shared Streamlit accessibility helpers for semantic headings, lists, and live regions.

Implements WCAG 2.2 SC 1.3.1 (Info and Relationships) and SC 4.1.3 (Status Messages)
using Techniques G115, G140, G141, C22, ARIA22, and ARIA19.
Also provides reusable visualization accessibility helpers implementing WCAG 2.2
SC 1.1.1 (G95, G74, G92, Situation F), SC 1.4.13 (SCR39), and SC 4.1.2 (ARIA14, G108).
"""

from __future__ import annotations

import html
import re
from typing import Iterable, Optional, Union

import streamlit as st

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•▪◦●‣⁃\-*]+)\s+")

_A11Y_CSS = """
<style>
    .a11y-heading {
        margin-top: 0.5rem;
        margin-bottom: 0.5rem;
        font-weight: 600;
        line-height: 1.3;
        color: inherit;
    }
    .a11y-h1 { font-size: 2.25rem; font-weight: 700; }
    .a11y-h2 { font-size: 1.75rem; font-weight: 600; }
    .a11y-h3 { font-size: 1.35rem; font-weight: 600; }
    .a11y-h4 { font-size: 1.125rem; font-weight: 600; }
    .a11y-h5 { font-size: 1.0rem; font-weight: 600; }
    .a11y-h6 { font-size: 0.9rem; font-weight: 600; }
    .a11y-h-compact {
        font-size: 0.95rem;
        font-weight: 700;
        margin-top: 0.65rem;
        margin-bottom: 0.25rem;
    }
    .a11y-sr-only {
        position: absolute !important;
        width: 1px !important;
        height: 1px !important;
        padding: 0 !important;
        margin: -1px !important;
        overflow: hidden !important;
        clip: rect(0, 0, 0, 0) !important;
        clip-path: inset(50%) !important;
        white-space: nowrap !important;
        border: 0 !important;
    }
</style>
"""


def inject_a11y_styles() -> None:
    """Inject CSS utility classes that decouple visual heading size from semantic level."""
    st.markdown(_A11Y_CSS, unsafe_allow_html=True)


def build_heading_html(
    text: str,
    level: int,
    visual_level: Optional[Union[int, str]] = None,
    extra_class: str = "",
) -> str:
    """Build an HTML heading tag with visual sizing decoupled from semantic level."""
    if not isinstance(level, int) or level < 1 or level > 6:
        raise ValueError(f"Heading level must be an integer between 1 and 6, got {level!r}")

    if visual_level is None:
        size_class = f"a11y-h{level}"
    elif isinstance(visual_level, int) and 1 <= visual_level <= 6:
        size_class = f"a11y-h{visual_level}"
    elif visual_level == "compact":
        size_class = "a11y-h-compact"
    else:
        raise ValueError(
            f"visual_level must be 1..6, 'compact', or None, got {visual_level!r}"
        )

    classes = ["a11y-heading", size_class]
    if extra_class:
        classes.append(extra_class.strip())
    class_attr = html.escape(" ".join(classes), quote=True)
    escaped_text = html.escape(str(text))
    return f'<h{level} class="{class_attr}">{escaped_text}</h{level}>'


def render_heading(
    text: str,
    level: int,
    visual_level: Optional[Union[int, str]] = None,
    container=None,
    extra_class: str = "",
) -> None:
    """Render a semantic HTML heading (<h1..h6>) with independent visual styling."""
    target = st if container is None else container
    target.markdown(
        build_heading_html(text, level=level, visual_level=visual_level, extra_class=extra_class),
        unsafe_allow_html=True,
    )


def strip_bullet_prefix(item: str) -> str:
    """Remove leading Unicode or ASCII bullet prefixes from a list item string."""
    return _BULLET_PREFIX_RE.sub("", str(item)).strip()


def format_markdown_list(
    items: Iterable[str],
    ordered: bool = False,
    intro: Optional[str] = None,
) -> str:
    """Format items as a native Markdown list so Streamlit emits semantic <ul>/<ol> and <li>."""
    cleaned = [strip_bullet_prefix(item) for item in items if str(item).strip()]
    if not cleaned:
        return intro or ""

    if ordered:
        lines = [f"{idx}. {item}" for idx, item in enumerate(cleaned, start=1)]
    else:
        lines = [f"- {item}" for item in cleaned]

    list_md = "\n".join(lines)
    if intro:
        return f"{intro}\n\n{list_md}"
    return list_md


def render_semantic_list(
    items: Iterable[str],
    ordered: bool = False,
    intro: Optional[str] = None,
    container=None,
) -> None:
    """Render a native Markdown list (<ul>/<ol>) in the given Streamlit container."""
    target = st if container is None else container
    markdown = format_markdown_list(items, ordered=ordered, intro=intro)
    if markdown:
        target.markdown(markdown)


def build_live_region_html(
    region_id: str,
    message: str = "",
    politeness: str = "polite",
    visually_hidden: bool = True,
) -> str:
    """Build accessible ARIA live-region markup (ARIA22 role=status / ARIA19 role=alert)."""
    if politeness not in {"polite", "assertive"}:
        raise ValueError(f"politeness must be 'polite' or 'assertive', got {politeness!r}")

    role = "alert" if politeness == "assertive" else "status"
    class_attr = ' class="a11y-sr-only"' if visually_hidden else ""
    safe_id = html.escape(str(region_id), quote=True)
    safe_message = html.escape(str(message))
    return (
        f'<div id="{safe_id}" role="{role}" aria-live="{politeness}" '
        f'aria-atomic="true"{class_attr}>{safe_message}</div>'
    )


class LiveRegion:
    """Persistent Streamlit live region backed by a stable st.empty() placeholder."""

    def __init__(
        self,
        region_id: str,
        politeness: str = "polite",
        container=None,
        visually_hidden: bool = True,
    ) -> None:
        if politeness not in {"polite", "assertive"}:
            raise ValueError(f"politeness must be 'polite' or 'assertive', got {politeness!r}")
        self.region_id = region_id
        self.politeness = politeness
        self.visually_hidden = visually_hidden
        target = st if container is None else container
        self._placeholder = target.empty()
        self._last_message = ""
        self._render("")

    def _render(self, message: str) -> None:
        self._last_message = message
        self._placeholder.markdown(
            build_live_region_html(
                region_id=self.region_id,
                message=message,
                politeness=self.politeness,
                visually_hidden=self.visually_hidden,
            ),
            unsafe_allow_html=True,
        )

    def announce(self, message: str) -> None:
        """Update the live region in place with a concise status or alert message."""
        normalized = " ".join(str(message).split())
        self._render(normalized)

    def clear(self) -> None:
        """Clear the live region without unmounting its persistent container."""
        self._render("")

    @property
    def last_message(self) -> str:
        return self._last_message


def mount_live_region(
    region_id: str,
    politeness: str = "polite",
    container=None,
    visually_hidden: bool = True,
) -> LiveRegion:
    """Mount a persistent live-region container early in a Streamlit script."""
    return LiveRegion(
        region_id=region_id,
        politeness=politeness,
        container=container,
        visually_hidden=visually_hidden,
    )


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
                border: 1px solid #6c757d;
                border-radius: 6px;
                background-color: #ffffff;
                margin-bottom: 12px;
            }
            .a11y-table-region:focus,
            .a11y-table-region:focus-visible {
                outline: 2px solid #1f6feb;
                outline-offset: 2px;
                box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px #1f6feb;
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
                border-bottom: 1px solid #6c757d;
            }
            table.a11y-data-table th {
                position: sticky;
                top: 0;
                background-color: #f9fafb;
                color: #111827;
                text-align: left;
                padding: 8px 12px;
                border-bottom: 2px solid #6c757d;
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
            border: 1px solid #6e7681;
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
            border: 1px solid #6e7681;
            border-radius: 6px;
            background-color: #0d1117;
            margin-bottom: 12px;
        }
        .a11y-table-region:focus,
        .a11y-table-region:focus-visible {
            outline: 2px solid #58a6ff;
            outline-offset: 2px;
            box-shadow: 0 0 0 2px #0d1117, 0 0 0 4px #58a6ff;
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
            border-bottom: 1px solid #6e7681;
        }
        table.a11y-data-table th {
            position: sticky;
            top: 0;
            background-color: #161b22;
            color: #f0f6fc;
            text-align: left;
            padding: 8px 12px;
            border-bottom: 2px solid #6e7681;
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
