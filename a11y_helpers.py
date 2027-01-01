"""Shared Streamlit accessibility helpers for semantic headings, lists, live regions, and accessible visualizations.

Implements WCAG 2.2 SC 1.1.1 (G95, G74, G92, Situation F), SC 1.3.1 (G115, G140, G141, C22, ARIA20),
SC 1.4.13 (SCR39), SC 4.1.2 (ARIA14, G108), and SC 4.1.3 (ARIA22, ARIA19).
"""

from __future__ import annotations

import html
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•▪◦●‣\u2043\-*]+)\s+")

_SHARED_HEADING_SR_CSS = """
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
    .a11y-heading-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.5rem;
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
"""


def decorative_icon(emoji: str) -> str:
    """Wrap a decorative emoji or color swatch so assistive technologies ignore it (WCAG 1.1.1 Situation F)."""
    return f'<span aria-hidden="true">{html.escape(emoji)}</span>'


def build_heading_html(
    text: str,
    level: int = 2,
    visual_level: int | str | None = None,
    extra_class: str = "",
    emoji: str | None = None,
    badge_text: str | None = None,
    badge_class: str = "comparison-count-pill",
) -> str:
    """Build an HTML heading tag with visual sizing decoupled from semantic level.

    When ``badge_text`` is provided, the badge ``<span>`` is rendered beside the heading
    inside a flex container rather than nested inside the ``<hN>`` element.
    """
    if not isinstance(level, int) or isinstance(level, bool) or level < 1 or level > 6:
        raise ValueError(f"Heading level must be an integer between 1 and 6, got {level!r}")

    if visual_level is None:
        size_class = f"a11y-h{level}"
    elif (
        isinstance(visual_level, int)
        and not isinstance(visual_level, bool)
        and 1 <= visual_level <= 6
    ):
        size_class = f"a11y-h{visual_level}"
    elif visual_level == "compact":
        size_class = "a11y-h-compact"
    else:
        raise ValueError(f"visual_level must be 1..6, 'compact', or None, got {visual_level!r}")

    classes = ["a11y-heading", size_class]
    if extra_class:
        classes.append(extra_class.strip())
    class_attr = html.escape(" ".join(classes), quote=True)
    escaped_text = html.escape(str(text))
    prefix = f"{decorative_icon(emoji)} " if emoji else ""
    heading_html = f'<h{level} class="{class_attr}">{prefix}{escaped_text}</h{level}>'
    if badge_text:
        safe_badge_cls = html.escape(
            str(badge_class).strip() or "comparison-count-pill", quote=True
        )
        escaped_badge = html.escape(str(badge_text))
        return (
            f'<div class="a11y-heading-row">{heading_html}'
            f'<span class="{safe_badge_cls}">{escaped_badge}</span></div>'
        )
    return heading_html


def render_heading(
    text: str,
    level: int = 2,
    visual_level: int | str | None = None,
    container: Any = None,
    extra_class: str = "",
    emoji: str | None = None,
    sidebar: bool = False,
    badge_text: str | None = None,
    badge_class: str = "comparison-count-pill",
) -> None:
    """Render a semantic HTML heading (<h1..h6>) with independent visual styling."""
    clamped_level = max(1, min(6, int(level)))
    target = (st.sidebar if sidebar else st) if container is None else container
    target.markdown(
        build_heading_html(
            text,
            level=clamped_level,
            visual_level=visual_level,
            extra_class=extra_class,
            emoji=emoji,
            badge_text=badge_text,
            badge_class=badge_class,
        ),
        unsafe_allow_html=True,
    )


def strip_bullet_prefix(item: str) -> str:
    """Remove leading Unicode or ASCII bullet prefixes from a list item string."""
    return _BULLET_PREFIX_RE.sub("", str(item)).strip()


def format_markdown_list(
    items: Iterable[str],
    ordered: bool = False,
    intro: str | None = None,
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
    intro: str | None = None,
    container: Any = None,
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
        container: Any = None,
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
    container: Any = None,
    visually_hidden: bool = True,
) -> LiveRegion:
    """Mount a persistent live-region container early in a Streamlit script."""
    return LiveRegion(
        region_id=region_id,
        politeness=politeness,
        container=container,
        visually_hidden=visually_hidden,
    )


def queue_live_announcement(state_key: str, message: str) -> None:
    """Persist a pending status/alert message in st.session_state across st.rerun()."""
    normalized = " ".join(str(message).split())
    if normalized:
        st.session_state[state_key] = normalized


def flush_live_announcement(
    region: LiveRegion,
    state_key: str,
    default_message: str | None = None,
) -> str:
    """Flush a queued st.session_state announcement into a mounted LiveRegion."""
    pending = st.session_state.pop(state_key, None)
    if pending:
        region.announce(str(pending))
        return region.last_message
    if default_message is not None:
        if default_message:
            region.announce(default_message)
        else:
            region.clear()
        return region.last_message
    return region.last_message


@dataclass(frozen=True)
class LiveChannel:
    """Descriptor for a named ARIA live-region channel and its session_state keys."""

    channel_id: str
    state_key: str
    politeness: str = "polite"
    last_announced_key: str = ""

    def __post_init__(self) -> None:
        if self.politeness not in {"polite", "assertive"}:
            raise ValueError(f"politeness must be 'polite' or 'assertive', got {self.politeness!r}")


CAPEX_STATUS_CHANNEL = LiveChannel(
    channel_id="national-capex-status",
    state_key="national_pending_capex_status",
    politeness="polite",
    last_announced_key="national_last_capex_status",
)
SHORTLIST_STATUS_CHANNEL = LiveChannel(
    channel_id="national-shortlist-status",
    state_key="national_pending_shortlist_status",
    politeness="polite",
    last_announced_key="national_last_shortlist_status",
)
RENDER_ALERT_CHANNEL = LiveChannel(
    channel_id="national-render-alert-status",
    state_key="national_pending_alert_status",
    politeness="assertive",
    last_announced_key="national_last_alert_status",
)

LIVE_CHANNELS: dict[str, LiveChannel] = {
    ch.channel_id: ch
    for ch in (CAPEX_STATUS_CHANNEL, SHORTLIST_STATUS_CHANNEL, RENDER_ALERT_CHANNEL)
}

_ACTIVE_LIVE_REGISTRY_STATE_KEY = "_a11y_active_live_registry"


def resolve_live_channel(channel: LiveChannel | str) -> LiveChannel:
    """Resolve a LiveChannel descriptor from a LiveChannel instance or channel_id string."""
    if isinstance(channel, LiveChannel):
        return channel
    if channel in LIVE_CHANNELS:
        return LIVE_CHANNELS[channel]
    raise KeyError(f"Unknown live-region channel: {channel!r}")


def queue_channel_announcement(channel: LiveChannel | str, message: str) -> None:
    """Queue an announcement on a named live-region channel across st.rerun()."""
    descriptor = resolve_live_channel(channel)
    queue_live_announcement(descriptor.state_key, message)


class LiveChannelRegistry:
    """Mounted ARIA live-region registry with cross-rerun flushing and deduplication."""

    def __init__(
        self,
        channels: Sequence[LiveChannel] | None = None,
        regions: Mapping[str, LiveRegion] | None = None,
        container: Any = None,
    ) -> None:
        selected = (
            tuple(channels)
            if channels is not None
            else (CAPEX_STATUS_CHANNEL, SHORTLIST_STATUS_CHANNEL, RENDER_ALERT_CHANNEL)
        )
        self.channels: dict[str, LiveChannel] = {ch.channel_id: ch for ch in selected}
        self.regions: dict[str, LiveRegion] = {}
        provided = dict(regions or {})
        for ch in selected:
            if ch.channel_id in provided:
                self.regions[ch.channel_id] = provided[ch.channel_id]
            else:
                self.regions[ch.channel_id] = mount_live_region(
                    ch.channel_id,
                    politeness=ch.politeness,
                    container=container,
                )

    def get(self, channel: LiveChannel | str) -> LiveRegion:
        """Return the mounted LiveRegion handle for a channel."""
        descriptor = resolve_live_channel(channel)
        return self.regions[descriptor.channel_id]

    @property
    def capex_live(self) -> LiveRegion:
        return self.regions[CAPEX_STATUS_CHANNEL.channel_id]

    @property
    def shortlist_live(self) -> LiveRegion:
        return self.regions[SHORTLIST_STATUS_CHANNEL.channel_id]

    @property
    def render_alert_live(self) -> LiveRegion:
        return self.regions[RENDER_ALERT_CHANNEL.channel_id]

    def flush_all(self) -> dict[str, str]:
        """Flush all pending queued announcements into their mounted LiveRegions."""
        flushed: dict[str, str] = {}
        for ch_id, descriptor in self.channels.items():
            region = self.regions[ch_id]
            msg = flush_live_announcement(region, descriptor.state_key)
            if msg and descriptor.last_announced_key:
                st.session_state[descriptor.last_announced_key] = msg
            flushed[ch_id] = msg
        return flushed

    def announce(
        self,
        channel: LiveChannel | str,
        message: str,
        *,
        deduplicate: bool = True,
    ) -> bool:
        """Announce immediately to a mounted live region, deduplicating unchanged reruns."""
        descriptor = resolve_live_channel(channel)
        normalized = " ".join(str(message).split())
        if not normalized:
            return False
        if deduplicate and descriptor.last_announced_key:
            if st.session_state.get(descriptor.last_announced_key) == normalized:
                return False
            st.session_state[descriptor.last_announced_key] = normalized
        region = self.regions.get(descriptor.channel_id)
        if region is None:
            queue_live_announcement(descriptor.state_key, normalized)
            return True
        region.announce(normalized)
        return True

    def queue(self, channel: LiveChannel | str, message: str) -> None:
        """Queue an announcement for the next rerun on the specified channel."""
        queue_channel_announcement(channel, message)


def mount_and_flush_live_channels(
    channels: Sequence[LiveChannel] | None = None,
    regions: Mapping[str, LiveRegion] | None = None,
    container: Any = None,
) -> LiveChannelRegistry:
    """Mount (or wrap pre-mounted) live-region channels, flush queued messages, and register as active."""
    registry = LiveChannelRegistry(channels=channels, regions=regions, container=container)
    registry.flush_all()
    st.session_state[_ACTIVE_LIVE_REGISTRY_STATE_KEY] = registry
    return registry


def announce_live_channel(
    channel: LiveChannel | str,
    message: str,
    *,
    registry: LiveChannelRegistry | None = None,
    region: LiveRegion | None = None,
    deduplicate: bool = True,
) -> bool:
    """Announce to a live channel via an explicit region/registry, active registry, or session queue."""
    descriptor = resolve_live_channel(channel)
    normalized = " ".join(str(message).split())
    if not normalized:
        return False

    if registry is not None:
        target_registry: LiveChannelRegistry | None = registry
    else:
        candidate_registry = st.session_state.get(_ACTIVE_LIVE_REGISTRY_STATE_KEY)
        target_registry = (
            candidate_registry if isinstance(candidate_registry, LiveChannelRegistry) else None
        )
    if region is not None:
        if deduplicate and descriptor.last_announced_key:
            if st.session_state.get(descriptor.last_announced_key) == normalized:
                return False
            st.session_state[descriptor.last_announced_key] = normalized
        region.announce(normalized)
        return True

    if target_registry is not None and descriptor.channel_id in target_registry.regions:
        return target_registry.announce(descriptor, normalized, deduplicate=deduplicate)

    if deduplicate and descriptor.last_announced_key:
        if st.session_state.get(descriptor.last_announced_key) == normalized:
            return False
        st.session_state[descriptor.last_announced_key] = normalized
    queue_live_announcement(descriptor.state_key, normalized)
    return True


def get_a11y_css(theme: str = "dark") -> str:
    """Return CSS for semantic headings, sr-only live regions, visualization summaries, and companion tables."""
    if theme == "light":
        return (
            "<style>\n"
            + _SHARED_HEADING_SR_CSS
            + """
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
            .st-key-shareable_link_strip {
                background-color: #ffffff;
                border: 1px solid #6c757d;
                border-radius: 8px;
                padding: 12px 14px;
                margin: 8px 0 12px 0;
            }
            .st-key-shareable_link_strip [data-testid="stCode"] {
                background-color: #f9f9ff;
                border: 1px solid #6c757d;
                border-radius: 6px;
            }
            .st-key-shareable_link_strip pre {
                background-color: #f9f9ff;
                border: none;
                overflow-wrap: anywhere;
                word-break: break-word;
            }
        </style>
        """
        )

    return (
        "<style>\n"
        + _SHARED_HEADING_SR_CSS
        + """
        .a11y-heading { color: #f0f6fc; }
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
    )


def inject_a11y_styles(theme: str = "dark") -> None:
    """Inject accessible heading, sr-only, summary, and table CSS into the Streamlit page."""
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
    container: Any = None,
) -> None:
    """Render a paginated semantic HTML data table beneath a visualization."""
    target = st if container is None else container
    total_rows = 0 if df is None else len(df)
    if total_rows == 0:
        target.markdown(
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
            target.number_input(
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
    target.markdown(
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


def render_accessible_chart(
    chart_fn: Callable[[], Any],
    df: pd.DataFrame,
    title: str,
    summary_text: str,
    table_caption: str | None = None,
    columns: Sequence[str] | None = None,
    column_labels: Mapping[str, str] | None = None,
    formatters: Mapping[str, Callable[[Any], str]] | None = None,
    page_size: int = 15,
    key_prefix: str = "a11y_chart",
    region_label: str | None = None,
    empty_message: str = "No chart data available.",
    expander_label: str | None = None,
    expander_expanded: bool = False,
) -> Any:
    """Render a chart paired with a text summary and semantic HTML companion table (WCAG 1.1.1 G95/G74/G92)."""
    chart_result = chart_fn()
    render_viz_summary(title, summary_text, region_label=region_label or title)

    table_df = df
    if df is not None and not df.empty and df.index.name is not None:
        if columns is None or (df.index.name in columns and df.index.name not in df.columns):
            table_df = df.reset_index()

    resolved_caption = table_caption or f"{title} — Data Table"
    if expander_label:
        with st.expander(expander_label, expanded=expander_expanded):
            render_accessible_table(
                table_df,
                caption=resolved_caption,
                columns=columns,
                column_labels=column_labels,
                formatters=formatters,
                page_size=page_size,
                key_prefix=key_prefix,
                empty_message=empty_message,
                region_label=resolved_caption,
            )
    else:
        render_accessible_table(
            table_df,
            caption=resolved_caption,
            columns=columns,
            column_labels=column_labels,
            formatters=formatters,
            page_size=page_size,
            key_prefix=key_prefix,
            empty_message=empty_message,
            region_label=resolved_caption,
        )
    return chart_result
