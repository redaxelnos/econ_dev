"""Shared Streamlit accessibility helpers for semantic headings, lists, and live regions.

Implements WCAG 2.2 SC 1.3.1 (Info and Relationships) and SC 4.1.3 (Status Messages)
using Techniques G115, G140, G141, C22, ARIA22, and ARIA19.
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
