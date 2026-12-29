"""Reusable keyboard-accessible and single-pointer Streamlit map & selection controls.

Implements WCAG 2.2 SC 2.1.1 (Keyboard), SC 2.5.7 (Dragging Movements), and
SC 2.5.1 (Pointer Gestures) alternatives for PyDeck and Folium map workflows:
- Single-pointer / keyboard Pan, Zoom, and Reset View controls
- Bidirectional map <-> selectbox synchronization without rerun loops
- Keyboard-operable coordinate & GeoJSON custom boundary form
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

import streamlit as st
from shapely.geometry import box, shape

from a11y_helpers import (
    flush_live_announcement,
    mount_live_region,
    queue_live_announcement,
)

PRESET_CORRIDORS: Dict[str, Dict[str, Any]] = {
    "Custom Coordinates": None,
    "Pittsburgh / Allegheny Metro (I-79 / I-376)": {
        "north": 40.68,
        "south": 40.20,
        "east": -79.68,
        "west": -80.36,
    },
    "Northeast Corridor (Philadelphia to NYC, I-95)": {
        "north": 40.85,
        "south": 39.85,
        "east": -73.85,
        "west": -75.35,
    },
    "SoCal Metro Basin (LA / Orange County, I-5)": {
        "north": 34.35,
        "south": 33.60,
        "east": -117.60,
        "west": -118.65,
    },
    "Chicagoland Corridor (I-90 / I-94)": {
        "north": 42.15,
        "south": 41.55,
        "east": -87.45,
        "west": -88.25,
    },
    "Texas Triangle (Austin to San Antonio, I-35)": {
        "north": 30.55,
        "south": 29.25,
        "east": -97.45,
        "west": -98.75,
    },
}


# ---------------------------------------------------------
# Pure Map Navigation Helpers
# ---------------------------------------------------------
def compute_pan_step(zoom: float) -> float:
    """Return a latitude/longitude degree pan step scaled to the current zoom."""
    safe_zoom = max(float(zoom), 1.0)
    step = 180.0 / (2.0**safe_zoom)
    return round(max(0.005, min(5.0, step)), 5)


def apply_navigation_action(
    lat: float,
    lon: float,
    zoom: float,
    action: str,
    default_lat: float,
    default_lon: float,
    default_zoom: float,
    min_zoom: float = 2.0,
    max_zoom: float = 18.0,
    zoom_step: float = 1.0,
) -> Tuple[float, float, float]:
    """Compute the updated (lat, lon, zoom) for a single-pointer navigation action."""
    step = compute_pan_step(zoom)
    new_lat = float(lat)
    new_lon = float(lon)
    new_zoom = float(zoom)

    if action == "pan_north":
        new_lat = min(85.0, new_lat + step)
    elif action == "pan_south":
        new_lat = max(-85.0, new_lat - step)
    elif action == "pan_east":
        new_lon = min(180.0, new_lon + step)
    elif action == "pan_west":
        new_lon = max(-180.0, new_lon - step)
    elif action == "zoom_in":
        new_zoom = min(float(max_zoom), new_zoom + float(zoom_step))
    elif action == "zoom_out":
        new_zoom = max(float(min_zoom), new_zoom - float(zoom_step))
    elif action == "reset":
        new_lat = float(default_lat)
        new_lon = float(default_lon)
        new_zoom = float(default_zoom)

    return round(new_lat, 6), round(new_lon, 6), round(new_zoom, 2)


def init_map_view_state(
    key_prefix: str,
    default_lat: float,
    default_lon: float,
    default_zoom: float,
    context_key: Any = None,
) -> Tuple[float, float, float]:
    """Initialize or context-reset map viewport state in st.session_state."""
    lat_key = f"{key_prefix}_lat"
    lon_key = f"{key_prefix}_lon"
    zoom_key = f"{key_prefix}_zoom"
    ctx_key = f"{key_prefix}_context"

    needs_init = (
        lat_key not in st.session_state
        or lon_key not in st.session_state
        or zoom_key not in st.session_state
        or (context_key is not None and st.session_state.get(ctx_key) != context_key)
    )
    if needs_init:
        st.session_state[lat_key] = float(default_lat)
        st.session_state[lon_key] = float(default_lon)
        st.session_state[zoom_key] = float(default_zoom)
        if context_key is not None:
            st.session_state[ctx_key] = context_key

    return (
        float(st.session_state[lat_key]),
        float(st.session_state[lon_key]),
        float(st.session_state[zoom_key]),
    )


def focus_map_on(
    key_prefix: str,
    lat: float,
    lon: float,
    min_zoom: Optional[float] = None,
) -> None:
    """Center the tracked map viewport on (lat, lon) without triggering a loop."""
    st.session_state[f"{key_prefix}_lat"] = round(float(lat), 6)
    st.session_state[f"{key_prefix}_lon"] = round(float(lon), 6)
    if min_zoom is not None:
        current_zoom = float(st.session_state.get(f"{key_prefix}_zoom", min_zoom))
        if current_zoom < float(min_zoom):
            st.session_state[f"{key_prefix}_zoom"] = float(min_zoom)


def _format_navigation_announcement(action: str, lat: float, lon: float, zoom: float) -> str:
    """Build a concise screen-reader status announcement for a map pan/zoom/reset action."""
    action_labels = {
        "pan_north": "Map panned north",
        "pan_south": "Map panned south",
        "pan_west": "Map panned west",
        "pan_east": "Map panned east",
        "zoom_in": "Map zoomed in",
        "zoom_out": "Map zoomed out",
        "reset": "Map view reset",
    }
    prefix = action_labels.get(action, "Map viewport updated")
    return f"{prefix}. Center latitude {lat:.4f}, longitude {lon:.4f}, zoom {zoom:.1f}."


def render_map_navigation_controls(
    key_prefix: str,
    default_lat: float,
    default_lon: float,
    default_zoom: float,
    context_key: Any = None,
    min_zoom: float = 2.0,
    max_zoom: float = 18.0,
    zoom_step: float = 1.0,
    label: str = "Map Navigation Controls (Keyboard & Single-Pointer)",
    live_region: Any = None,
    status_state_key: Optional[str] = None,
) -> Tuple[float, float, float]:
    """Render single-pointer / keyboard Pan, Zoom, and Reset View buttons with live-region updates."""
    lat, lon, zoom = init_map_view_state(
        key_prefix=key_prefix,
        default_lat=default_lat,
        default_lon=default_lon,
        default_zoom=default_zoom,
        context_key=context_key,
    )
    status_key = status_state_key or f"{key_prefix}_nav_status"
    nav_live_region = (
        live_region
        if live_region is not None
        else mount_live_region(f"{key_prefix}-nav-status", politeness="polite")
    )
    flush_live_announcement(nav_live_region, status_key)

    st.caption(f"**{label}** — Center: `{lat:.4f}, {lon:.4f}` | Zoom: `{zoom:.1f}`")
    cols = st.columns(7)
    actions = [
        ("Pan North", "pan_north"),
        ("Pan South", "pan_south"),
        ("Pan West", "pan_west"),
        ("Pan East", "pan_east"),
        ("Zoom In", "zoom_in"),
        ("Zoom Out", "zoom_out"),
        ("Reset View", "reset"),
    ]
    for col, (btn_label, action) in zip(cols, actions, strict=True):
        if col.button(
            btn_label,
            key=f"{key_prefix}_btn_{action}",
            width="stretch",
        ):
            new_lat, new_lon, new_zoom = apply_navigation_action(
                lat=lat,
                lon=lon,
                zoom=zoom,
                action=action,
                default_lat=default_lat,
                default_lon=default_lon,
                default_zoom=default_zoom,
                min_zoom=min_zoom,
                max_zoom=max_zoom,
                zoom_step=zoom_step,
            )
            st.session_state[f"{key_prefix}_lat"] = new_lat
            st.session_state[f"{key_prefix}_lon"] = new_lon
            st.session_state[f"{key_prefix}_zoom"] = new_zoom
            queue_live_announcement(
                status_key,
                _format_navigation_announcement(action, new_lat, new_lon, new_zoom),
            )
            st.rerun()

    return (
        float(st.session_state[f"{key_prefix}_lat"]),
        float(st.session_state[f"{key_prefix}_lon"]),
        float(st.session_state[f"{key_prefix}_zoom"]),
    )


# ---------------------------------------------------------
# Bidirectional Selection State Synchronization
# ---------------------------------------------------------
def sync_selection_from_map(
    state_prefix: str,
    selector_key: str,
    map_selected_id: Optional[str],
    valid_ids: Iterable[str],
    allow_none: bool = True,
) -> Optional[str]:
    """Synchronize a map selection event into session state without rerun loops.

    Tracks the last observed map selection ID so stale map payloads never
    overwrite a newer keyboard selection made in the synchronized selectbox.
    """
    selected_key = f"{state_prefix}_selected_id"
    last_map_key = f"{state_prefix}_last_map_id"
    source_key = f"{state_prefix}_source"

    valid_set = set(valid_ids)
    if selected_key not in st.session_state:
        st.session_state[selected_key] = None
    if last_map_key not in st.session_state:
        st.session_state[last_map_key] = None

    # Only react when the map emits a genuinely new selection event.
    if map_selected_id is not None and map_selected_id != st.session_state[last_map_key]:
        st.session_state[last_map_key] = map_selected_id
        if map_selected_id in valid_set:
            st.session_state[selected_key] = map_selected_id
            st.session_state[source_key] = "map"
            st.session_state[selector_key] = map_selected_id

    # If filters removed the currently selected item, clear or preserve safely.
    current_id = st.session_state.get(selected_key)
    if current_id is not None and current_id not in valid_set and allow_none:
        st.session_state[selected_key] = None
        st.session_state[selector_key] = None

    return st.session_state.get(selected_key)


def render_synced_selectbox(
    label: str,
    options: Sequence[Any],
    format_func: Callable[[Any], str],
    state_prefix: str,
    selector_key: str,
    placeholder: str = "Choose an option...",
    help_text: Optional[str] = None,
    center_lookup: Optional[
        Union[Mapping[Any, Tuple[float, float]], Callable[[Any], Optional[Tuple[float, float]]]]
    ] = None,
    map_key_prefix: Optional[str] = None,
    focus_min_zoom: Optional[float] = None,
    external_state_key: Optional[str] = None,
) -> Any:
    """Render a searchable st.selectbox synced with map state and optional auto-center."""
    selected_key = f"{state_prefix}_selected_id"
    source_key = f"{state_prefix}_source"

    current_val = (
        st.session_state.get(external_state_key)
        if external_state_key
        else st.session_state.get(selected_key)
    )
    if current_val in options:
        st.session_state[selector_key] = current_val
    elif selector_key not in st.session_state or st.session_state.get(selector_key) not in options:
        st.session_state[selector_key] = None

    def _on_selector_change() -> None:
        new_val = st.session_state.get(selector_key)
        st.session_state[selected_key] = new_val
        st.session_state[source_key] = "selector"
        if external_state_key and new_val is not None:
            st.session_state[external_state_key] = new_val
        if new_val is not None and center_lookup is not None and map_key_prefix:
            target_center = (
                center_lookup(new_val) if callable(center_lookup) else center_lookup.get(new_val)
            )
            if target_center is not None:
                target_lat, target_lon = target_center
                focus_map_on(
                    key_prefix=map_key_prefix,
                    lat=target_lat,
                    lon=target_lon,
                    min_zoom=focus_min_zoom,
                )

    selected = st.selectbox(
        label,
        options=list(options),
        index=None,
        format_func=format_func,
        placeholder=placeholder,
        help=help_text,
        key=selector_key,
        on_change=_on_selector_change,
    )
    return selected


# ---------------------------------------------------------
# Coordinate & GeoJSON Boundary Form Helpers
# ---------------------------------------------------------
def build_bounding_box_polygon(
    north: float,
    south: float,
    east: float,
    west: float,
) -> Tuple[Optional[Any], Optional[str]]:
    """Validate latitude/longitude bounds and build a Shapely bounding-box polygon."""
    try:
        n = float(north)
        s = float(south)
        e = float(east)
        w = float(west)
    except (TypeError, ValueError):
        return None, "All bounding-box coordinates must be valid numbers."

    if not (-90.0 <= s <= 90.0 and -90.0 <= n <= 90.0):
        return None, "Latitude values must be between -90.0 and 90.0."
    if not (-180.0 <= w <= 180.0 and -180.0 <= e <= 180.0):
        return None, "Longitude values must be between -180.0 and 180.0."
    if s >= n:
        return None, "North Latitude must be greater than South Latitude."
    if w >= e:
        return None, "East Longitude must be greater than West Longitude."

    return box(w, s, e, n), None


def parse_geojson_polygon(geojson_text: str) -> Tuple[Optional[Any], Optional[str]]:
    """Parse and validate a GeoJSON Polygon/MultiPolygon, Feature, or FeatureCollection."""
    if not geojson_text or not geojson_text.strip():
        return None, "GeoJSON input is empty."

    try:
        payload = json.loads(geojson_text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON syntax: {exc.msg}."

    if not isinstance(payload, dict):
        return None, "GeoJSON must be a JSON object."

    geom_obj = payload
    geo_type = payload.get("type")
    if geo_type == "Feature":
        geom_obj = payload.get("geometry")
    elif geo_type == "FeatureCollection":
        features = payload.get("features") or []
        if not features or not isinstance(features[0], dict):
            return None, "GeoJSON FeatureCollection must contain at least one Feature."
        geom_obj = features[0].get("geometry")

    if not isinstance(geom_obj, dict) or geom_obj.get("type") not in {"Polygon", "MultiPolygon"}:
        return None, "GeoJSON geometry must be a Polygon or MultiPolygon."

    try:
        geom = shape(geom_obj)
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        return None, f"Could not construct polygon geometry: {exc}"

    if geom.is_empty:
        return None, "GeoJSON polygon geometry is empty."
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty or not geom.is_valid or geom.area <= 0:
        return None, "GeoJSON polygon geometry is invalid or has zero area."

    return geom, None


def render_coordinate_boundary_form(
    state_key: str = "custom_boundary_geojson",
    source_key: str = "custom_boundary_source",
    map_key_prefix: Optional[str] = None,
) -> Optional[Any]:
    """Render a keyboard-operable coordinate & GeoJSON boundary form.

    Returns the active Shapely polygon stored in session state (or None).
    """
    defaults = PRESET_CORRIDORS["Pittsburgh / Allegheny Metro (I-79 / I-376)"]
    for coord_name, default_val in defaults.items():
        field_key = f"{state_key}_input_{coord_name}"
        if field_key not in st.session_state:
            st.session_state[field_key] = float(default_val)

    preset_key = f"{state_key}_preset"
    geojson_key = f"{state_key}_geojson_text"
    if geojson_key not in st.session_state:
        st.session_state[geojson_key] = ""

    def _on_preset_change() -> None:
        chosen = st.session_state.get(preset_key)
        bounds = PRESET_CORRIDORS.get(chosen)
        if bounds:
            for coord_name, val in bounds.items():
                st.session_state[f"{state_key}_input_{coord_name}"] = float(val)
            st.session_state[geojson_key] = ""

    with st.expander(
        "⌨️ Keyboard & Coordinate Boundary Input (No Dragging Required)", expanded=True
    ):
        st.markdown(
            "Select a preset corridor, enter bounding-box coordinates, or paste a GeoJSON Polygon, then activate **Apply Boundary**."
        )
        st.selectbox(
            "Preset Corridor (Optional)",
            options=list(PRESET_CORRIDORS.keys()),
            key=preset_key,
            on_change=_on_preset_change,
            help="Pre-fills the North, South, East, and West coordinates for a major U.S. corridor.",
        )

        c1, c2, c3, c4 = st.columns(4)
        north = c1.number_input(
            "North Latitude",
            min_value=-90.0,
            max_value=90.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_north",
        )
        south = c2.number_input(
            "South Latitude",
            min_value=-90.0,
            max_value=90.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_south",
        )
        west = c3.number_input(
            "West Longitude",
            min_value=-180.0,
            max_value=180.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_west",
        )
        east = c4.number_input(
            "East Longitude",
            min_value=-180.0,
            max_value=180.0,
            step=0.05,
            format="%.4f",
            key=f"{state_key}_input_east",
        )

        geojson_text = st.text_area(
            "Optional GeoJSON Polygon (Overrides Bounding Box when provided)",
            key=geojson_key,
            height=90,
            placeholder='{"type": "Polygon", "coordinates": [[[-80.3, 40.2], [-79.7, 40.2], [-79.7, 40.6], [-80.3, 40.6], [-80.3, 40.2]]]}',
        )

        btn_apply, btn_clear = st.columns([1, 1])
        if btn_apply.button("Apply Boundary", key=f"{state_key}_apply_btn", width="stretch"):
            if geojson_text and geojson_text.strip():
                poly, err = parse_geojson_polygon(geojson_text)
            else:
                poly, err = build_bounding_box_polygon(
                    north=north, south=south, east=east, west=west
                )

            if err:
                st.error(err)
            elif poly is not None:
                st.session_state[state_key] = poly.__geo_interface__
                st.session_state[source_key] = "form"
                if map_key_prefix:
                    centroid = poly.centroid
                    focus_map_on(map_key_prefix, centroid.y, centroid.x, min_zoom=8.0)
                st.rerun()

        if btn_clear.button("Clear Boundary", key=f"{state_key}_clear_btn", width="stretch"):
            st.session_state[state_key] = None
            st.session_state[source_key] = None
            st.session_state[geojson_key] = ""
            st.rerun()

    stored_geojson = st.session_state.get(state_key)
    if stored_geojson:
        try:
            return shape(stored_geojson)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError):
            return None
    return None
