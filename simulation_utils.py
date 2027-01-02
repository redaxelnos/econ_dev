import base64
import binascii
import html
import json
import math
import re
import urllib.parse
import zlib
from collections.abc import Iterable, Mapping, MutableMapping
from datetime import UTC, datetime
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.errors import GEOSException
from shapely.geometry import Point

OSM_TAGS = {
    "amenity": [
        "bank",
        "hospital",
        "childcare",
        "university",
        "college",
        "clinic",
        "dentist",
        "pharmacy",
    ],
    "shop": ["supermarket", "mall", "wholesale"],
    "healthcare": ["hospital", "clinic", "center"],
}

FEATURE_OPTIONS = [
    "Small / Community-Scale Hospital / Medical Center",
    "Medium / Regional-Scale Hospital / Medical Center",
    "Large / Enterprise Mega-Scale Hospital / Medical Center",
    "Small / Community-Scale Grocery Store / Supermarket",
    "Medium / Regional-Scale Grocery Store / Supermarket",
    "Large / Enterprise Mega-Scale Grocery Store / Supermarket",
    "Small / Community-Scale College / University",
    "Medium / Regional-Scale College / University",
    "Large / Enterprise Mega-Scale College / University",
    "Small / Community-Scale Fulfillment / Logistics Hub",
    "Medium / Regional-Scale Fulfillment / Logistics Hub",
    "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub",
    "Small / Community-Scale Bank / Financial Institution",
    "Medium / Regional-Scale Bank / Financial Institution",
    "Large / Enterprise Mega-Scale Bank / Financial Institution",
    "Small / Community-Scale Childcare Facility",
    "Medium / Regional-Scale Childcare Facility",
    "Large / Enterprise Mega-Scale Childcare Facility",
    "Small / Community-Scale Advanced Manufacturing",
    "Medium / Regional-Scale Advanced Manufacturing",
    "Large / Enterprise Mega-Scale Advanced Manufacturing",
    "Small / Community-Scale Tech / R&D Campus",
    "Medium / Regional-Scale Tech / R&D Campus",
    "Large / Enterprise Mega-Scale Tech / R&D Campus",
    "Small / Community EV Charging & Micro-Grid Hub",
    "Medium / Regional Complete Streets & Pedestrianization",
    "Medium / Regional Bus Rapid Transit (BRT) Corridor",
    "Large / Enterprise Smart Freight Corridor",
    "Large / Enterprise High-Speed Rail & Transit Hub",
]

IO_MATRIX = {
    "Small / Community-Scale Hospital / Medical Center": {
        "capex": 15,
        "const": 45,
        "direct": 50,
        "indirect": 15,
        "induced": 20,
        "tax": 450000,
        "retail": 12,
        "housing": 0.025,
        "labor_income": 4100000,
        "value_added": 5600000,
        "economic_output": 9250000,
        "tax_federal": 2340000,
        "tax_state": 1080000,
        "tax_county": 225000,
        "tax_municipal": 450000,
    },
    "Medium / Regional-Scale Hospital / Medical Center": {
        "capex": 150,
        "const": 400,
        "direct": 300,
        "indirect": 120,
        "induced": 150,
        "tax": 3500000,
        "retail": 75,
        "housing": 0.080,
        "labor_income": 24600000,
        "value_added": 33600000,
        "economic_output": 55500000,
        "tax_federal": 18200000,
        "tax_state": 8400000,
        "tax_county": 1750000,
        "tax_municipal": 3500000,
    },
    "Large / Enterprise Mega-Scale Hospital / Medical Center": {
        "capex": 500,
        "const": 1400,
        "direct": 700,
        "indirect": 350,
        "induced": 420,
        "tax": 12000000,
        "retail": 190,
        "housing": 0.160,
        "labor_income": 57400000,
        "value_added": 78400000,
        "economic_output": 129500000,
        "tax_federal": 62400000,
        "tax_state": 28800000,
        "tax_county": 6000000,
        "tax_municipal": 12000000,
    },
    "Small / Community-Scale Grocery Store / Supermarket": {
        "capex": 2,
        "const": 10,
        "direct": 25,
        "indirect": 6,
        "induced": 10,
        "tax": 60000,
        "retail": 5,
        "housing": 0.015,
        "labor_income": 950000,
        "value_added": 1450000,
        "economic_output": 2400000,
        "tax_federal": 264000,
        "tax_state": 156000,
        "tax_county": 33000,
        "tax_municipal": 60000,
    },
    "Medium / Regional-Scale Grocery Store / Supermarket": {
        "capex": 18,
        "const": 50,
        "direct": 90,
        "indirect": 28,
        "induced": 35,
        "tax": 280000,
        "retail": 22,
        "housing": 0.045,
        "labor_income": 3420000,
        "value_added": 5220000,
        "economic_output": 8640000,
        "tax_federal": 1232000,
        "tax_state": 728000,
        "tax_county": 154000,
        "tax_municipal": 280000,
    },
    "Large / Enterprise Mega-Scale Grocery Store / Supermarket": {
        "capex": 45,
        "const": 120,
        "direct": 210,
        "indirect": 75,
        "induced": 85,
        "tax": 750000,
        "retail": 55,
        "housing": 0.075,
        "labor_income": 7980000,
        "value_added": 12180000,
        "economic_output": 20160000,
        "tax_federal": 3300000,
        "tax_state": 1950000,
        "tax_county": 412500,
        "tax_municipal": 750000,
    },
    "Small / Community-Scale College / University": {
        "capex": 40,
        "const": 110,
        "direct": 120,
        "indirect": 45,
        "induced": 70,
        "tax": 150000,
        "retail": 40,
        "housing": 0.050,
        "labor_income": 9120000,
        "value_added": 12480000,
        "economic_output": 18960000,
        "tax_federal": 1050000,
        "tax_state": 480000,
        "tax_county": 67500,
        "tax_municipal": 150000,
    },
    "Medium / Regional-Scale College / University": {
        "capex": 180,
        "const": 500,
        "direct": 350,
        "indirect": 160,
        "induced": 240,
        "tax": 600000,
        "retail": 120,
        "housing": 0.100,
        "labor_income": 26600000,
        "value_added": 36400000,
        "economic_output": 55300000,
        "tax_federal": 4200000,
        "tax_state": 1920000,
        "tax_county": 270000,
        "tax_municipal": 600000,
    },
    "Large / Enterprise Mega-Scale College / University": {
        "capex": 600,
        "const": 1800,
        "direct": 800,
        "indirect": 420,
        "induced": 650,
        "tax": 2200000,
        "retail": 320,
        "housing": 0.180,
        "labor_income": 60800000,
        "value_added": 83200000,
        "economic_output": 126400000,
        "tax_federal": 15400000,
        "tax_state": 7040000,
        "tax_county": 990000,
        "tax_municipal": 2200000,
    },
    "Small / Community-Scale Fulfillment / Logistics Hub": {
        "capex": 25,
        "const": 70,
        "direct": 75,
        "indirect": 30,
        "induced": 25,
        "tax": 400000,
        "retail": 14,
        "housing": 0.020,
        "labor_income": 4200000,
        "value_added": 6600000,
        "economic_output": 12150000,
        "tax_federal": 1920000,
        "tax_state": 920000,
        "tax_county": 220000,
        "tax_municipal": 400000,
    },
    "Medium / Regional-Scale Fulfillment / Logistics Hub": {
        "capex": 120,
        "const": 350,
        "direct": 250,
        "indirect": 115,
        "induced": 90,
        "tax": 1800000,
        "retail": 50,
        "housing": 0.060,
        "labor_income": 14000000,
        "value_added": 22000000,
        "economic_output": 40500000,
        "tax_federal": 8640000,
        "tax_state": 4140000,
        "tax_county": 990000,
        "tax_municipal": 1800000,
    },
    "Large / Enterprise Mega-Scale Fulfillment / Logistics Hub": {
        "capex": 350,
        "const": 1000,
        "direct": 500,
        "indirect": 260,
        "induced": 190,
        "tax": 4500000,
        "retail": 110,
        "housing": 0.110,
        "labor_income": 28000000,
        "value_added": 44000000,
        "economic_output": 81000000,
        "tax_federal": 21600000,
        "tax_state": 10350000,
        "tax_county": 2475000,
        "tax_municipal": 4500000,
    },
    "Small / Community-Scale Bank / Financial Institution": {
        "capex": 2,
        "const": 8,
        "direct": 6,
        "indirect": 2,
        "induced": 3,
        "tax": 25000,
        "retail": 1,
        "housing": 0.005,
        "labor_income": 588000,
        "value_added": 990000,
        "economic_output": 1650000,
        "tax_federal": 155000,
        "tax_state": 67500,
        "tax_county": 12500,
        "tax_municipal": 25000,
    },
    "Medium / Regional-Scale Bank / Financial Institution": {
        "capex": 10,
        "const": 30,
        "direct": 22,
        "indirect": 8,
        "induced": 10,
        "tax": 150000,
        "retail": 4,
        "housing": 0.020,
        "labor_income": 2156000,
        "value_added": 3630000,
        "economic_output": 6050000,
        "tax_federal": 930000,
        "tax_state": 405000,
        "tax_county": 75000,
        "tax_municipal": 150000,
    },
    "Large / Enterprise Mega-Scale Bank / Financial Institution": {
        "capex": 75,
        "const": 250,
        "direct": 180,
        "indirect": 75,
        "induced": 90,
        "tax": 1200000,
        "retail": 25,
        "housing": 0.055,
        "labor_income": 17640000,
        "value_added": 29700000,
        "economic_output": 49500000,
        "tax_federal": 7440000,
        "tax_state": 3240000,
        "tax_county": 600000,
        "tax_municipal": 1200000,
    },
    "Small / Community-Scale Childcare Facility": {
        "capex": 0.3,
        "const": 3,
        "direct": 8,
        "indirect": 2,
        "induced": 3,
        "tax": 8000,
        "retail": 2,
        "housing": 0.010,
        "labor_income": 288000,
        "value_added": 400000,
        "economic_output": 624000,
        "tax_federal": 33600,
        "tax_state": 17600,
        "tax_county": 4000,
        "tax_municipal": 8000,
    },
    "Medium / Regional-Scale Childcare Facility": {
        "capex": 2,
        "const": 15,
        "direct": 28,
        "indirect": 8,
        "induced": 12,
        "tax": 45000,
        "retail": 6,
        "housing": 0.025,
        "labor_income": 1008000,
        "value_added": 1400000,
        "economic_output": 2184000,
        "tax_federal": 189000,
        "tax_state": 99000,
        "tax_county": 22500,
        "tax_municipal": 45000,
    },
    "Large / Enterprise Mega-Scale Childcare Facility": {
        "capex": 8,
        "const": 40,
        "direct": 85,
        "indirect": 25,
        "induced": 35,
        "tax": 180000,
        "retail": 18,
        "housing": 0.050,
        "labor_income": 3060000,
        "value_added": 4250000,
        "economic_output": 6630000,
        "tax_federal": 756000,
        "tax_state": 396000,
        "tax_county": 90000,
        "tax_municipal": 180000,
    },
    "Small / Community-Scale Advanced Manufacturing": {
        "capex": 20,
        "const": 60,
        "direct": 40,
        "indirect": 35,
        "induced": 20,
        "tax": 200000,
        "retail": 8,
        "housing": 0.030,
        "labor_income": 3520000,
        "value_added": 6200000,
        "economic_output": 13600000,
        "tax_federal": 1160000,
        "tax_state": 520000,
        "tax_county": 110000,
        "tax_municipal": 200000,
    },
    "Medium / Regional-Scale Advanced Manufacturing": {
        "capex": 85,
        "const": 250,
        "direct": 180,
        "indirect": 160,
        "induced": 85,
        "tax": 900000,
        "retail": 35,
        "housing": 0.075,
        "labor_income": 15840000,
        "value_added": 27900000,
        "economic_output": 61200000,
        "tax_federal": 5220000,
        "tax_state": 2340000,
        "tax_county": 495000,
        "tax_municipal": 900000,
    },
    "Large / Enterprise Mega-Scale Advanced Manufacturing": {
        "capex": 400,
        "const": 1100,
        "direct": 600,
        "indirect": 550,
        "induced": 320,
        "tax": 3800000,
        "retail": 140,
        "housing": 0.140,
        "labor_income": 52800000,
        "value_added": 93000000,
        "economic_output": 204000000,
        "tax_federal": 22040000,
        "tax_state": 9880000,
        "tax_county": 2090000,
        "tax_municipal": 3800000,
    },
    "Small / Community-Scale Tech / R&D Campus": {
        "capex": 12,
        "const": 35,
        "direct": 60,
        "indirect": 15,
        "induced": 45,
        "tax": 350000,
        "retail": 18,
        "housing": 0.040,
        "labor_income": 8100000,
        "value_added": 12600000,
        "economic_output": 19200000,
        "tax_federal": 2275000,
        "tax_state": 980000,
        "tax_county": 175000,
        "tax_municipal": 350000,
    },
    "Medium / Regional-Scale Tech / R&D Campus": {
        "capex": 80,
        "const": 220,
        "direct": 300,
        "indirect": 80,
        "induced": 240,
        "tax": 1600000,
        "retail": 90,
        "housing": 0.110,
        "labor_income": 40500000,
        "value_added": 63000000,
        "economic_output": 96000000,
        "tax_federal": 10400000,
        "tax_state": 4480000,
        "tax_county": 800000,
        "tax_municipal": 1600000,
    },
    "Large / Enterprise Mega-Scale Tech / R&D Campus": {
        "capex": 300,
        "const": 850,
        "direct": 950,
        "indirect": 260,
        "induced": 750,
        "tax": 5500000,
        "retail": 280,
        "housing": 0.210,
        "labor_income": 128250000,
        "value_added": 199500000,
        "economic_output": 304000000,
        "tax_federal": 35750000,
        "tax_state": 15400000,
        "tax_county": 2750000,
        "tax_municipal": 5500000,
    },
    "Small / Community EV Charging & Micro-Grid Hub": {
        "capex": 5,
        "const": 15,
        "direct": 5,
        "indirect": 5,
        "induced": 5,
        "tax": 40000,
        "retail": 10,
        "housing": 0.015,
        "labor_income": 420000,
        "value_added": 725000,
        "economic_output": 1300000,
        "tax_federal": 208000,
        "tax_state": 96000,
        "tax_county": 22000,
        "tax_municipal": 40000,
    },
    "Medium / Regional Complete Streets & Pedestrianization": {
        "capex": 45,
        "const": 150,
        "direct": 20,
        "indirect": 15,
        "induced": 50,
        "tax": 800000,
        "retail": 350,
        "housing": 0.060,
        "labor_income": 1360000,
        "value_added": 2200000,
        "economic_output": 3900000,
        "tax_federal": 3680000,
        "tax_state": 1920000,
        "tax_county": 440000,
        "tax_municipal": 800000,
    },
    "Medium / Regional Bus Rapid Transit (BRT) Corridor": {
        "capex": 120,
        "const": 400,
        "direct": 150,
        "indirect": 60,
        "induced": 90,
        "tax": 1500000,
        "retail": 200,
        "housing": 0.080,
        "labor_income": 10800000,
        "value_added": 17250000,
        "economic_output": 30750000,
        "tax_federal": 7500000,
        "tax_state": 3600000,
        "tax_county": 750000,
        "tax_municipal": 1500000,
    },
    "Large / Enterprise Smart Freight Corridor": {
        "capex": 600,
        "const": 1800,
        "direct": 150,
        "indirect": 800,
        "induced": 200,
        "tax": 5000000,
        "retail": 100,
        "housing": 0.050,
        "labor_income": 11700000,
        "value_added": 20250000,
        "economic_output": 39750000,
        "tax_federal": 26000000,
        "tax_state": 12500000,
        "tax_county": 2750000,
        "tax_municipal": 5000000,
    },
    "Large / Enterprise High-Speed Rail & Transit Hub": {
        "capex": 800,
        "const": 2500,
        "direct": 400,
        "indirect": 200,
        "induced": 300,
        "tax": 8000000,
        "retail": 500,
        "housing": 0.250,
        "labor_income": 32800000,
        "value_added": 52800000,
        "economic_output": 94000000,
        "tax_federal": 41600000,
        "tax_state": 20000000,
        "tax_county": 4000000,
        "tax_municipal": 8000000,
    },
}

_MEDICAL_AMENITIES = frozenset({"Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"})
_FOOD_AMENITIES = frozenset({"Supermarket", "Convenience", "Mall"})
_EDUCATION_AMENITIES = frozenset({"University", "College"})
_FINANCIAL_AMENITIES = frozenset({"Bank"})


def recommend_tract_anchors(
    baseline_jobs: float | None,
    detected_features: Iterable[str] | None,
) -> tuple[str, str]:
    """Return canonical ``(likely_anchor, dream_anchor)`` keys from ``FEATURE_OPTIONS``.

    Both returned strings are guaranteed to exist in ``FEATURE_OPTIONS`` and ``IO_MATRIX``.
    """
    jobs = float(baseline_jobs) if baseline_jobs is not None and not pd.isna(baseline_jobs) else 0.0
    features = set(detected_features or ())

    has_med = bool(features & _MEDICAL_AMENITIES)
    has_food = bool(features & _FOOD_AMENITIES)
    has_edu = bool(features & _EDUCATION_AMENITIES)
    has_fin = bool(features & _FINANCIAL_AMENITIES)

    if jobs > 3000:
        if has_med and not has_edu:
            return (
                "Medium / Regional-Scale College / University",
                "Large / Enterprise Mega-Scale Tech / R&D Campus",
            )
        if has_edu and not has_med:
            return (
                "Medium / Regional-Scale Hospital / Medical Center",
                "Large / Enterprise Mega-Scale Advanced Manufacturing",
            )
        return (
            "Medium / Regional Bus Rapid Transit (BRT) Corridor",
            "Large / Enterprise Smart Freight Corridor",
        )

    if jobs > 800:
        if has_food and has_fin:
            return (
                "Small / Community-Scale Childcare Facility",
                "Medium / Regional-Scale Hospital / Medical Center",
            )
        if has_food and not has_fin:
            return (
                "Small / Community-Scale Bank / Financial Institution",
                "Medium / Regional-Scale Tech / R&D Campus",
            )
        return (
            "Small / Community-Scale Grocery Store / Supermarket",
            "Large / Enterprise Mega-Scale Hospital / Medical Center",
        )

    if has_food:
        return (
            "Small / Community EV Charging & Micro-Grid Hub",
            "Medium / Regional-Scale Advanced Manufacturing",
        )
    return (
        "Small / Community-Scale Childcare Facility",
        "Small / Community-Scale Bank / Financial Institution",
    )


def apply_recommended_anchor(
    tract_modifications: MutableMapping[str, list[str]],
    geoid: str,
    anchor: str,
) -> tuple[list[str], bool]:
    """Idempotently deploy a canonical anchor onto a tract in ``tract_modifications``.

    Returns ``(updated_anchors, was_added)``. Raises ``ValueError`` if ``anchor`` is not
    present in ``IO_MATRIX``.
    """
    if anchor not in IO_MATRIX:
        raise ValueError(f"Anchor '{anchor}' is not in the canonical IO_MATRIX catalog.")
    geoid_key = str(geoid)
    existing = list(tract_modifications.get(geoid_key, []))
    if anchor in existing:
        tract_modifications[geoid_key] = existing
        return existing, False
    existing.append(anchor)
    tract_modifications[geoid_key] = existing
    return existing, True


def compute_percentile_bounds(series: pd.Series) -> tuple[float, float]:
    """Compute clipped 5th and 95th percentile bounds for choropleth coloring."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return 0.0, 1.0
    p5, p95 = np.percentile(clean, [5, 95])
    vmin, vmax = float(p5), float(p95)
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def clamp_value(value: Any, vmin: float, vmax: float) -> float | None:
    """Clamp numeric value into [vmin, vmax], returning None for missing/NaN inputs."""
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(numeric):
        return None
    return max(vmin, min(vmax, numeric))


def resolve_region_geoid(gdf_mapped: gpd.GeoDataFrame, coords: list[float]) -> str | None:
    """Resolve the tract GEOID containing [lat, lon], falling back to the nearest centroid."""
    if gdf_mapped is None or gdf_mapped.empty or "GEOID" not in gdf_mapped.columns:
        return None

    lat, lon = float(coords[0]), float(coords[1])
    target_pt = Point(lon, lat)

    containing = gdf_mapped[gdf_mapped.contains(target_pt)]
    if not containing.empty:
        return str(containing.iloc[0]["GEOID"])

    try:
        gdf_proj = gdf_mapped.to_crs(epsg=3857)
        target_proj = gpd.GeoSeries([target_pt], crs="EPSG:4326").to_crs(epsg=3857).iloc[0]
        distances = gdf_proj.geometry.centroid.distance(target_proj)
    except (ValueError, RuntimeError):
        distances = gdf_mapped.geometry.centroid.distance(target_pt)

    nearest_idx = distances.idxmin()
    return str(gdf_mapped.loc[nearest_idx, "GEOID"])


def build_spillover_spatial_lookup(gdf_mapped: gpd.GeoDataFrame | None) -> dict[str, Any]:
    """Build an O(1) string-GEOID position map and STRtree spatial index for spillover queries."""
    if gdf_mapped is None or gdf_mapped.empty:
        return {
            "geoid_values": [],
            "geoid_to_pos": {},
            "sindex": None,
        }

    geoid_values = [str(val) for val in gdf_mapped["GEOID"].tolist()]
    geoid_to_pos: dict[str, int] = {}
    for pos, geoid in enumerate(geoid_values):
        geoid_to_pos.setdefault(geoid, pos)

    return {
        "geoid_values": geoid_values,
        "geoid_to_pos": geoid_to_pos,
        "sindex": gdf_mapped.sindex,
    }


def find_clicked_tract_geoid(
    gdf_mapped: gpd.GeoDataFrame | None,
    click_lat: float,
    click_lng: float,
) -> str | None:
    """Return the first GEOID whose geometry contains (click_lng, click_lat) via STRtree."""
    if gdf_mapped is None or gdf_mapped.empty or "GEOID" not in gdf_mapped.columns:
        return None
    if click_lat is None or click_lng is None:
        return None
    try:
        lat = float(click_lat)
        lng = float(click_lng)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(lat) and math.isfinite(lng)):
        return None

    sindex = gdf_mapped.sindex
    if sindex is None:
        return None

    click_point = Point(lng, lat)
    candidate_positions = sindex.query(click_point)
    if len(candidate_positions) == 0:
        return None

    sorted_positions = sorted(int(pos) for pos in candidate_positions)
    geoms = gdf_mapped.geometry
    geoids = gdf_mapped["GEOID"]
    for pos in sorted_positions:
        geom = geoms.iat[pos]
        if geom is not None and geom.contains(click_point):
            return str(geoids.iat[pos])
    return None


def extract_tract_osm_amenities(
    tract_infra: gpd.GeoDataFrame | None,
    active_geom: Any,
) -> list[str]:
    """Return sorted unique formatted OSM amenity labels intersecting active_geom via STRtree."""
    if (
        tract_infra is None
        or tract_infra.empty
        or active_geom is None
        or getattr(active_geom, "is_empty", False)
    ):
        return []

    sindex = tract_infra.sindex
    if sindex is None:
        return []

    matched_positions = sindex.query(active_geom, predicate="intersects")
    if len(matched_positions) == 0:
        return []

    cols = [col for col in ("amenity", "healthcare", "shop") if col in tract_infra.columns]
    if not cols:
        return []

    local_infra = tract_infra.iloc[matched_positions]
    col_lists = [local_infra[col].tolist() for col in cols]
    detected: set[str] = set()
    for values in zip(*col_lists, strict=False):
        for val in values:
            if pd.notna(val):
                text = str(val)
                if text:
                    detected.add(text.replace("_", " ").title())
                    break
    return sorted(detected)


def build_permit_heatmap_points(
    gdf_permits: gpd.GeoDataFrame | None,
) -> list[list[Any]]:
    """Build Folium HeatMap [lat, lng, cost] rows using vectorized column extraction."""
    if gdf_permits is None or gdf_permits.empty or "cost" not in gdf_permits.columns:
        return []

    geoms = gdf_permits.geometry
    valid_mask = pd.notna(geoms.to_numpy()) & ~geoms.is_empty.to_numpy()
    gdf_valid = gdf_permits if bool(valid_mask.all()) else gdf_permits.loc[valid_mask]
    if gdf_valid.empty:
        return []

    lats = gdf_valid.geometry.y.tolist()
    lngs = gdf_valid.geometry.x.tolist()
    costs = gdf_valid["cost"].tolist()
    return [[lat, lng, cost] for lat, lng, cost in zip(lats, lngs, costs, strict=False)]


TRADE_AREA_SCOPE_OPTIONS: tuple[str, ...] = (
    "Selected Tract",
    "1-Mile Ring",
    "3-Mile Ring",
    "5-Mile Ring",
)
TRADE_AREA_RING_RADIUS_METERS: dict[str, float] = {
    "1-Mile Ring": 1609.34,
    "3-Mile Ring": 4828.03,
    "5-Mile Ring": 8046.72,
}
TRADE_AREA_RING_RADIUS_MILES: dict[str, int] = {
    "1-Mile Ring": 1,
    "3-Mile Ring": 3,
    "5-Mile Ring": 5,
}


def compute_trade_area_catchment(
    gdf_mapped: gpd.GeoDataFrame | None,
    primary_geoid: str,
    scope_label: str = "Selected Tract",
    spatial_lookup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute baseline trade-area ring geometry and intersecting tract GEOIDs via STRtree.

    Independent of anchor deployment and spillover halos so planners can inspect 1-, 3-,
    and 5-mile catchments around any candidate tract before deploying an anchor.
    """
    primary_geoid_str = str(primary_geoid)
    normalized_scope = scope_label if scope_label in TRADE_AREA_SCOPE_OPTIONS else "Selected Tract"
    radius_m = float(TRADE_AREA_RING_RADIUS_METERS.get(normalized_scope, 0.0))
    radius_miles = int(TRADE_AREA_RING_RADIUS_MILES.get(normalized_scope, 0))
    is_ring = radius_m > 0.0

    result: dict[str, Any] = {
        "scope_label": normalized_scope,
        "is_ring": is_ring,
        "radius_miles": radius_miles,
        "radius_m": radius_m,
        "ring_geometry": None,
        "intersecting_geoids": [],
        "neighbor_geoids": [],
        "tract_count": 0,
        "error": None,
    }
    if gdf_mapped is None or gdf_mapped.empty:
        return result

    lookup = (
        spatial_lookup if spatial_lookup is not None else build_spillover_spatial_lookup(gdf_mapped)
    )
    geoid_to_pos: dict[str, int] = lookup["geoid_to_pos"]
    geoid_values: list[str] = lookup["geoid_values"]
    sindex = lookup["sindex"]

    primary_pos = geoid_to_pos.get(primary_geoid_str)
    if primary_pos is None:
        return result

    if not is_ring:
        result.update(
            {
                "intersecting_geoids": [primary_geoid_str],
                "neighbor_geoids": [],
                "tract_count": 1,
            }
        )
        return result

    active_tract_geom = gdf_mapped.iloc[[primary_pos]]
    try:
        if active_tract_geom.crs is None:
            active_tract_geom = active_tract_geom.set_crs(epsg=4326)
        target_geom_3857 = active_tract_geom.to_crs(epsg=3857).geometry.iloc[0]
        ring_geom_4326 = (
            gpd.GeoSeries([target_geom_3857], crs="EPSG:3857")
            .buffer(radius_m)
            .to_crs(epsg=4326)
            .iloc[0]
        )
        if sindex is None:
            intersecting_geoids = [primary_geoid_str]
        else:
            matched_positions = sindex.query(ring_geom_4326, predicate="intersects")
            ordered = [geoid_values[pos] for pos in sorted(int(pos) for pos in matched_positions)]
            if primary_geoid_str not in ordered:
                ordered.insert(0, primary_geoid_str)
            intersecting_geoids = list(dict.fromkeys(ordered))

        neighbor_geoids = [g for g in intersecting_geoids if g != primary_geoid_str]
        result.update(
            {
                "ring_geometry": ring_geom_4326,
                "intersecting_geoids": intersecting_geoids,
                "neighbor_geoids": neighbor_geoids,
                "tract_count": len(intersecting_geoids),
                "error": None,
            }
        )
    except (GEOSException, ValueError, RuntimeError, AttributeError, TypeError) as exc:
        result.update(
            {
                "ring_geometry": None,
                "intersecting_geoids": [primary_geoid_str],
                "neighbor_geoids": [],
                "tract_count": 1,
                "error": (
                    "Unable to compute the trade-area catchment ring for the selected tract geometry "
                    f"({exc.__class__.__name__}). Showing selected tract only."
                ),
            }
        )
    return result


def compute_spillover_halo(
    gdf_mapped: gpd.GeoDataFrame,
    primary_geoid: str,
    anchors: list[str],
    spatial_lookup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute topology zone type, halo radius, and intersecting spillover tract GEOIDs."""
    result = {
        "base_radius_m": 0,
        "halo_radius_m": 0.0,
        "halo_radius_miles": 0.0,
        "zone_type": "Unknown",
        "spillover_geoids": [],
        "error": None,
    }
    if not anchors or gdf_mapped is None or gdf_mapped.empty:
        return result

    base_radius_m = 0
    for anchor in anchors:
        if "Large" in anchor:
            base_radius_m = max(base_radius_m, 8046)
        elif "Medium" in anchor:
            base_radius_m = max(base_radius_m, 3218)
        elif "Small" in anchor:
            base_radius_m = max(base_radius_m, 1609)

    if base_radius_m <= 0:
        return result

    lookup = (
        spatial_lookup if spatial_lookup is not None else build_spillover_spatial_lookup(gdf_mapped)
    )
    geoid_to_pos: dict[str, int] = lookup["geoid_to_pos"]
    geoid_values: list[str] = lookup["geoid_values"]
    sindex = lookup["sindex"]

    primary_geoid_str = str(primary_geoid)
    primary_pos = geoid_to_pos.get(primary_geoid_str)
    if primary_pos is None:
        return result

    active_tract_geom = gdf_mapped.iloc[[primary_pos]]

    try:
        target_geom_3857 = active_tract_geom.to_crs(epsg=3857).geometry.iloc[0]
        tract_area_sqkm = target_geom_3857.area / 1e6
        if tract_area_sqkm < 2.0:
            zone_type, multiplier = "Dense Urban", 0.70
        elif tract_area_sqkm < 10.0:
            zone_type, multiplier = "Suburban", 1.0
        elif tract_area_sqkm < 50.0:
            zone_type, multiplier = "Exurban / Rural", 2.0
        else:
            zone_type, multiplier = "Deep Rural", 4.0

        halo_radius_m = base_radius_m * multiplier
        halo_radius_miles = round(halo_radius_m / 1609.34, 1)
        buffer_4326 = (
            gpd.GeoSeries([target_geom_3857], crs="EPSG:3857")
            .buffer(halo_radius_m)
            .to_crs(epsg=4326)
            .iloc[0]
        )
        if sindex is None:
            spillover_geoids: list[str] = []
        else:
            matched_positions = sindex.query(buffer_4326, predicate="intersects")
            spillover_geoids = [
                geoid_values[pos]
                for pos in sorted(int(pos) for pos in matched_positions)
                if geoid_values[pos] != primary_geoid_str
            ]
        result.update(
            {
                "base_radius_m": base_radius_m,
                "halo_radius_m": halo_radius_m,
                "halo_radius_miles": halo_radius_miles,
                "zone_type": zone_type,
                "spillover_geoids": spillover_geoids,
                "error": None,
            }
        )
    except (GEOSException, ValueError, RuntimeError, AttributeError, TypeError) as exc:
        result["error"] = (
            "Unable to compute the spatial spillover halo for the selected tract geometry "
            f"({exc.__class__.__name__}). Neighboring spillover tracts are temporarily unavailable."
        )
        return result

    return result


def compute_multi_tract_spillover(
    gdf_mapped: gpd.GeoDataFrame,
    tract_modifications: dict[str, list[str]],
    spatial_lookup: dict[str, Any] | None = None,
    precomputed_halos: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[str], list[str]]:
    """Return (simulated_geoids, spillover_geoids) across all tracts with deployed anchors."""
    simulated_geoids = [str(g) for g, mods in tract_modifications.items() if mods]
    simulated_set = set(simulated_geoids)
    halo_set: set[str] = set()
    precomputed = precomputed_halos or {}

    needs_compute = [geoid for geoid in simulated_geoids if geoid not in precomputed]
    lookup = spatial_lookup
    if lookup is None and needs_compute and gdf_mapped is not None and not gdf_mapped.empty:
        lookup = build_spillover_spatial_lookup(gdf_mapped)

    for geoid in simulated_geoids:
        cached_halo = precomputed.get(geoid)
        if isinstance(cached_halo, dict) and "spillover_geoids" in cached_halo:
            halo_info = cached_halo
        else:
            halo_info = compute_spillover_halo(
                gdf_mapped,
                geoid,
                tract_modifications.get(geoid, []),
                spatial_lookup=lookup,
            )
        for neighbor in halo_info["spillover_geoids"]:
            if neighbor not in simulated_set:
                halo_set.add(neighbor)
    return sorted(simulated_set), sorted(halo_set)


def get_memoized_spillover_results(
    session_state: MutableMapping[str, Any],
    gdf_mapped: gpd.GeoDataFrame,
    dataset_timestamp: str | None,
    primary_geoid: str,
    tract_modifications: Mapping[str, list[str]],
    spatial_lookup: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Memoize active and multi-tract spillover computations in session_state.

    Keyed by dataset load timestamp, primary_geoid, and a canonical tuple of
    active tract modifications so unrelated widget interactions perform zero
    redundant spatial queries and primary_geoid is never buffered twice.
    """
    primary_str = str(primary_geoid)
    canonical_mods = tuple(
        (str(geoid), tuple(mods))
        for geoid, mods in sorted(tract_modifications.items(), key=lambda item: str(item[0]))
        if mods
    )
    memo_key = (dataset_timestamp, primary_str, canonical_mods)

    if (
        session_state.get("_spillover_memo_key") == memo_key
        and "_spillover_memo_value" in session_state
    ):
        return session_state["_spillover_memo_value"]

    active_mods = list(tract_modifications.get(primary_str, []))
    active_halo = compute_spillover_halo(
        gdf_mapped,
        primary_str,
        active_mods,
        spatial_lookup=spatial_lookup,
    )
    precomputed_halos = {primary_str: active_halo} if active_mods else None
    all_simulated_geoids, all_spillover_geoids = compute_multi_tract_spillover(
        gdf_mapped,
        dict(tract_modifications),
        spatial_lookup=spatial_lookup,
        precomputed_halos=precomputed_halos,
    )
    result = (active_halo, all_simulated_geoids, all_spillover_geoids)
    session_state["_spillover_memo_key"] = memo_key
    session_state["_spillover_memo_value"] = result
    return result


def filter_counterfactual_tracts(
    gdf_mapped: gpd.GeoDataFrame,
    simulated_geoids: list[str],
    spillover_geoids: list[str],
    focus_mode: str,
) -> tuple[gpd.GeoDataFrame, bool]:
    """Filter tracts for Counterfactual Simulation mode.

    Returns (filtered_gdf, used_fallback_all) where used_fallback_all is True when
    no anchors have been deployed yet and the full map is shown so the user can pick a tract.
    """
    if focus_mode == "All Tracts (Highlight Simulated)":
        return gdf_mapped, False
    if not simulated_geoids:
        return gdf_mapped, True

    geoid_series = gdf_mapped["GEOID"].astype(str)
    if focus_mode == "Modified Tracts Only":
        return gdf_mapped[geoid_series.isin(simulated_geoids)], False

    target_ids = set(simulated_geoids) | set(spillover_geoids)
    return gdf_mapped[geoid_series.isin(target_ids)], False


DEFAULT_LOCAL_CAPTURE = 0.40
DEFAULT_HALO_CAPTURE = 0.60
DEFAULT_HALO_TAX_RATIO = 0.35
DEFAULT_MULTIPLIER_SCALE = 1.0
MIN_MULTIPLIER_SCALE = 0.5
MAX_MULTIPLIER_SCALE = 2.0
MIN_LOCAL_CAPTURE = 0.10
MAX_LOCAL_CAPTURE = 0.90
SENSITIVITY_LOW_FACTOR = 0.8
SENSITIVITY_BASE_FACTOR = 1.0
SENSITIVITY_HIGH_FACTOR = 1.2

DEFAULT_ABATEMENT_PCT = 0.0
MIN_ABATEMENT_PCT = 0.0
MAX_ABATEMENT_PCT = 100.0
DEFAULT_ABATEMENT_YEARS = 0
MIN_ABATEMENT_YEARS = 0
MAX_ABATEMENT_YEARS = 20
DEFAULT_JOB_GRANT_TOTAL = 0.0
DEFAULT_INFRASTRUCTURE_OUTLAY = 0.0
FISCAL_ROI_HORIZON_YEARS = 10

# Stylized BEA / RIMS-II Pennsylvania regional per-job coefficients for secondary channels.
# Guarantees 0 < Labor Income <= Value Added (GDP) <= Economic Output across all channels.
INDIRECT_LABOR_INCOME_PER_JOB = 68_000.0
INDIRECT_VALUE_ADDED_PER_JOB = 112_000.0
INDIRECT_ECONOMIC_OUTPUT_PER_JOB = 205_000.0
INDUCED_LABOR_INCOME_PER_JOB = 48_000.0
INDUCED_VALUE_ADDED_PER_JOB = 82_000.0
INDUCED_ECONOMIC_OUTPUT_PER_JOB = 142_000.0


def _parse_finite_float(value: Any) -> float | None:
    """Return a finite float or None if value is missing or non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def sanitize_tract_overrides(overrides: dict[str, Any] | None) -> dict[str, float]:
    """Validate and clamp per-tract override inputs to safe numeric bounds."""
    if not isinstance(overrides, dict):
        return {}

    cleaned: dict[str, float] = {}

    capex_val = _parse_finite_float(overrides.get("capex"))
    if capex_val is not None:
        cleaned["capex"] = round(max(0.0, capex_val), 4)

    direct_val = _parse_finite_float(overrides.get("direct"))
    if direct_val is not None:
        cleaned["direct"] = max(0.0, direct_val)

    mult_val = _parse_finite_float(overrides.get("multiplier_scale"))
    if mult_val is not None:
        cleaned["multiplier_scale"] = round(
            min(MAX_MULTIPLIER_SCALE, max(MIN_MULTIPLIER_SCALE, mult_val)), 4
        )

    local_cap_val = _parse_finite_float(overrides.get("local_capture"))
    if local_cap_val is not None:
        cleaned["local_capture"] = round(
            min(MAX_LOCAL_CAPTURE, max(MIN_LOCAL_CAPTURE, local_cap_val)), 4
        )

    halo_tax_val = _parse_finite_float(overrides.get("halo_tax_ratio"))
    if halo_tax_val is not None:
        cleaned["halo_tax_ratio"] = round(min(1.0, max(0.0, halo_tax_val)), 4)

    abatement_pct_val = _parse_finite_float(overrides.get("abatement_pct"))
    if abatement_pct_val is not None:
        cleaned["abatement_pct"] = round(
            min(MAX_ABATEMENT_PCT, max(MIN_ABATEMENT_PCT, abatement_pct_val)), 2
        )

    abatement_years_val = _parse_finite_float(overrides.get("abatement_years"))
    if abatement_years_val is not None:
        cleaned["abatement_years"] = round(
            min(MAX_ABATEMENT_YEARS, max(MIN_ABATEMENT_YEARS, abatement_years_val))
        )

    job_grant_val = _parse_finite_float(overrides.get("job_grant_total"))
    if job_grant_val is not None:
        cleaned["job_grant_total"] = round(max(0.0, job_grant_val), 2)

    infra_outlay_val = _parse_finite_float(overrides.get("infrastructure_outlay"))
    if infra_outlay_val is not None:
        cleaned["infrastructure_outlay"] = round(max(0.0, infra_outlay_val), 2)

    return cleaned


def summarize_incentive_fiscal_roi(
    annual_municipal_tax: float,
    total_public_outlay: float,
    horizon_years: int = FISCAL_ROI_HORIZON_YEARS,
) -> dict[str, float | None]:
    """Compute 10-year gross/net fiscal impact, BCR, public ROI %, and simple payback year.

    Guards against division by zero when total public outlay or annual municipal tax lift is zero.
    """
    annual_tax = max(0.0, float(annual_municipal_tax))
    outlay = max(0.0, float(total_public_outlay))
    gross_10yr = round(annual_tax * float(horizon_years), 2)
    net_10yr = round(gross_10yr - outlay, 2)

    if outlay > 0.0:
        benefit_cost_ratio: float | None = round(gross_10yr / outlay, 2)
        public_roi_pct: float | None = round((net_10yr / outlay) * 100.0, 2)
        simple_payback_years: float | None = (
            round(outlay / annual_tax, 2) if annual_tax > 0.0 else None
        )
    else:
        benefit_cost_ratio = None
        public_roi_pct = None
        simple_payback_years = None

    return {
        "gross_fiscal_impact_10yr": gross_10yr,
        "net_fiscal_impact_10yr": net_10yr,
        "benefit_cost_ratio": benefit_cost_ratio,
        "public_roi_pct": public_roi_pct,
        "simple_payback_years": simple_payback_years,
    }


def compute_preset_baseline_totals(anchors: Iterable[str]) -> dict[str, float]:
    """Return raw summed IO_MATRIX preset baselines for the provided anchors."""
    totals = {
        "capex": 0.0,
        "const": 0.0,
        "direct": 0.0,
        "indirect": 0.0,
        "induced": 0.0,
        "tax": 0.0,
        "retail": 0.0,
        "housing": 0.0,
        "labor_income": 0.0,
        "value_added": 0.0,
        "economic_output": 0.0,
        "tax_federal": 0.0,
        "tax_state": 0.0,
        "tax_county": 0.0,
        "tax_municipal": 0.0,
    }
    for anchor_name in anchors or ():
        if anchor_name in IO_MATRIX:
            entry = IO_MATRIX[anchor_name]
            totals["capex"] += float(entry["capex"])
            totals["const"] += float(entry["const"])
            totals["direct"] += float(entry["direct"])
            totals["indirect"] += float(entry["indirect"])
            totals["induced"] += float(entry["induced"])
            totals["tax"] += float(entry["tax"])
            totals["retail"] += float(entry["retail"])
            totals["housing"] += float(entry["housing"])
            totals["labor_income"] += float(entry["labor_income"])
            totals["value_added"] += float(entry["value_added"])
            totals["economic_output"] += float(entry["economic_output"])
            totals["tax_federal"] += float(entry["tax_federal"])
            totals["tax_state"] += float(entry["tax_state"])
            totals["tax_county"] += float(entry["tax_county"])
            totals["tax_municipal"] += float(entry["tax_municipal"])
    totals["capex"] = round(totals["capex"], 2)
    return totals


def compute_sensitivity_band(projection: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Compute Low (0.8x), Base (1.0x), and High (1.2x) sensitivity bands."""
    local_jobs = float(projection.get("primary_jobs_created", 0.0))
    halo_jobs = float(projection.get("halo_total_jobs", 0.0))
    host_tax = float(projection.get("tot_tax", 0.0))
    halo_tax = float(projection.get("halo_tax", 0.0))
    total_tax = host_tax + halo_tax
    total_labor_income = float(projection.get("total_labor_income", 0.0))
    total_value_added = float(projection.get("total_value_added", 0.0))
    total_economic_output = float(projection.get("total_economic_output", 0.0))
    total_multi_tier_tax = float(projection.get("total_multi_tier_tax", total_tax))

    def _band(base_val: float) -> dict[str, float]:
        return {
            "low": round(base_val * SENSITIVITY_LOW_FACTOR, 2),
            "base": round(base_val * SENSITIVITY_BASE_FACTOR, 2),
            "high": round(base_val * SENSITIVITY_HIGH_FACTOR, 2),
        }

    return {
        "local_jobs_created": _band(local_jobs),
        "halo_jobs": _band(halo_jobs),
        "host_tax_lift": _band(host_tax),
        "halo_tax_lift": _band(halo_tax),
        "total_annual_tax_lift": _band(total_tax),
        "total_labor_income": _band(total_labor_income),
        "total_value_added": _band(total_value_added),
        "total_economic_output": _band(total_economic_output),
        "total_multi_tier_tax_lift": _band(total_multi_tier_tax),
    }


def build_sensitivity_summary_df(
    projection: dict[str, Any],
    focus: str = "local",
) -> pd.DataFrame:
    """Build a compact Low / Base / High sensitivity table for UI display."""
    raw_band = projection.get("sensitivity_band")
    if isinstance(raw_band, dict) and "total_multi_tier_tax_lift" in raw_band:
        band = raw_band
    else:
        band = compute_sensitivity_band(projection)

    def _fmt_jobs(vals: dict[str, float]) -> tuple[str, str, str]:
        return (
            f"{round(vals['low']):,}",
            f"{round(vals['base']):,}",
            f"{round(vals['high']):,}",
        )

    def _fmt_dollars(vals: dict[str, float]) -> tuple[str, str, str]:
        return (
            f"${round(vals['low']):,}",
            f"${round(vals['base']):,}",
            f"${round(vals['high']):,}",
        )

    if focus == "halo":
        specs = [
            ("Halo Jobs", _fmt_jobs(band["halo_jobs"])),
            ("Local Jobs Created", _fmt_jobs(band["local_jobs_created"])),
            ("Halo Municipal Tax Lift", _fmt_dollars(band["halo_tax_lift"])),
            ("Total Annual Tax Lift", _fmt_dollars(band["total_annual_tax_lift"])),
            ("Total Labor Income", _fmt_dollars(band["total_labor_income"])),
            ("Total Value Added (GDP)", _fmt_dollars(band["total_value_added"])),
            ("Total Economic Output", _fmt_dollars(band["total_economic_output"])),
            ("Total Multi-Tier Tax Lift", _fmt_dollars(band["total_multi_tier_tax_lift"])),
        ]
    else:
        specs = [
            ("Local Jobs Created", _fmt_jobs(band["local_jobs_created"])),
            ("Halo Jobs", _fmt_jobs(band["halo_jobs"])),
            ("Host Municipal Tax Lift", _fmt_dollars(band["host_tax_lift"])),
            ("Total Annual Tax Lift", _fmt_dollars(band["total_annual_tax_lift"])),
            ("Total Labor Income", _fmt_dollars(band["total_labor_income"])),
            ("Total Value Added (GDP)", _fmt_dollars(band["total_value_added"])),
            ("Total Economic Output", _fmt_dollars(band["total_economic_output"])),
            ("Total Multi-Tier Tax Lift", _fmt_dollars(band["total_multi_tier_tax_lift"])),
        ]

    rows = [
        {
            "Metric": label,
            "Low (0.8x)": low_s,
            "Base (1.0x)": base_s,
            "High (1.2x)": high_s,
        }
        for label, (low_s, base_s, high_s) in specs
    ]
    return pd.DataFrame(rows)


def compute_tract_io_projection(
    geoid: str,
    row_data: Any,
    anchors: list[str],
    halo_info: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Input-Output (I-O) projections with optional inline calibration overrides."""
    base_j = float(
        row_data["baseline_jobs"]
        if "baseline_jobs" in row_data and pd.notna(row_data["baseline_jobs"])
        else row_data["C000_21"]
    )
    raw_home_val = (
        row_data["median_home_value"]
        if "median_home_value" in row_data
        else row_data.get("baseline_home_value", 0.0)
    )
    base_val = float(raw_home_val) if pd.notna(raw_home_val) and float(raw_home_val) > 0 else 0.0
    job_growth = int(row_data["job_growth"])
    high_wage_growth = int(row_data["high_wage_growth"])

    base_capex = 0.0
    base_const = 0
    base_direct = 0
    base_indirect = 0
    base_induced = 0
    base_tax = 0
    base_retail = 0
    base_housing_pct = 0.0
    base_labor_income = 0.0
    base_value_added = 0.0
    base_economic_output = 0.0
    base_tax_federal = 0.0
    base_tax_state = 0.0
    base_tax_county = 0.0
    base_tax_municipal = 0.0
    has_commercial = False
    has_transit = False
    max_build_years = 1
    job_categories = set()
    dream_flags: list[str] = []
    stretch_flags: list[str] = []
    plausible_flags: list[str] = []

    if anchors:
        for anchor_name in anchors:
            if ("Mega-Scale" in anchor_name or "High-Speed Rail" in anchor_name) and base_j < 1500:
                dream_flags.append(anchor_name)
            elif ("Regional" in anchor_name or "BRT" in anchor_name) and base_j < 500:
                stretch_flags.append(anchor_name)
            else:
                plausible_flags.append(anchor_name)

            if (
                "Mega-Scale Hospital" in anchor_name
                or "High-Speed Rail" in anchor_name
                or "Mega-Scale College" in anchor_name
                or "Mega-Scale Advanced Manufacturing" in anchor_name
                or "Mega-Scale Tech" in anchor_name
            ):
                max_build_years = max(max_build_years, 5)
            elif (
                "Regional-Scale Hospital" in anchor_name
                or "Smart Freight Corridor" in anchor_name
                or "BRT" in anchor_name
                or "Large / Enterprise" in anchor_name
            ):
                max_build_years = max(max_build_years, 3)
            elif (
                "Medium / Regional" in anchor_name
                or "Small / Community-Scale Hospital" in anchor_name
                or "University" in anchor_name
                or "Manufacturing" in anchor_name
            ):
                max_build_years = max(max_build_years, 2)

            if anchor_name in IO_MATRIX:
                if (
                    "Transit" in anchor_name
                    or "BRT" in anchor_name
                    or "Complete Streets" in anchor_name
                    or "Freight" in anchor_name
                ):
                    has_transit = True
                elif "Campus" in anchor_name or "Hospital" in anchor_name or "Hub" in anchor_name:
                    has_commercial = True

                if "Hospital" in anchor_name:
                    job_categories.update(
                        ["Clinical Healthcare", "Medical Admin", "Facilities Ops"]
                    )
                elif "Grocery" in anchor_name:
                    job_categories.update(["Retail Sales", "Inventory Mgt", "Customer Service"])
                elif "College" in anchor_name:
                    job_categories.update(["Higher Education", "Research", "Campus Admin"])
                elif "Fulfillment" in anchor_name:
                    job_categories.update(["Logistics", "Warehousing", "Supply Chain Ops"])
                elif "Bank" in anchor_name:
                    job_categories.update(["Financial Services", "Wealth Mgt", "Retail Banking"])
                elif "Childcare" in anchor_name:
                    job_categories.update(["Early Education", "Caregiving"])
                elif "Manufacturing" in anchor_name:
                    job_categories.update(["Precision Manufacturing", "Engineering", "Assembly"])
                elif "Tech" in anchor_name:
                    job_categories.update(["Software Engineering", "R&D", "Data Science"])
                elif (
                    "Transit" in anchor_name
                    or "BRT" in anchor_name
                    or "Rail" in anchor_name
                    or "Complete Streets" in anchor_name
                ):
                    job_categories.update(
                        ["Transit Operations", "Fleet Maintenance", "Civil Engineering"]
                    )

                d = IO_MATRIX[anchor_name]
                base_capex += d["capex"]
                base_const += d["const"]
                base_direct += d["direct"]
                base_indirect += d["indirect"]
                base_induced += d["induced"]
                base_tax += d["tax"]
                base_retail += d["retail"]
                base_housing_pct += d["housing"]
                base_labor_income += float(d["labor_income"])
                base_value_added += float(d["value_added"])
                base_economic_output += float(d["economic_output"])
                base_tax_federal += float(d["tax_federal"])
                base_tax_state += float(d["tax_state"])
                base_tax_county += float(d["tax_county"])
                base_tax_municipal += float(d["tax_municipal"])

    sanitized_overrides = sanitize_tract_overrides(overrides)
    multiplier_scale = sanitized_overrides.get("multiplier_scale", DEFAULT_MULTIPLIER_SCALE)
    local_capture = sanitized_overrides.get("local_capture", DEFAULT_LOCAL_CAPTURE)
    halo_capture = round(1.0 - local_capture, 10)
    halo_tax_ratio = sanitized_overrides.get("halo_tax_ratio", DEFAULT_HALO_TAX_RATIO)

    if "capex" in sanitized_overrides:
        tot_capex = float(sanitized_overrides["capex"])
        capex_ratio = (tot_capex / base_capex) if base_capex > 0 else 0.0
        tot_const = round(base_const * capex_ratio)
    else:
        tot_capex = float(base_capex)
        tot_const = int(base_const)

    if "direct" in sanitized_overrides:
        tot_direct_pre = float(sanitized_overrides["direct"])
        direct_ratio = (tot_direct_pre / base_direct) if base_direct > 0 else 0.0
    else:
        tot_direct_pre = float(base_direct)
        direct_ratio = 1.0 if base_direct > 0 else 0.0

    secondary_scale = direct_ratio * multiplier_scale
    if secondary_scale == 1.0:
        tot_indirect_pre = base_indirect
        tot_induced_pre = base_induced
        tot_retail_pre = base_retail
        tot_tax_pre = base_tax
        tot_housing_pre = base_housing_pct
        tot_tax_federal_pre = base_tax_federal
        tot_tax_state_pre = base_tax_state
        tot_tax_county_pre = base_tax_county
        tot_tax_municipal_pre = base_tax_municipal
    else:
        tot_indirect_pre = base_indirect * secondary_scale
        tot_induced_pre = base_induced * secondary_scale
        tot_retail_pre = base_retail * secondary_scale
        tot_tax_pre = base_tax * secondary_scale
        tot_housing_pre = base_housing_pct * secondary_scale
        tot_tax_federal_pre = base_tax_federal * secondary_scale
        tot_tax_state_pre = base_tax_state * secondary_scale
        tot_tax_county_pre = base_tax_county * secondary_scale
        tot_tax_municipal_pre = base_tax_municipal * secondary_scale

    synergy_active = has_commercial and has_transit
    synergy_multiplier = 1.25 if synergy_active else 1.0

    tot_direct = int(tot_direct_pre * synergy_multiplier)
    tot_indirect = int(tot_indirect_pre * synergy_multiplier)
    tot_induced = int(tot_induced_pre * synergy_multiplier)
    tot_retail = int(tot_retail_pre * synergy_multiplier)
    tot_tax = int(tot_tax_pre * synergy_multiplier)
    tot_housing_pct = tot_housing_pre * synergy_multiplier

    # Economic Indicators (Direct, Indirect, Induced, Total + Host/Halo split)
    direct_labor_income = round(base_labor_income * direct_ratio * synergy_multiplier, 2)
    direct_value_added = round(base_value_added * direct_ratio * synergy_multiplier, 2)
    direct_economic_output = round(base_economic_output * direct_ratio * synergy_multiplier, 2)

    indirect_labor_income = round(tot_indirect * INDIRECT_LABOR_INCOME_PER_JOB, 2)
    indirect_value_added = round(tot_indirect * INDIRECT_VALUE_ADDED_PER_JOB, 2)
    indirect_economic_output = round(tot_indirect * INDIRECT_ECONOMIC_OUTPUT_PER_JOB, 2)

    induced_employment_total = tot_induced + tot_retail
    induced_labor_income = round(induced_employment_total * INDUCED_LABOR_INCOME_PER_JOB, 2)
    induced_value_added = round(induced_employment_total * INDUCED_VALUE_ADDED_PER_JOB, 2)
    induced_economic_output = round(induced_employment_total * INDUCED_ECONOMIC_OUTPUT_PER_JOB, 2)

    total_labor_income = round(
        direct_labor_income + indirect_labor_income + induced_labor_income, 2
    )
    total_value_added = round(direct_value_added + indirect_value_added + induced_value_added, 2)
    total_economic_output = round(
        direct_economic_output + indirect_economic_output + induced_economic_output, 2
    )

    local_labor_income = round(
        direct_labor_income + (indirect_labor_income + induced_labor_income) * local_capture, 2
    )
    halo_labor_income = round((indirect_labor_income + induced_labor_income) * halo_capture, 2)
    local_value_added = round(
        direct_value_added + (indirect_value_added + induced_value_added) * local_capture, 2
    )
    halo_value_added = round((indirect_value_added + induced_value_added) * halo_capture, 2)
    local_economic_output = round(
        direct_economic_output
        + (indirect_economic_output + induced_economic_output) * local_capture,
        2,
    )
    halo_economic_output = round(
        (indirect_economic_output + induced_economic_output) * halo_capture, 2
    )

    # 4-Tier Fiscal Impacts (Host Municipal strictly aligned with tot_tax)
    host_tax_federal = int(tot_tax_federal_pre * synergy_multiplier)
    host_tax_state = int(tot_tax_state_pre * synergy_multiplier)
    host_tax_county = int(tot_tax_county_pre * synergy_multiplier)
    host_tax_municipal = int(tot_tax_municipal_pre * synergy_multiplier)
    host_tax_total = host_tax_federal + host_tax_state + host_tax_county + host_tax_municipal

    primary_indirect = tot_indirect * local_capture
    primary_induced = tot_induced * local_capture
    primary_retail = tot_retail * local_capture
    primary_jobs_created = tot_direct + primary_indirect + primary_induced + primary_retail
    primary_proj_jobs = base_j + primary_jobs_created
    primary_proj_val = base_val * (1 + tot_housing_pct)

    halo_indirect = tot_indirect * halo_capture
    halo_induced = tot_induced * halo_capture
    halo_retail = tot_retail * halo_capture
    halo_total_jobs = halo_indirect + halo_induced + halo_retail
    halo_tax = tot_tax * halo_tax_ratio

    halo_tax_federal = round(host_tax_federal * halo_tax_ratio, 2)
    halo_tax_state = round(host_tax_state * halo_tax_ratio, 2)
    halo_tax_county = round(host_tax_county * halo_tax_ratio, 2)
    halo_tax_municipal = round(host_tax_municipal * halo_tax_ratio, 2)
    halo_tax_total = round(
        halo_tax_federal + halo_tax_state + halo_tax_county + halo_tax_municipal, 2
    )

    total_tax_federal = round(host_tax_federal + halo_tax_federal, 2)
    total_tax_state = round(host_tax_state + halo_tax_state, 2)
    total_tax_county = round(host_tax_county + halo_tax_county, 2)
    total_tax_municipal = round(host_tax_municipal + halo_tax_municipal, 2)
    total_multi_tier_tax = round(host_tax_total + halo_tax_total, 2)

    # Public Incentive Package & 10-Year Net Fiscal ROI (netted against host municipal tax)
    abatement_pct = float(sanitized_overrides.get("abatement_pct", DEFAULT_ABATEMENT_PCT))
    abatement_years = int(sanitized_overrides.get("abatement_years", DEFAULT_ABATEMENT_YEARS))
    job_grant_total = float(sanitized_overrides.get("job_grant_total", DEFAULT_JOB_GRANT_TOTAL))
    infrastructure_outlay = float(
        sanitized_overrides.get("infrastructure_outlay", DEFAULT_INFRASTRUCTURE_OUTLAY)
    )
    abated_municipal_tax_total = round(
        float(host_tax_municipal) * (abatement_pct / 100.0) * abatement_years, 2
    )
    total_public_outlay = round(
        abated_municipal_tax_total + job_grant_total + infrastructure_outlay, 2
    )
    incentive_roi = summarize_incentive_fiscal_roi(
        annual_municipal_tax=float(host_tax_municipal),
        total_public_outlay=total_public_outlay,
    )

    halo_data = halo_info or {
        "zone_type": "Unknown",
        "halo_radius_miles": 0.0,
        "spillover_geoids": [],
    }

    result = {
        "geoid": str(geoid),
        "deployed_anchors": list(anchors),
        "baseline_jobs": int(base_j),
        "job_growth_16_21": job_growth,
        "high_wage_growth_16_21": high_wage_growth,
        "baseline_home_value": round(base_val, 2),
        "plausible_flags": plausible_flags,
        "stretch_flags": stretch_flags,
        "dream_flags": dream_flags,
        "synergy_active": synergy_active,
        "synergy_multiplier": synergy_multiplier,
        "multiplier_scale": multiplier_scale,
        "local_capture": local_capture,
        "halo_capture": halo_capture,
        "halo_tax_ratio": halo_tax_ratio,
        "preset_defaults": {
            "capex": round(base_capex, 2),
            "direct": int(base_direct),
            "multiplier_scale": DEFAULT_MULTIPLIER_SCALE,
            "local_capture": DEFAULT_LOCAL_CAPTURE,
            "halo_capture": DEFAULT_HALO_CAPTURE,
            "halo_tax_ratio": DEFAULT_HALO_TAX_RATIO,
            "abatement_pct": DEFAULT_ABATEMENT_PCT,
            "abatement_years": DEFAULT_ABATEMENT_YEARS,
            "job_grant_total": DEFAULT_JOB_GRANT_TOTAL,
            "infrastructure_outlay": DEFAULT_INFRASTRUCTURE_OUTLAY,
        },
        "overrides_applied": dict(sanitized_overrides),
        "max_build_years": max_build_years,
        "job_categories": sorted(job_categories),
        "tot_capex": round(tot_capex, 2),
        "tot_const": int(tot_const),
        "tot_direct": int(tot_direct),
        "tot_indirect": int(tot_indirect),
        "tot_induced": int(tot_induced),
        "tot_retail": int(tot_retail),
        "tot_tax": int(tot_tax),
        "tot_housing_pct": tot_housing_pct,
        "primary_indirect": primary_indirect,
        "primary_induced": primary_induced,
        "primary_retail": primary_retail,
        "primary_jobs_created": primary_jobs_created,
        "primary_proj_jobs": primary_proj_jobs,
        "primary_proj_val": primary_proj_val,
        "halo_indirect": halo_indirect,
        "halo_induced": halo_induced,
        "halo_retail": halo_retail,
        "halo_total_jobs": halo_total_jobs,
        "halo_tax": halo_tax,
        "halo_housing_pct": tot_housing_pct * halo_tax_ratio,
        "direct_labor_income": direct_labor_income,
        "indirect_labor_income": indirect_labor_income,
        "induced_labor_income": induced_labor_income,
        "total_labor_income": total_labor_income,
        "local_labor_income": local_labor_income,
        "halo_labor_income": halo_labor_income,
        "direct_value_added": direct_value_added,
        "indirect_value_added": indirect_value_added,
        "induced_value_added": induced_value_added,
        "total_value_added": total_value_added,
        "local_value_added": local_value_added,
        "halo_value_added": halo_value_added,
        "direct_economic_output": direct_economic_output,
        "indirect_economic_output": indirect_economic_output,
        "induced_economic_output": induced_economic_output,
        "total_economic_output": total_economic_output,
        "local_economic_output": local_economic_output,
        "halo_economic_output": halo_economic_output,
        "host_tax_federal": host_tax_federal,
        "host_tax_state": host_tax_state,
        "host_tax_county": host_tax_county,
        "host_tax_municipal": host_tax_municipal,
        "host_tax_total": host_tax_total,
        "halo_tax_federal": halo_tax_federal,
        "halo_tax_state": halo_tax_state,
        "halo_tax_county": halo_tax_county,
        "halo_tax_municipal": halo_tax_municipal,
        "halo_tax_total": halo_tax_total,
        "total_tax_federal": total_tax_federal,
        "total_tax_state": total_tax_state,
        "total_tax_county": total_tax_county,
        "total_tax_municipal": total_tax_municipal,
        "total_multi_tier_tax": total_multi_tier_tax,
        "abatement_pct": abatement_pct,
        "abatement_years": abatement_years,
        "job_grant_total": job_grant_total,
        "infrastructure_outlay": infrastructure_outlay,
        "abated_municipal_tax_total": abated_municipal_tax_total,
        "total_public_outlay": total_public_outlay,
        "gross_fiscal_impact_10yr": incentive_roi["gross_fiscal_impact_10yr"],
        "net_fiscal_impact_10yr": incentive_roi["net_fiscal_impact_10yr"],
        "benefit_cost_ratio": incentive_roi["benefit_cost_ratio"],
        "public_roi_pct": incentive_roi["public_roi_pct"],
        "simple_payback_years": incentive_roi["simple_payback_years"],
        "zone_type": halo_data.get("zone_type", "Unknown"),
        "halo_radius_miles": halo_data.get("halo_radius_miles", 0.0),
        "spillover_geoids": list(halo_data.get("spillover_geoids", [])),
    }
    result["sensitivity_band"] = compute_sensitivity_band(result)
    return result


def build_io_breakdown_df(projection: dict[str, Any]) -> pd.DataFrame:
    """Build DataFrame for the interactive I-O job breakdown chart."""
    rows = [
        {"Category": "Direct (Local)", "Projected Jobs": round(projection["tot_direct"], 1)},
        {
            "Category": "Indirect (Local)",
            "Projected Jobs": round(projection["primary_indirect"], 1),
        },
        {"Category": "Induced (Local)", "Projected Jobs": round(projection["primary_induced"], 1)},
        {
            "Category": "Retail/Service (Local)",
            "Projected Jobs": round(projection["primary_retail"], 1),
        },
        {
            "Category": "Spillover Halo (Regional)",
            "Projected Jobs": round(projection["halo_total_jobs"], 1),
        },
    ]
    return pd.DataFrame(rows).set_index("Category")


def build_halo_breakdown_df(projection: dict[str, Any]) -> pd.DataFrame:
    """Build DataFrame for the regional halo spillover job breakdown chart."""
    rows = [
        {
            "Spillover Channel": "Halo Indirect",
            "Projected Jobs": round(projection["halo_indirect"], 1),
        },
        {
            "Spillover Channel": "Halo Induced",
            "Projected Jobs": round(projection["halo_induced"], 1),
        },
        {
            "Spillover Channel": "Halo Retail / Dining",
            "Projected Jobs": round(projection["halo_retail"], 1),
        },
    ]
    return pd.DataFrame(rows).set_index("Spillover Channel")


def build_economic_indicator_summary_df(
    projection: dict[str, Any],
    scope: str = "combined",
) -> pd.DataFrame:
    """Build IMPLAN-style Economic Indicator Summary table by effect type.

    Args:
        projection: Projection dictionary returned by ``compute_tract_io_projection``.
        scope: ``"combined"`` (default) for Host + Halo totals
            (Direct, Indirect, Induced, Total), or ``"halo"`` for
            ``halo_capture``-scoped spillover totals (Indirect, Induced, Total).

    Returns:
        DataFrame indexed by ``Impact Type`` with columns
        ``Employment``, ``Labor Income ($)``, ``Value Added ($)``,
        and ``Economic Output ($)``.

    Raises:
        ValueError: If ``scope`` is not ``"combined"`` or ``"halo"``.
    """
    if scope not in ("combined", "halo"):
        raise ValueError(f"Unsupported scope: {scope!r}. Expected 'combined' or 'halo'.")

    if scope == "halo":
        halo_capture = float(projection.get("halo_capture", DEFAULT_HALO_CAPTURE))
        indirect_emp = round(float(projection.get("halo_indirect", 0.0)), 1)
        induced_emp = round(
            float(projection.get("halo_induced", 0.0)) + float(projection.get("halo_retail", 0.0)),
            1,
        )
        total_emp = round(float(projection.get("halo_total_jobs", indirect_emp + induced_emp)), 1)

        indirect_li = round(float(projection.get("indirect_labor_income", 0.0)) * halo_capture, 2)
        indirect_va = round(float(projection.get("indirect_value_added", 0.0)) * halo_capture, 2)
        indirect_eo = round(
            float(projection.get("indirect_economic_output", 0.0)) * halo_capture, 2
        )

        induced_li = round(float(projection.get("induced_labor_income", 0.0)) * halo_capture, 2)
        induced_va = round(float(projection.get("induced_value_added", 0.0)) * halo_capture, 2)
        induced_eo = round(float(projection.get("induced_economic_output", 0.0)) * halo_capture, 2)

        total_li = round(float(projection.get("halo_labor_income", indirect_li + induced_li)), 2)
        total_va = round(float(projection.get("halo_value_added", indirect_va + induced_va)), 2)
        total_eo = round(float(projection.get("halo_economic_output", indirect_eo + induced_eo)), 2)

        rows = [
            {
                "Impact Type": "Indirect",
                "Employment": indirect_emp,
                "Labor Income ($)": indirect_li,
                "Value Added ($)": indirect_va,
                "Economic Output ($)": indirect_eo,
            },
            {
                "Impact Type": "Induced",
                "Employment": induced_emp,
                "Labor Income ($)": induced_li,
                "Value Added ($)": induced_va,
                "Economic Output ($)": induced_eo,
            },
            {
                "Impact Type": "Total",
                "Employment": total_emp,
                "Labor Income ($)": total_li,
                "Value Added ($)": total_va,
                "Economic Output ($)": total_eo,
            },
        ]
        return pd.DataFrame(rows).set_index("Impact Type")

    direct_emp = round(float(projection.get("tot_direct", 0.0)), 1)
    indirect_emp = round(float(projection.get("tot_indirect", 0.0)), 1)
    induced_emp = round(
        float(projection.get("tot_induced", 0.0)) + float(projection.get("tot_retail", 0.0)),
        1,
    )
    total_emp = round(direct_emp + indirect_emp + induced_emp, 1)

    rows = [
        {
            "Impact Type": "Direct",
            "Employment": direct_emp,
            "Labor Income ($)": round(float(projection.get("direct_labor_income", 0.0)), 2),
            "Value Added ($)": round(float(projection.get("direct_value_added", 0.0)), 2),
            "Economic Output ($)": round(float(projection.get("direct_economic_output", 0.0)), 2),
        },
        {
            "Impact Type": "Indirect",
            "Employment": indirect_emp,
            "Labor Income ($)": round(float(projection.get("indirect_labor_income", 0.0)), 2),
            "Value Added ($)": round(float(projection.get("indirect_value_added", 0.0)), 2),
            "Economic Output ($)": round(float(projection.get("indirect_economic_output", 0.0)), 2),
        },
        {
            "Impact Type": "Induced",
            "Employment": induced_emp,
            "Labor Income ($)": round(float(projection.get("induced_labor_income", 0.0)), 2),
            "Value Added ($)": round(float(projection.get("induced_value_added", 0.0)), 2),
            "Economic Output ($)": round(float(projection.get("induced_economic_output", 0.0)), 2),
        },
        {
            "Impact Type": "Total",
            "Employment": total_emp,
            "Labor Income ($)": round(float(projection.get("total_labor_income", 0.0)), 2),
            "Value Added ($)": round(float(projection.get("total_value_added", 0.0)), 2),
            "Economic Output ($)": round(float(projection.get("total_economic_output", 0.0)), 2),
        },
    ]
    return pd.DataFrame(rows).set_index("Impact Type")


def build_fiscal_impact_summary_df(projection: dict[str, Any]) -> pd.DataFrame:
    """Build 4-Tier Fiscal Impact Summary table (Federal, State, County, Municipal, Total)."""
    host_fed = round(float(projection.get("host_tax_federal", 0.0)), 2)
    host_state = round(float(projection.get("host_tax_state", 0.0)), 2)
    host_county = round(float(projection.get("host_tax_county", 0.0)), 2)
    host_muni = round(
        float(projection.get("host_tax_municipal", projection.get("tot_tax", 0.0))), 2
    )
    host_total = round(host_fed + host_state + host_county + host_muni, 2)

    halo_fed = round(float(projection.get("halo_tax_federal", 0.0)), 2)
    halo_state = round(float(projection.get("halo_tax_state", 0.0)), 2)
    halo_county = round(float(projection.get("halo_tax_county", 0.0)), 2)
    halo_muni = round(
        float(projection.get("halo_tax_municipal", projection.get("halo_tax", 0.0))), 2
    )
    halo_total = round(halo_fed + halo_state + halo_county + halo_muni, 2)

    rows = [
        {
            "Tax Tier": "Federal",
            "Host Tract ($)": host_fed,
            "Regional Halo ($)": halo_fed,
            "Combined Total ($)": round(host_fed + halo_fed, 2),
        },
        {
            "Tax Tier": "State",
            "Host Tract ($)": host_state,
            "Regional Halo ($)": halo_state,
            "Combined Total ($)": round(host_state + halo_state, 2),
        },
        {
            "Tax Tier": "County",
            "Host Tract ($)": host_county,
            "Regional Halo ($)": halo_county,
            "Combined Total ($)": round(host_county + halo_county, 2),
        },
        {
            "Tax Tier": "Municipal",
            "Host Tract ($)": host_muni,
            "Regional Halo ($)": halo_muni,
            "Combined Total ($)": round(host_muni + halo_muni, 2),
        },
        {
            "Tax Tier": "Total",
            "Host Tract ($)": host_total,
            "Regional Halo ($)": halo_total,
            "Combined Total ($)": round(host_total + halo_total, 2),
        },
    ]
    return pd.DataFrame(rows).set_index("Tax Tier")


def build_incentive_roi_comparison_df(projection: dict[str, Any]) -> pd.DataFrame:
    """Build 10-Year Gross Fiscal Gain vs. Total Public Outlay DataFrame for accessible charting."""
    gross_10yr = round(
        float(
            projection.get(
                "gross_fiscal_impact_10yr",
                float(projection.get("host_tax_municipal", projection.get("tot_tax", 0.0)))
                * FISCAL_ROI_HORIZON_YEARS,
            )
        ),
        2,
    )
    total_outlay = round(float(projection.get("total_public_outlay", 0.0)), 2)
    rows = [
        {"Component": "10-Year Gross Fiscal Gain", "Amount ($)": gross_10yr},
        {"Component": "Total Public Outlay", "Amount ($)": total_outlay},
    ]
    return pd.DataFrame(rows).set_index("Component")


def build_phase_timeline_df(projection: dict[str, Any]) -> pd.DataFrame:
    """Build multi-year phased workforce timeline DataFrame for Years 0 through Maturation."""
    max_build = int(projection["max_build_years"])
    tot_const = int(projection["tot_const"])
    tot_direct = int(projection["tot_direct"])
    secondary_stabilized = round(
        projection["primary_indirect"]
        + projection["primary_induced"]
        + projection["primary_retail"]
        + projection["halo_total_jobs"]
    )

    ramp_end = max_build + 3
    horizon_end = max_build + 6

    rows = []
    for yr in range(0, horizon_end + 1):
        if yr <= max_build:
            construction = tot_const
            direct = 0
            secondary = 0
        elif yr <= ramp_end:
            step = yr - max_build  # 1, 2, 3
            construction = 0
            direct = round(tot_direct * (step / 3.0))
            secondary = round(secondary_stabilized * (step / 4.0))
        else:
            construction = 0
            direct = tot_direct
            secondary = secondary_stabilized

        rows.append(
            {
                "Year": f"Year {yr:02d}",
                "Construction Jobs (Temporary)": construction,
                "Direct Permanent Jobs": direct,
                "Indirect, Induced & Halo Jobs": secondary,
            }
        )

    return pd.DataFrame(rows).set_index("Year")


def resolve_scenario_export_geoids(
    tract_modifications: dict[str, Iterable[str]] | None,
    selected_geoid: str,
    scope: str = "active",
) -> list[str]:
    """Resolve the sorted target GEOIDs included in a scenario export."""
    if scope == "all":
        if isinstance(tract_modifications, dict):
            target_geoids = sorted({str(g) for g, mods in tract_modifications.items() if mods})
        else:
            target_geoids = []
        if not target_geoids:
            target_geoids = [str(selected_geoid)]
    else:
        target_geoids = [str(selected_geoid)]
    return target_geoids


def build_scoped_tract_display_names(
    gdf_mapped: gpd.GeoDataFrame | None,
    target_geoids: Iterable[str],
    fallback_names: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a {GEOID: display_name} mapping restricted to target export GEOIDs."""
    targets = [str(g) for g in target_geoids]
    if not targets:
        return {}

    result: dict[str, str] = {}
    if isinstance(fallback_names, dict):
        for geoid in targets:
            if geoid in fallback_names:
                result[geoid] = str(fallback_names[geoid])

    missing = [geoid for geoid in targets if geoid not in result]
    if (
        missing
        and gdf_mapped is not None
        and not gdf_mapped.empty
        and "GEOID" in gdf_mapped.columns
        and "tract_display_name" in gdf_mapped.columns
    ):
        missing_set = set(missing)
        geoid_series = gdf_mapped["GEOID"].astype(str)
        matched = gdf_mapped.loc[geoid_series.isin(missing_set), ["GEOID", "tract_display_name"]]
        result.update(
            zip(
                matched["GEOID"].astype(str).tolist(),
                matched["tract_display_name"].astype(str).tolist(),
                strict=False,
            )
        )

    return result


def build_scenario_export_records(
    gdf_mapped: gpd.GeoDataFrame,
    tract_modifications: dict[str, list[str]],
    selected_geoid: str,
    selected_region: str,
    scope: str = "active",
    precomputed_halos: dict[str, dict[str, Any]] | None = None,
    precomputed_projections: dict[str, dict[str, Any]] | None = None,
    tract_input_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build exportable scenario records for either the active tract or all simulated tracts."""
    target_geoids = resolve_scenario_export_geoids(
        tract_modifications=tract_modifications,
        selected_geoid=selected_geoid,
        scope=scope,
    )

    spatial_lookup: dict[str, Any] | None = None
    geoid_to_pos: dict[str, int] | None = None
    records: list[dict[str, Any]] = []
    for geoid in target_geoids:
        proj = precomputed_projections.get(geoid) if precomputed_projections is not None else None
        if proj is None:
            if spatial_lookup is None:
                spatial_lookup = build_spillover_spatial_lookup(gdf_mapped)
                geoid_to_pos = spatial_lookup["geoid_to_pos"]
            row_pos = geoid_to_pos.get(geoid) if geoid_to_pos is not None else None
            if row_pos is None:
                continue
            row_data = gdf_mapped.iloc[row_pos]
            anchors = tract_modifications.get(geoid, [])
            halo_info = precomputed_halos.get(geoid) if precomputed_halos is not None else None
            if halo_info is None:
                halo_info = compute_spillover_halo(
                    gdf_mapped, geoid, anchors, spatial_lookup=spatial_lookup
                )
            geoid_overrides = (
                tract_input_overrides.get(geoid)
                if isinstance(tract_input_overrides, dict)
                else None
            )
            proj = compute_tract_io_projection(
                geoid,
                row_data,
                anchors,
                halo_info,
                overrides=geoid_overrides,
            )

        overrides_applied = proj.get("overrides_applied") or {}
        band = proj.get("sensitivity_band") or compute_sensitivity_band(proj)
        records.append(
            {
                "geoid": proj["geoid"],
                "region": selected_region,
                "deployed_anchors": proj["deployed_anchors"],
                "anchor_count": len(proj["deployed_anchors"]),
                "baseline_jobs": proj["baseline_jobs"],
                "job_growth_16_21": proj["job_growth_16_21"],
                "high_wage_growth_16_21": proj["high_wage_growth_16_21"],
                "baseline_home_value": proj["baseline_home_value"],
                "plausible_anchors": proj["plausible_flags"],
                "stretch_anchors": proj["stretch_flags"],
                "dream_anchors": proj["dream_flags"],
                "tod_synergy_active": proj["synergy_active"],
                "synergy_multiplier": proj["synergy_multiplier"],
                "overrides_active": bool(overrides_applied),
                "override_capex_millions": overrides_applied.get("capex"),
                "override_direct_jobs": overrides_applied.get("direct"),
                "multiplier_scale": proj.get("multiplier_scale", DEFAULT_MULTIPLIER_SCALE),
                "local_capture_share": proj.get("local_capture", DEFAULT_LOCAL_CAPTURE),
                "halo_capture_share": proj.get("halo_capture", DEFAULT_HALO_CAPTURE),
                "halo_tax_ratio": proj.get("halo_tax_ratio", DEFAULT_HALO_TAX_RATIO),
                "topology_zone_type": proj["zone_type"],
                "halo_radius_miles": proj["halo_radius_miles"],
                "spillover_tract_count": len(proj["spillover_geoids"]),
                "spillover_geoids": proj["spillover_geoids"],
                "capex_millions": proj["tot_capex"],
                "construction_jobs": proj["tot_const"],
                "direct_jobs": proj["tot_direct"],
                "local_indirect_jobs": round(proj["primary_indirect"], 2),
                "local_induced_jobs": round(proj["primary_induced"], 2),
                "local_retail_jobs": round(proj["primary_retail"], 2),
                "local_jobs_created": round(proj["primary_jobs_created"], 2),
                "projected_local_jobs": round(proj["primary_proj_jobs"], 2),
                "host_tax_lift": proj["tot_tax"],
                "housing_lift_pct": round(proj["tot_housing_pct"] * 100, 2),
                "projected_home_value": round(proj["primary_proj_val"], 2),
                "halo_indirect_jobs": round(proj["halo_indirect"], 2),
                "halo_induced_jobs": round(proj["halo_induced"], 2),
                "halo_retail_jobs": round(proj["halo_retail"], 2),
                "halo_total_jobs": round(proj["halo_total_jobs"], 2),
                "halo_tax_lift": round(proj["halo_tax"], 2),
                "halo_housing_lift_pct": round(proj["halo_housing_pct"] * 100, 2),
                "total_stabilized_jobs": int(
                    proj["primary_jobs_created"] + proj["halo_total_jobs"]
                ),
                "total_annual_tax_yield": round(proj["tot_tax"] + proj["halo_tax"], 2),
                "direct_labor_income": round(float(proj.get("direct_labor_income", 0.0)), 2),
                "indirect_labor_income": round(float(proj.get("indirect_labor_income", 0.0)), 2),
                "induced_labor_income": round(float(proj.get("induced_labor_income", 0.0)), 2),
                "total_labor_income": round(float(proj.get("total_labor_income", 0.0)), 2),
                "local_labor_income": round(float(proj.get("local_labor_income", 0.0)), 2),
                "halo_labor_income": round(float(proj.get("halo_labor_income", 0.0)), 2),
                "direct_value_added": round(float(proj.get("direct_value_added", 0.0)), 2),
                "indirect_value_added": round(float(proj.get("indirect_value_added", 0.0)), 2),
                "induced_value_added": round(float(proj.get("induced_value_added", 0.0)), 2),
                "total_value_added": round(float(proj.get("total_value_added", 0.0)), 2),
                "local_value_added": round(float(proj.get("local_value_added", 0.0)), 2),
                "halo_value_added": round(float(proj.get("halo_value_added", 0.0)), 2),
                "direct_economic_output": round(float(proj.get("direct_economic_output", 0.0)), 2),
                "indirect_economic_output": round(
                    float(proj.get("indirect_economic_output", 0.0)), 2
                ),
                "induced_economic_output": round(
                    float(proj.get("induced_economic_output", 0.0)), 2
                ),
                "total_economic_output": round(float(proj.get("total_economic_output", 0.0)), 2),
                "local_economic_output": round(float(proj.get("local_economic_output", 0.0)), 2),
                "halo_economic_output": round(float(proj.get("halo_economic_output", 0.0)), 2),
                "host_tax_federal": int(proj.get("host_tax_federal", 0)),
                "host_tax_state": int(proj.get("host_tax_state", 0)),
                "host_tax_county": int(proj.get("host_tax_county", 0)),
                "host_tax_municipal": int(proj.get("host_tax_municipal", proj["tot_tax"])),
                "host_tax_total": int(proj.get("host_tax_total", proj["tot_tax"])),
                "halo_tax_federal": round(float(proj.get("halo_tax_federal", 0.0)), 2),
                "halo_tax_state": round(float(proj.get("halo_tax_state", 0.0)), 2),
                "halo_tax_county": round(float(proj.get("halo_tax_county", 0.0)), 2),
                "halo_tax_municipal": round(
                    float(proj.get("halo_tax_municipal", proj["halo_tax"])), 2
                ),
                "halo_tax_total": round(float(proj.get("halo_tax_total", proj["halo_tax"])), 2),
                "total_tax_federal": round(float(proj.get("total_tax_federal", 0.0)), 2),
                "total_tax_state": round(float(proj.get("total_tax_state", 0.0)), 2),
                "total_tax_county": round(float(proj.get("total_tax_county", 0.0)), 2),
                "total_tax_municipal": round(
                    float(proj.get("total_tax_municipal", proj["tot_tax"] + proj["halo_tax"])), 2
                ),
                "total_multi_tier_tax_yield": round(
                    float(proj.get("total_multi_tier_tax", proj["tot_tax"] + proj["halo_tax"])), 2
                ),
                "abatement_pct": round(float(proj.get("abatement_pct", DEFAULT_ABATEMENT_PCT)), 2),
                "abatement_years": int(proj.get("abatement_years", DEFAULT_ABATEMENT_YEARS)),
                "job_grant_total": round(
                    float(proj.get("job_grant_total", DEFAULT_JOB_GRANT_TOTAL)), 2
                ),
                "infrastructure_outlay": round(
                    float(proj.get("infrastructure_outlay", DEFAULT_INFRASTRUCTURE_OUTLAY)), 2
                ),
                "abated_municipal_tax_total": round(
                    float(proj.get("abated_municipal_tax_total", 0.0)), 2
                ),
                "total_public_outlay": round(float(proj.get("total_public_outlay", 0.0)), 2),
                "gross_fiscal_impact_10yr": round(
                    float(
                        proj.get(
                            "gross_fiscal_impact_10yr",
                            float(proj.get("host_tax_municipal", proj["tot_tax"]))
                            * FISCAL_ROI_HORIZON_YEARS,
                        )
                    ),
                    2,
                ),
                "net_fiscal_impact_10yr": round(
                    float(
                        proj.get(
                            "net_fiscal_impact_10yr",
                            float(proj.get("host_tax_municipal", proj["tot_tax"]))
                            * FISCAL_ROI_HORIZON_YEARS,
                        )
                    ),
                    2,
                ),
                "benefit_cost_ratio": proj.get("benefit_cost_ratio"),
                "public_roi_pct": proj.get("public_roi_pct"),
                "simple_payback_years": proj.get("simple_payback_years"),
                "sensitivity_local_jobs_low": band["local_jobs_created"]["low"],
                "sensitivity_local_jobs_base": band["local_jobs_created"]["base"],
                "sensitivity_local_jobs_high": band["local_jobs_created"]["high"],
                "sensitivity_halo_jobs_low": band["halo_jobs"]["low"],
                "sensitivity_halo_jobs_base": band["halo_jobs"]["base"],
                "sensitivity_halo_jobs_high": band["halo_jobs"]["high"],
                "sensitivity_total_tax_low": band["total_annual_tax_lift"]["low"],
                "sensitivity_total_tax_base": band["total_annual_tax_lift"]["base"],
                "sensitivity_total_tax_high": band["total_annual_tax_lift"]["high"],
                "sensitivity_labor_income_low": band["total_labor_income"]["low"],
                "sensitivity_labor_income_base": band["total_labor_income"]["base"],
                "sensitivity_labor_income_high": band["total_labor_income"]["high"],
                "sensitivity_value_added_low": band["total_value_added"]["low"],
                "sensitivity_value_added_base": band["total_value_added"]["base"],
                "sensitivity_value_added_high": band["total_value_added"]["high"],
                "sensitivity_economic_output_low": band["total_economic_output"]["low"],
                "sensitivity_economic_output_base": band["total_economic_output"]["base"],
                "sensitivity_economic_output_high": band["total_economic_output"]["high"],
                "sensitivity_multi_tier_tax_low": band["total_multi_tier_tax_lift"]["low"],
                "sensitivity_multi_tier_tax_base": band["total_multi_tier_tax_lift"]["base"],
                "sensitivity_multi_tier_tax_high": band["total_multi_tier_tax_lift"]["high"],
                "max_build_years": proj["max_build_years"],
                "job_categories": proj["job_categories"],
            }
        )
    return records


CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_PLAIN_NEGATIVE_NUMBER_RE = re.compile(r"-\d+(?:\.\d+)?")
_EMBEDDED_NEWLINE_FORMULA_RE = re.compile(r"(\r\n|\r|\n)(?=[ ]*[=+\-@\t\r])")


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula triggers in CSV string cells.

    Non-string values (such as ``int`` and ``float``) and plain negative numeric
    strings (such as ``"-12.5"``) are preserved unchanged so numeric columns and
    deltas remain numeric in exported CSV files.
    """
    if not isinstance(value, str) or not value:
        return value

    sanitized = _EMBEDDED_NEWLINE_FORMULA_RE.sub(r"\1'", value)

    if _PLAIN_NEGATIVE_NUMBER_RE.fullmatch(sanitized):
        return sanitized

    stripped_spaces = sanitized.lstrip(" ")
    stripped_ws = sanitized.lstrip()
    if (
        sanitized.startswith(CSV_FORMULA_PREFIXES)
        or (stripped_spaces and stripped_spaces.startswith(CSV_FORMULA_PREFIXES))
        or (stripped_ws and stripped_ws.startswith(CSV_FORMULA_PREFIXES))
    ):
        return f"'{sanitized}"

    return sanitized


def sanitize_dataframe_for_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with string cells and headers neutralized for CSV export."""
    sanitized = df.copy()
    sanitized.columns = [sanitize_csv_cell(col) for col in sanitized.columns]
    for col in sanitized.columns:
        dtype = sanitized[col].dtype
        if pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            sanitized[col] = sanitized[col].map(sanitize_csv_cell)
    return sanitized


def export_scenario_csv(records: list[dict[str, Any]]) -> str:
    """Serialize scenario export records to a flat CSV string."""
    flat_rows = []
    for rec in records:
        flat = {}
        for key, val in rec.items():
            if isinstance(val, list):
                flat[key] = "; ".join(str(item) for item in val)
            else:
                flat[key] = val
        flat_rows.append(flat)
    return sanitize_dataframe_for_csv(pd.DataFrame(flat_rows)).to_csv(index=False)


def export_scenario_json(
    records: list[dict[str, Any]],
    selected_region: str,
    scope: str,
) -> str:
    """Serialize scenario export records with summary metadata to a JSON string."""
    payload = {
        "exported_at": datetime.now(UTC).isoformat(),
        "scope": scope,
        "selected_region": selected_region,
        "tract_count": len(records),
        "summary": {
            "total_capex_millions": round(sum(r["capex_millions"] for r in records), 2),
            "total_construction_jobs": int(sum(r["construction_jobs"] for r in records)),
            "total_local_jobs_created": round(sum(r["local_jobs_created"] for r in records), 2),
            "total_halo_jobs": round(sum(r["halo_total_jobs"] for r in records), 2),
            "total_stabilized_jobs": int(sum(r["total_stabilized_jobs"] for r in records)),
            "total_annual_tax_yield": round(sum(r["total_annual_tax_yield"] for r in records), 2),
            "total_labor_income": round(sum(r.get("total_labor_income", 0.0) for r in records), 2),
            "total_value_added": round(sum(r.get("total_value_added", 0.0) for r in records), 2),
            "total_economic_output": round(
                sum(r.get("total_economic_output", 0.0) for r in records), 2
            ),
            "total_tax_federal": round(sum(r.get("total_tax_federal", 0.0) for r in records), 2),
            "total_tax_state": round(sum(r.get("total_tax_state", 0.0) for r in records), 2),
            "total_tax_county": round(sum(r.get("total_tax_county", 0.0) for r in records), 2),
            "total_tax_municipal": round(
                sum(
                    r.get("total_tax_municipal", r.get("total_annual_tax_yield", 0.0))
                    for r in records
                ),
                2,
            ),
            "total_multi_tier_tax_yield": round(
                sum(
                    r.get("total_multi_tier_tax_yield", r.get("total_annual_tax_yield", 0.0))
                    for r in records
                ),
                2,
            ),
            "overrides_active_tract_count": sum(1 for r in records if r.get("overrides_active")),
            "sensitivity_band": {
                "local_jobs_created": {
                    "low": round(sum(r.get("sensitivity_local_jobs_low", 0.0) for r in records), 2),
                    "base": round(
                        sum(r.get("sensitivity_local_jobs_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_local_jobs_high", 0.0) for r in records), 2
                    ),
                },
                "halo_jobs": {
                    "low": round(sum(r.get("sensitivity_halo_jobs_low", 0.0) for r in records), 2),
                    "base": round(
                        sum(r.get("sensitivity_halo_jobs_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_halo_jobs_high", 0.0) for r in records), 2
                    ),
                },
                "total_annual_tax_lift": {
                    "low": round(sum(r.get("sensitivity_total_tax_low", 0.0) for r in records), 2),
                    "base": round(
                        sum(r.get("sensitivity_total_tax_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_total_tax_high", 0.0) for r in records), 2
                    ),
                },
                "total_labor_income": {
                    "low": round(
                        sum(r.get("sensitivity_labor_income_low", 0.0) for r in records), 2
                    ),
                    "base": round(
                        sum(r.get("sensitivity_labor_income_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_labor_income_high", 0.0) for r in records), 2
                    ),
                },
                "total_value_added": {
                    "low": round(
                        sum(r.get("sensitivity_value_added_low", 0.0) for r in records), 2
                    ),
                    "base": round(
                        sum(r.get("sensitivity_value_added_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_value_added_high", 0.0) for r in records), 2
                    ),
                },
                "total_economic_output": {
                    "low": round(
                        sum(r.get("sensitivity_economic_output_low", 0.0) for r in records), 2
                    ),
                    "base": round(
                        sum(r.get("sensitivity_economic_output_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_economic_output_high", 0.0) for r in records), 2
                    ),
                },
                "total_multi_tier_tax_lift": {
                    "low": round(
                        sum(r.get("sensitivity_multi_tier_tax_low", 0.0) for r in records), 2
                    ),
                    "base": round(
                        sum(r.get("sensitivity_multi_tier_tax_base", 0.0) for r in records), 2
                    ),
                    "high": round(
                        sum(r.get("sensitivity_multi_tier_tax_high", 0.0) for r in records), 2
                    ),
                },
            },
        },
        "tracts": records,
    }
    return json.dumps(payload, indent=2)


def _normalize_modifications_key(
    tract_modifications: dict[str, Iterable[str]] | None,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Return a canonical hashable representation of tract modifications."""
    if not isinstance(tract_modifications, dict):
        return ()
    items: list[tuple[str, tuple[str, ...]]] = []
    for geoid in sorted(tract_modifications.keys(), key=str):
        anchors = tract_modifications[geoid]
        if not anchors:
            continue
        cleaned = tuple(str(a) for a in anchors if str(a).strip())
        if cleaned:
            items.append((str(geoid), cleaned))
    return tuple(items)


def _normalize_overrides_key(
    tract_input_overrides: dict[str, dict[str, Any]] | None,
) -> tuple[tuple[str, tuple[tuple[str, float], ...]], ...]:
    """Return a canonical hashable representation of per-tract input overrides."""
    if not isinstance(tract_input_overrides, dict):
        return ()
    items: list[tuple[str, tuple[tuple[str, float], ...]]] = []
    for geoid in sorted(tract_input_overrides.keys(), key=str):
        cleaned = sanitize_tract_overrides(tract_input_overrides[geoid])
        if cleaned:
            items.append((str(geoid), tuple(sorted(cleaned.items()))))
    return tuple(items)


def get_memoized_scenario_exports(
    session_state: MutableMapping[str, Any],
    gdf_mapped: gpd.GeoDataFrame,
    tract_modifications: dict[str, list[str]],
    selected_geoid: str,
    selected_region: str,
    scope: str = "active",
    precomputed_halos: dict[str, dict[str, Any]] | None = None,
    precomputed_projections: dict[str, dict[str, Any]] | None = None,
    cache_state_key: str = "_scenario_export_payload_cache",
    tract_input_overrides: dict[str, dict[str, Any]] | None = None,
    tract_display_names: dict[str, str] | None = None,
    data_provenance: dict[str, Any] | None = None,
    include_html: bool = False,
) -> tuple[Any, ...]:
    """Return memoized scenario export payloads keyed by export inputs.

    Returns ``(records, csv_payload, json_payload)`` by default for backwards
    compatibility, or ``(records, csv_payload, json_payload, html_payload)``
    when ``include_html=True``. The HTML executive brief payload is always
    memoized inside ``session_state[cache_state_key]``.
    """
    target_geoids = resolve_scenario_export_geoids(
        tract_modifications=tract_modifications,
        selected_geoid=selected_geoid,
        scope=scope,
    )
    if isinstance(tract_display_names, dict):
        scoped_display_names: dict[str, str] | None = {
            geoid: str(tract_display_names[geoid])
            for geoid in target_geoids
            if geoid in tract_display_names
        }
        display_names_key = tuple(sorted(scoped_display_names.items()))
    else:
        scoped_display_names = None
        display_names_key = ()
    provenance_key = (
        tuple(sorted((str(k), str(v)) for k, v in data_provenance.items()))
        if isinstance(data_provenance, dict)
        else ()
    )
    cache_key = (
        str(scope),
        str(selected_region),
        str(selected_geoid),
        _normalize_modifications_key(tract_modifications),
        _normalize_overrides_key(tract_input_overrides),
        display_names_key,
        provenance_key,
    )
    cached = session_state.get(cache_state_key)
    if isinstance(cached, dict) and cached.get("key") == cache_key:
        if include_html:
            if "html_payload" not in cached:
                cached["html_payload"] = export_scenario_html_brief(
                    cached["records"],
                    selected_region=selected_region,
                    scope=scope,
                    tract_display_names=scoped_display_names,
                    data_provenance=data_provenance,
                )
            return (
                cached["records"],
                cached["csv_payload"],
                cached["json_payload"],
                cached["html_payload"],
            )
        return cached["records"], cached["csv_payload"], cached["json_payload"]

    records = build_scenario_export_records(
        gdf_mapped=gdf_mapped,
        tract_modifications=tract_modifications,
        selected_geoid=selected_geoid,
        selected_region=selected_region,
        scope=scope,
        precomputed_halos=precomputed_halos,
        precomputed_projections=precomputed_projections,
        tract_input_overrides=tract_input_overrides,
    )
    csv_payload = export_scenario_csv(records)
    json_payload = export_scenario_json(
        records,
        selected_region=selected_region,
        scope=scope,
    )
    html_payload = export_scenario_html_brief(
        records,
        selected_region=selected_region,
        scope=scope,
        tract_display_names=scoped_display_names,
        data_provenance=data_provenance,
    )
    session_state[cache_state_key] = {
        "key": cache_key,
        "records": records,
        "csv_payload": csv_payload,
        "json_payload": json_payload,
        "html_payload": html_payload,
    }
    if include_html:
        return records, csv_payload, json_payload, html_payload
    return records, csv_payload, json_payload


# ---------------------------------------------------------------------------
# Compact URL State Codec & Validation
# ---------------------------------------------------------------------------

MAX_URL_QUERY_LENGTH = 1800
MAX_MODS_PARAM_LENGTH = 4096
MAX_DECOMPRESSED_MODS_BYTES = 16384
MAX_MODS_ENTRIES = 200
MAX_URL_HYDRATION_WARNINGS = 20

ANALYSIS_MODE_OPTIONS: tuple[str, ...] = (
    "Full Spectrum View (All Tracts)",
    "Severely Disadvantaged Focus",
    "Turnaround Target Focus",
    "High-Growth Scaling Focus",
    "Counterfactual Simulation",
)

ANALYSIS_MODE_SLUGS: dict[str, str] = {
    "Full Spectrum View (All Tracts)": "full",
    "Severely Disadvantaged Focus": "disadvantaged",
    "Turnaround Target Focus": "turnaround",
    "High-Growth Scaling Focus": "growth",
    "Counterfactual Simulation": "simulation",
}
_SLUG_TO_ANALYSIS_MODE: dict[str, str] = {v: k for k, v in ANALYSIS_MODE_SLUGS.items()}

BASE_METRIC_OPTIONS: tuple[str, ...] = (
    "Total Job Growth (All Wages)",
    "High-Wage Job Growth (Exceeding $40k/yr)",
)

BASE_METRIC_SLUGS: dict[str, str] = {
    "Total Job Growth (All Wages)": "total",
    "High-Wage Job Growth (Exceeding $40k/yr)": "high_wage",
}
_SLUG_TO_BASE_METRIC: dict[str, str] = {v: k for k, v in BASE_METRIC_SLUGS.items()}

FEATURE_INDEX_BY_NAME: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_OPTIONS)}

URL_STATE_PARAM_KEYS: tuple[str, ...] = (
    "region",
    "tract",
    "mode",
    "metric",
    "anchors",
    "mods",
    "ovr",
    "sens",
    "scr",
    "sc",
    "sr",
    "sw",
    "sd",
    "smh",
    "sfo",
    "sol",
)

_SCREENER_URL_PARAM_KEYS: tuple[str, ...] = ("sr", "sc", "sw", "sd", "smh", "sfo", "sol", "scr")

_SCREENER_CRITERION_SHORT_KEYS: dict[str, str] = {
    "job_growth": "jg",
    "high_wage_growth": "hw",
    "baseline_jobs": "bj",
    "median_home_value": "hv",
}
_URL_SHORT_TO_SCREENER_KEY: dict[str, str] = {
    v: k for k, v in _SCREENER_CRITERION_SHORT_KEYS.items()
}

_SCREENER_DEFAULT_WEIGHTS: dict[str, float] = {
    "job_growth": 30.0,
    "high_wage_growth": 35.0,
    "baseline_jobs": 20.0,
    "median_home_value": 15.0,
}

_SCREENER_DEFAULT_DIRECTIONS: dict[str, str] = {
    "job_growth": "higher",
    "high_wage_growth": "higher",
    "baseline_jobs": "higher",
    "median_home_value": "lower",
}

_SCREENER_OVERLAY_LOGIC_LABELS: dict[str, str] = {
    "AND": "Match ALL active overlays (AND)",
    "ANY": "Match ANY active overlay (ANY)",
}

_OVERRIDE_URL_SHORT_KEYS: dict[str, str] = {
    "capex": "c",
    "direct": "d",
    "multiplier_scale": "m",
    "local_capture": "l",
    "halo_tax_ratio": "h",
    "abatement_pct": "ap",
    "abatement_years": "ay",
    "job_grant_total": "jg",
    "infrastructure_outlay": "io",
}
_URL_SHORT_TO_OVERRIDE_KEY: dict[str, str] = {v: k for k, v in _OVERRIDE_URL_SHORT_KEYS.items()}


def _format_url_float(value: float) -> str:
    """Format a finite float compactly without trailing zeroes or scientific notation."""
    formatted = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return formatted if formatted and formatted != "-0" else "0"


def _first_query_value(query_params: Mapping[str, Any], key: str) -> str | None:
    """Extract a single stripped string value from a query parameter mapping."""
    if key not in query_params:
        return None
    raw = query_params[key]
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if not raw:
            return None
        raw = raw[0]
    val = str(raw).strip()
    return val if val else None


def _encode_anchor_indices(anchors: Iterable[str]) -> list[int]:
    """Map valid IO_MATRIX anchor names to unique stable indices in FEATURE_OPTIONS."""
    indices: list[int] = []
    seen: set[int] = set()
    for anchor in anchors:
        name = str(anchor).strip()
        if name not in IO_MATRIX:
            continue
        idx = FEATURE_INDEX_BY_NAME.get(name)
        if idx is not None and idx not in seen:
            indices.append(idx)
            seen.add(idx)
    return indices


def _decode_anchor_tokens(tokens: Iterable[str]) -> tuple[list[str], list[str]]:
    """Decode anchor index tokens or full names, validating against IO_MATRIX."""
    valid: list[str] = []
    seen: set[str] = set()
    invalid: list[str] = []
    for raw_token in tokens:
        token = str(raw_token).strip()
        if not token:
            continue
        resolved: str | None = None
        if token.isdigit():
            idx = int(token)
            if 0 <= idx < len(FEATURE_OPTIONS):
                candidate = FEATURE_OPTIONS[idx]
                if candidate in IO_MATRIX:
                    resolved = candidate
        elif token in IO_MATRIX:
            resolved = token

        if resolved is None:
            invalid.append(token)
        elif resolved not in seen:
            valid.append(resolved)
            seen.add(resolved)
    return valid, invalid


def _compress_mods_payload(compact_text: str) -> str:
    """Compress a compact multi-tract string using zlib + URL-safe base64."""
    compressed = zlib.compress(compact_text.encode("utf-8"), level=9)
    b64 = base64.urlsafe_b64encode(compressed).decode("ascii").rstrip("=")
    return f"z:{b64}"


def _decompress_mods_payload(encoded: str) -> str:
    """Decompress a ``z:``-prefixed URL-safe base64 zlib payload with strict size bounds."""
    if len(encoded) > MAX_MODS_PARAM_LENGTH:
        raise ValueError("Encoded 'mods' parameter exceeds maximum allowed length.")
    body = encoded[2:]
    padding = "=" * (-len(body) % 4)
    raw_bytes = base64.urlsafe_b64decode((body + padding).encode("ascii"))
    decomp = zlib.decompressobj()
    data = decomp.decompress(raw_bytes, MAX_DECOMPRESSED_MODS_BYTES + 1)
    if (
        len(data) > MAX_DECOMPRESSED_MODS_BYTES
        or decomp.unconsumed_tail
        or decomp.unused_data
        or not decomp.eof
    ):
        raise ValueError("Decompressed 'mods' payload exceeds size limit or is invalid.")
    return data.decode("utf-8")


def encode_scenario_url_state(
    selected_region: str,
    selected_geoid: str,
    analysis_mode: str = ANALYSIS_MODE_OPTIONS[0],
    base_metric: str = BASE_METRIC_OPTIONS[0],
    tract_modifications: dict[str, list[str]] | None = None,
    max_length: int = MAX_URL_QUERY_LENGTH,
    tract_input_overrides: dict[str, dict[str, Any]] | None = None,
    show_sensitivity_band: bool = False,
    screener_enabled: bool = False,
    screener_counties: Iterable[str] | None = None,
    screener_numeric_ranges: Mapping[str, tuple[float | None, float | None]] | None = None,
    screener_weights: Mapping[str, float] | None = None,
    screener_directions: Mapping[str, str] | None = None,
    screener_include_missing_home_value: bool = True,
    screener_filter_by_overlays: bool = False,
    screener_overlay_logic: str = "AND",
) -> dict[str, Any]:
    """Encode active scenario and tract screener state into compact URL query parameters.

    Single-tract modifications on ``selected_geoid`` use ``anchors=1,26``;
    multi-tract portfolios use URL-safe compressed ``mods=z:...``.
    Sanitized per-tract calibration overrides are encoded in ``ovr`` and
    ``show_sensitivity_band=True`` is encoded as ``sens=1``.
    Non-default screener settings are encoded compactly in ``scr``, ``sc``,
    ``sr``, ``sw``, ``sd``, ``smh``, ``sfo``, and ``sol``.
    If the encoded query string exceeds ``max_length`` (default 1,800 chars),
    overrides, then non-default screener parameters, and finally portfolio
    modifications are omitted with an explicit truncation warning.
    """
    params: dict[str, str] = {}
    region_str = str(selected_region).strip()
    geoid_str = str(selected_geoid).strip()
    if region_str:
        params["region"] = region_str
    if geoid_str:
        params["tract"] = geoid_str

    mode_slug = ANALYSIS_MODE_SLUGS.get(str(analysis_mode).strip())
    if mode_slug and mode_slug != ANALYSIS_MODE_SLUGS[ANALYSIS_MODE_OPTIONS[0]]:
        params["mode"] = mode_slug

    metric_slug = BASE_METRIC_SLUGS.get(str(base_metric).strip())
    if metric_slug and metric_slug != BASE_METRIC_SLUGS[BASE_METRIC_OPTIONS[0]]:
        params["metric"] = metric_slug

    normalized_mods: dict[str, list[int]] = {}
    if isinstance(tract_modifications, dict):
        for g in sorted(tract_modifications.keys(), key=str):
            g_str = str(g).strip()
            if not g_str:
                continue
            idxs = _encode_anchor_indices(tract_modifications.get(g) or [])
            if idxs:
                normalized_mods[g_str] = idxs

    if len(normalized_mods) == 1 and geoid_str in normalized_mods:
        params["anchors"] = ",".join(str(i) for i in normalized_mods[geoid_str])
    elif normalized_mods:
        compact_parts = [
            f"{g}:{','.join(str(i) for i in idxs)}" for g, idxs in normalized_mods.items()
        ]
        compact_text = ";".join(compact_parts)
        compressed_val = _compress_mods_payload(compact_text)
        params["mods"] = (
            compressed_val if len(compressed_val) <= len(compact_text) else compact_text
        )

    normalized_overrides: dict[str, dict[str, float]] = {}
    if isinstance(tract_input_overrides, dict):
        for g in sorted(tract_input_overrides.keys(), key=str):
            g_str = str(g).strip()
            if not g_str:
                continue
            cleaned_ovr = sanitize_tract_overrides(tract_input_overrides.get(g))
            if cleaned_ovr:
                normalized_overrides[g_str] = cleaned_ovr

    if normalized_overrides:
        ovr_parts: list[str] = []
        for g, ovr in normalized_overrides.items():
            kv_pairs = [
                f"{short_key}={_format_url_float(ovr[field_name])}"
                for field_name, short_key in _OVERRIDE_URL_SHORT_KEYS.items()
                if field_name in ovr
            ]
            if kv_pairs:
                ovr_parts.append(f"{g}:{','.join(kv_pairs)}")
        if ovr_parts:
            compact_ovr = ";".join(ovr_parts)
            compressed_ovr = _compress_mods_payload(compact_ovr)
            params["ovr"] = (
                compressed_ovr if len(compressed_ovr) <= len(compact_ovr) else compact_ovr
            )

    if show_sensitivity_band:
        params["sens"] = "1"

    # Screener state (only non-default values are emitted)
    if screener_enabled:
        params["scr"] = "1"

    if screener_counties:
        norm_counties = sorted(
            {
                str(c).strip().zfill(3)
                for c in screener_counties
                if str(c).strip().isdigit() and 1 <= len(str(c).strip()) <= 3
            }
        )
        if norm_counties:
            params["sc"] = ",".join(norm_counties)

    if screener_numeric_ranges:
        range_parts: list[str] = []
        for crit_key, short_key in _SCREENER_CRITERION_SHORT_KEYS.items():
            bounds = screener_numeric_ranges.get(crit_key)
            if not bounds or len(bounds) != 2:
                continue
            lo_raw, hi_raw = bounds
            lo_val = _parse_finite_float(lo_raw) if lo_raw is not None else None
            hi_val = _parse_finite_float(hi_raw) if hi_raw is not None else None
            if lo_val is None and hi_val is None:
                continue
            if lo_val is not None and hi_val is not None and lo_val > hi_val:
                lo_val, hi_val = hi_val, lo_val
            lo_str = _format_url_float(lo_val) if lo_val is not None else ""
            hi_str = _format_url_float(hi_val) if hi_val is not None else ""
            range_parts.append(f"{short_key}:{lo_str}~{hi_str}")
        if range_parts:
            params["sr"] = ",".join(range_parts)

    if screener_weights:
        weight_parts: list[str] = []
        for crit_key, short_key in _SCREENER_CRITERION_SHORT_KEYS.items():
            if crit_key not in screener_weights:
                continue
            w_val = _parse_finite_float(screener_weights[crit_key])
            if w_val is None:
                continue
            clamped_w = max(0.0, min(100.0, w_val))
            if abs(clamped_w - _SCREENER_DEFAULT_WEIGHTS[crit_key]) > 1e-6:
                weight_parts.append(f"{short_key}:{_format_url_float(clamped_w)}")
        if weight_parts:
            params["sw"] = ",".join(weight_parts)

    if screener_directions:
        dir_parts: list[str] = []
        for crit_key, short_key in _SCREENER_CRITERION_SHORT_KEYS.items():
            if crit_key not in screener_directions:
                continue
            raw_dir = str(screener_directions[crit_key]).strip().lower()
            norm_dir = "lower" if raw_dir in ("l", "lower") else "higher"
            if norm_dir != _SCREENER_DEFAULT_DIRECTIONS[crit_key]:
                dir_parts.append(f"{short_key}:{'l' if norm_dir == 'lower' else 'h'}")
        if dir_parts:
            params["sd"] = ",".join(dir_parts)

    if not screener_include_missing_home_value:
        params["smh"] = "0"

    if screener_filter_by_overlays:
        params["sfo"] = "1"
        logic_upper = str(screener_overlay_logic or "AND").strip().upper()
        if logic_upper in ("ANY", "OR"):
            params["sol"] = "any"

    def _build_qs(p: dict[str, str]) -> str:
        encoded = urllib.parse.urlencode(p, safe=",:~")
        return f"?{encoded}" if encoded else ""

    query_string = _build_qs(params)
    truncated = False
    warning: str | None = None

    if len(query_string) > max_length:
        truncated = True
        dropped_ovr = params.pop("ovr", None) is not None
        query_string = _build_qs(params)

        dropped_screener = False
        if len(query_string) > max_length:
            for skey in _SCREENER_URL_PARAM_KEYS:
                if params.pop(skey, None) is not None:
                    dropped_screener = True
                    query_string = _build_qs(params)
                    if len(query_string) <= max_length:
                        break

        dropped_mods = False
        if len(query_string) > max_length:
            if params.pop("mods", None) is not None:
                dropped_mods = True
            if params.pop("anchors", None) is not None:
                dropped_mods = True
            query_string = _build_qs(params)

        omitted_labels: list[str] = []
        if dropped_ovr:
            omitted_labels.append("custom calibration overrides")
        if dropped_screener:
            omitted_labels.append("screener filters and weights")
        if dropped_mods:
            omitted_labels.append("portfolio anchors")

        if omitted_labels:
            if len(omitted_labels) == 1:
                omitted_phrase = omitted_labels[0]
            elif len(omitted_labels) == 2:
                omitted_phrase = f"{omitted_labels[0]} and {omitted_labels[1]}"
            else:
                omitted_phrase = f"{', '.join(omitted_labels[:-1])}, and {omitted_labels[-1]}"
            warning = (
                f"Omitted {omitted_phrase} because the shareable URL exceeds the "
                f"{max_length:,}-character limit. Use **Download Scenario JSON** to share the "
                "full scenario."
            )
        else:
            warning = (
                f"The current scenario exceeds the {max_length:,}-character shareable URL limit. "
                "Use **Download Scenario JSON** to share the full scenario."
            )

    return {
        "params": params,
        "query_string": query_string,
        "truncated": truncated,
        "warning": warning,
    }


def decode_scenario_url_state(
    query_params: Mapping[str, Any],
    valid_regions: Iterable[str],
    valid_geoids: Iterable[str] | None = None,
    default_region: str = "Pittsburgh",
    default_geoid: str = "42003020100",
) -> dict[str, Any]:
    """Decode and validate scenario state from URL query parameters.

    Malformed, unknown, or truncated values are ignored safely and reported in
    the returned ``warnings`` list without raising exceptions.
    """
    valid_region_list = [str(r) for r in valid_regions]
    valid_region_set = set(valid_region_list)
    valid_geoid_set = {str(g) for g in valid_geoids} if valid_geoids is not None else None

    fallback_region = (
        default_region
        if default_region in valid_region_set
        else (valid_region_list[0] if valid_region_list else default_region)
    )

    warnings: list[str] = []
    suppressed_warnings = 0

    def _add_warning(message: str) -> None:
        nonlocal suppressed_warnings
        if len(warnings) < MAX_URL_HYDRATION_WARNINGS:
            warnings.append(message)
        else:
            suppressed_warnings += 1

    has_params = any(k in query_params for k in URL_STATE_PARAM_KEYS)

    # 1. Region
    selected_region = fallback_region
    raw_region = _first_query_value(query_params, "region")
    if raw_region is not None:
        if raw_region in valid_region_set:
            selected_region = raw_region
        else:
            _add_warning(f"Ignored unrecognized region '{raw_region}'.")

    # 2. Active tract GEOID
    selected_geoid = str(default_geoid)
    geoid_from_url = False
    raw_tract = _first_query_value(query_params, "tract")
    if raw_tract is not None:
        if valid_geoid_set is not None and raw_tract not in valid_geoid_set:
            _add_warning(f"Ignored unknown tract GEOID '{raw_tract}'.")
        else:
            selected_geoid = raw_tract
            geoid_from_url = True

    # 3. Map objective (analysis_mode)
    analysis_mode = ANALYSIS_MODE_OPTIONS[0]
    raw_mode = _first_query_value(query_params, "mode")
    if raw_mode is not None:
        if raw_mode in _SLUG_TO_ANALYSIS_MODE:
            analysis_mode = _SLUG_TO_ANALYSIS_MODE[raw_mode]
        elif raw_mode in ANALYSIS_MODE_SLUGS:
            analysis_mode = raw_mode
        else:
            _add_warning(f"Ignored unrecognized map objective '{raw_mode}'.")

    # 4. Base heatmap metric
    base_metric = BASE_METRIC_OPTIONS[0]
    raw_metric = _first_query_value(query_params, "metric")
    if raw_metric is not None:
        if raw_metric in _SLUG_TO_BASE_METRIC:
            base_metric = _SLUG_TO_BASE_METRIC[raw_metric]
        elif raw_metric in BASE_METRIC_SLUGS:
            base_metric = raw_metric
        else:
            _add_warning(f"Ignored unrecognized base metric '{raw_metric}'.")

    # 5. Simulated anchors (single-tract `anchors` and/or multi-tract `mods`)
    tract_modifications: dict[str, list[str]] = {}
    raw_mods = _first_query_value(query_params, "mods")
    if raw_mods is not None:
        decoded_mods_text: str | None = None
        if raw_mods.startswith("z:"):
            try:
                decoded_mods_text = _decompress_mods_payload(raw_mods)
            except (binascii.Error, zlib.error, UnicodeDecodeError, ValueError):
                _add_warning("Ignored malformed or truncated multi-tract 'mods' parameter.")
        elif len(raw_mods.encode("utf-8")) > MAX_DECOMPRESSED_MODS_BYTES:
            _add_warning("Ignored oversized multi-tract 'mods' parameter.")
        else:
            decoded_mods_text = raw_mods

        if decoded_mods_text:
            entry_count = 0
            for raw_entry in decoded_mods_text.split(";"):
                entry = raw_entry.strip()
                if not entry:
                    continue
                if entry_count >= MAX_MODS_ENTRIES:
                    _add_warning(
                        f"Ignored remaining tract entries beyond the {MAX_MODS_ENTRIES}-entry "
                        "URL limit."
                    )
                    break
                entry_count += 1
                if ":" not in entry:
                    _add_warning(f"Ignored malformed tract entry '{entry}'.")
                    continue
                g_part, anchors_part = entry.split(":", 1)
                g_str = g_part.strip()
                if not g_str:
                    _add_warning(f"Ignored malformed tract entry '{entry}'.")
                    continue
                if valid_geoid_set is not None and g_str not in valid_geoid_set:
                    _add_warning(f"Ignored unknown tract GEOID '{g_str}'.")
                    continue
                valid_anchors, invalid_anchors = _decode_anchor_tokens(anchors_part.split(","))
                for bad in invalid_anchors:
                    _add_warning(f"Ignored unrecognized anchor '{bad}' for tract '{g_str}'.")
                if valid_anchors:
                    tract_modifications[g_str] = valid_anchors

    raw_anchors = _first_query_value(query_params, "anchors")
    if raw_anchors is not None:
        valid_anchors, invalid_anchors = _decode_anchor_tokens(raw_anchors.split(","))
        for bad in invalid_anchors:
            _add_warning(f"Ignored unrecognized anchor '{bad}'.")
        if valid_anchors:
            if valid_geoid_set is not None and selected_geoid not in valid_geoid_set:
                _add_warning(f"Ignored anchors for unknown tract GEOID '{selected_geoid}'.")
            else:
                tract_modifications[selected_geoid] = valid_anchors

    # 6. Per-tract calibration overrides (`ovr`)
    tract_input_overrides: dict[str, dict[str, float]] = {}
    raw_ovr = _first_query_value(query_params, "ovr")
    if raw_ovr is not None:
        decoded_ovr_text: str | None = None
        if raw_ovr.startswith("z:"):
            try:
                decoded_ovr_text = _decompress_mods_payload(raw_ovr)
            except (binascii.Error, zlib.error, UnicodeDecodeError, ValueError):
                _add_warning("Ignored malformed or truncated calibration 'ovr' parameter.")
        elif len(raw_ovr.encode("utf-8")) > MAX_DECOMPRESSED_MODS_BYTES:
            _add_warning("Ignored oversized calibration 'ovr' parameter.")
        else:
            decoded_ovr_text = raw_ovr

        if decoded_ovr_text:
            ovr_entry_count = 0
            for raw_entry in decoded_ovr_text.split(";"):
                entry = raw_entry.strip()
                if not entry:
                    continue
                if ovr_entry_count >= MAX_MODS_ENTRIES:
                    _add_warning(
                        f"Ignored remaining override entries beyond the {MAX_MODS_ENTRIES}-entry "
                        "URL limit."
                    )
                    break
                ovr_entry_count += 1
                if ":" not in entry:
                    _add_warning(f"Ignored malformed override entry '{entry}'.")
                    continue
                g_part, fields_part = entry.split(":", 1)
                g_str = g_part.strip()
                if not g_str:
                    _add_warning(f"Ignored malformed override entry '{entry}'.")
                    continue
                if valid_geoid_set is not None and g_str not in valid_geoid_set:
                    _add_warning(f"Ignored unknown tract GEOID '{g_str}' in overrides.")
                    continue
                raw_fields: dict[str, Any] = {}
                for raw_pair in fields_part.split(","):
                    pair = raw_pair.strip()
                    if not pair:
                        continue
                    if "=" not in pair:
                        _add_warning(
                            f"Ignored malformed override token '{pair}' for tract '{g_str}'."
                        )
                        continue
                    k_part, v_part = pair.split("=", 1)
                    k_clean = k_part.strip()
                    v_clean = v_part.strip()
                    canonical_key = _URL_SHORT_TO_OVERRIDE_KEY.get(
                        k_clean,
                        k_clean if k_clean in _OVERRIDE_URL_SHORT_KEYS else None,
                    )
                    if canonical_key is None:
                        _add_warning(
                            f"Ignored unrecognized override key '{k_clean}' for tract '{g_str}'."
                        )
                        continue
                    parsed_num = _parse_finite_float(v_clean)
                    if parsed_num is None:
                        _add_warning(
                            f"Ignored non-numeric override value '{v_clean}' for '{canonical_key}' "
                            f"in tract '{g_str}'."
                        )
                        continue
                    raw_fields[canonical_key] = parsed_num

                sanitized_ovr = sanitize_tract_overrides(raw_fields)
                if sanitized_ovr:
                    tract_input_overrides[g_str] = sanitized_ovr

    # 7. Sensitivity band display toggle (`sens`)
    show_sensitivity_band = False
    raw_sens = _first_query_value(query_params, "sens")
    if raw_sens is not None:
        sens_lower = raw_sens.lower()
        if sens_lower in ("1", "true", "yes", "on"):
            show_sensitivity_band = True
        elif sens_lower in ("0", "false", "no", "off"):
            show_sensitivity_band = False
        else:
            _add_warning(f"Ignored unrecognized sensitivity flag '{raw_sens}'.")

    # 8. Weighted tract screener state (`scr`, `sc`, `sr`, `sw`, `sd`, `smh`, `sfo`, `sol`)
    screener_enabled = False
    raw_scr = _first_query_value(query_params, "scr")
    if raw_scr is not None:
        scr_lower = raw_scr.lower()
        if scr_lower in ("1", "true", "yes", "on"):
            screener_enabled = True
        elif scr_lower in ("0", "false", "no", "off"):
            screener_enabled = False
        else:
            _add_warning(f"Ignored unrecognized screener flag '{raw_scr}'.")

    screener_counties: list[str] = []
    raw_sc = _first_query_value(query_params, "sc")
    if raw_sc is not None:
        seen_counties: set[str] = set()
        for raw_token in raw_sc.split(","):
            token = raw_token.strip()
            if not token:
                continue
            if token.isdigit() and 1 <= len(token) <= 3:
                cfp = token.zfill(3)
                if cfp not in seen_counties:
                    screener_counties.append(cfp)
                    seen_counties.add(cfp)
            else:
                _add_warning(f"Ignored invalid screener county code '{token}'.")

    screener_numeric_ranges: dict[str, tuple[float | None, float | None]] = {}
    raw_sr = _first_query_value(query_params, "sr")
    if raw_sr is not None:
        for raw_entry in raw_sr.split(","):
            entry = raw_entry.strip()
            if not entry:
                continue
            if ":" not in entry:
                _add_warning(f"Ignored malformed screener range '{entry}'.")
                continue
            k_part, range_part = entry.split(":", 1)
            k_clean = k_part.strip()
            canonical_key = _URL_SHORT_TO_SCREENER_KEY.get(
                k_clean,
                k_clean if k_clean in _SCREENER_CRITERION_SHORT_KEYS else None,
            )
            if canonical_key is None:
                _add_warning(f"Ignored unrecognized screener range criterion '{k_clean}'.")
                continue
            if "~" not in range_part:
                _add_warning(
                    f"Ignored malformed screener range bounds '{range_part}' for '{canonical_key}'."
                )
                continue
            lo_str, hi_str = range_part.split("~", 1)
            lo_str = lo_str.strip()
            hi_str = hi_str.strip()
            lo_val = _parse_finite_float(lo_str) if lo_str else None
            hi_val = _parse_finite_float(hi_str) if hi_str else None
            if (lo_str and lo_val is None) or (hi_str and hi_val is None):
                _add_warning(
                    f"Ignored non-numeric screener range '{range_part}' for '{canonical_key}'."
                )
                continue
            if lo_val is None and hi_val is None:
                _add_warning(f"Ignored empty screener range for '{canonical_key}'.")
                continue
            if lo_val is not None and hi_val is not None and lo_val > hi_val:
                _add_warning(
                    f"Ignored inverted screener range '{range_part}' for '{canonical_key}'."
                )
                continue
            screener_numeric_ranges[canonical_key] = (lo_val, hi_val)

    screener_weights: dict[str, float] = dict(_SCREENER_DEFAULT_WEIGHTS)
    raw_sw = _first_query_value(query_params, "sw")
    if raw_sw is not None:
        for raw_entry in raw_sw.split(","):
            entry = raw_entry.strip()
            if not entry:
                continue
            if ":" not in entry:
                _add_warning(f"Ignored malformed screener weight '{entry}'.")
                continue
            k_part, w_part = entry.split(":", 1)
            k_clean = k_part.strip()
            canonical_key = _URL_SHORT_TO_SCREENER_KEY.get(
                k_clean,
                k_clean if k_clean in _SCREENER_CRITERION_SHORT_KEYS else None,
            )
            if canonical_key is None:
                _add_warning(f"Ignored unrecognized screener weight criterion '{k_clean}'.")
                continue
            w_val = _parse_finite_float(w_part.strip())
            if w_val is None or w_val < 0.0 or w_val > 100.0:
                _add_warning(
                    f"Ignored invalid screener weight '{w_part.strip()}' for '{canonical_key}'."
                )
                continue
            screener_weights[canonical_key] = float(w_val)

    screener_directions: dict[str, str] = dict(_SCREENER_DEFAULT_DIRECTIONS)
    raw_sd = _first_query_value(query_params, "sd")
    if raw_sd is not None:
        for raw_entry in raw_sd.split(","):
            entry = raw_entry.strip()
            if not entry:
                continue
            if ":" not in entry:
                _add_warning(f"Ignored malformed screener direction '{entry}'.")
                continue
            k_part, d_part = entry.split(":", 1)
            k_clean = k_part.strip()
            canonical_key = _URL_SHORT_TO_SCREENER_KEY.get(
                k_clean,
                k_clean if k_clean in _SCREENER_CRITERION_SHORT_KEYS else None,
            )
            if canonical_key is None:
                _add_warning(f"Ignored unrecognized screener direction criterion '{k_clean}'.")
                continue
            d_clean = d_part.strip().lower()
            if d_clean in ("h", "higher"):
                screener_directions[canonical_key] = "higher"
            elif d_clean in ("l", "lower"):
                screener_directions[canonical_key] = "lower"
            else:
                _add_warning(
                    f"Ignored unrecognized screener direction '{d_part.strip()}' for '{canonical_key}'."
                )

    screener_include_missing_home_value = True
    raw_smh = _first_query_value(query_params, "smh")
    if raw_smh is not None:
        smh_lower = raw_smh.lower()
        if smh_lower in ("1", "true", "yes", "on"):
            screener_include_missing_home_value = True
        elif smh_lower in ("0", "false", "no", "off"):
            screener_include_missing_home_value = False
        else:
            _add_warning(f"Ignored unrecognized missing-home-value flag '{raw_smh}'.")

    screener_filter_by_overlays = False
    raw_sfo = _first_query_value(query_params, "sfo")
    if raw_sfo is not None:
        sfo_lower = raw_sfo.lower()
        if sfo_lower in ("1", "true", "yes", "on"):
            screener_filter_by_overlays = True
        elif sfo_lower in ("0", "false", "no", "off"):
            screener_filter_by_overlays = False
        else:
            _add_warning(f"Ignored unrecognized overlay-filter flag '{raw_sfo}'.")

    screener_overlay_logic = "AND"
    raw_sol = _first_query_value(query_params, "sol")
    if raw_sol is not None:
        sol_lower = raw_sol.lower()
        if sol_lower in ("and", "all"):
            screener_overlay_logic = "AND"
        elif sol_lower in ("any", "or"):
            screener_overlay_logic = "ANY"
        else:
            _add_warning(f"Ignored unrecognized overlay intersection logic '{raw_sol}'.")

    if suppressed_warnings > 0:
        warnings.append(f"Additional URL parameter warnings ({suppressed_warnings}) were omitted.")

    return {
        "has_params": has_params,
        "selected_region": selected_region,
        "selected_geoid": selected_geoid,
        "analysis_mode": analysis_mode,
        "base_metric": base_metric,
        "tract_modifications": tract_modifications,
        "tract_input_overrides": tract_input_overrides,
        "show_sensitivity_band": show_sensitivity_band,
        "screener_enabled": screener_enabled,
        "screener_counties": screener_counties,
        "screener_numeric_ranges": screener_numeric_ranges,
        "screener_weights": screener_weights,
        "screener_directions": screener_directions,
        "screener_include_missing_home_value": screener_include_missing_home_value,
        "screener_filter_by_overlays": screener_filter_by_overlays,
        "screener_overlay_logic": screener_overlay_logic,
        "warnings": warnings,
        "geoid_from_url": geoid_from_url,
    }


def apply_hydrated_screener_state(
    session_state: dict[str, Any],
    hydrated: Mapping[str, Any],
) -> None:
    """Populate Streamlit screener widget keys in ``session_state`` from decoded URL state."""
    session_state["screener_enabled"] = bool(hydrated.get("screener_enabled", False))
    session_state["screener_filter_by_overlays"] = bool(
        hydrated.get("screener_filter_by_overlays", False)
    )
    logic_key = str(hydrated.get("screener_overlay_logic", "AND")).strip().upper()
    session_state["screener_overlay_logic"] = _SCREENER_OVERLAY_LOGIC_LABELS.get(
        logic_key, _SCREENER_OVERLAY_LOGIC_LABELS["AND"]
    )
    session_state["screener_include_missing_hv"] = bool(
        hydrated.get("screener_include_missing_home_value", True)
    )

    counties = hydrated.get("screener_counties")
    if counties:
        session_state["screener_counties"] = list(counties)

    ranges = hydrated.get("screener_numeric_ranges") or {}
    for crit_key, bounds in ranges.items():
        if crit_key in _SCREENER_CRITERION_SHORT_KEYS and bounds is not None:
            session_state[f"screener_range_{crit_key}"] = bounds

    weights = hydrated.get("screener_weights") or {}
    for crit_key, default_w in _SCREENER_DEFAULT_WEIGHTS.items():
        w_val = weights.get(crit_key, default_w)
        session_state[f"screener_weight_{crit_key}"] = round(float(w_val))

    directions = hydrated.get("screener_directions") or {}
    for crit_key, default_d in _SCREENER_DEFAULT_DIRECTIONS.items():
        d_val = str(directions.get(crit_key, default_d)).strip().lower()
        session_state[f"screener_dir_{crit_key}"] = (
            "Lower is better" if d_val == "lower" else "Higher is better"
        )


def validate_hydrated_geoids(
    selected_geoid: str,
    tract_modifications: dict[str, list[str]],
    valid_geoids: Iterable[str],
    geoid_from_url: bool = False,
    tract_input_overrides: dict[str, dict[str, Any]] | None = None,
) -> (
    tuple[str | None, dict[str, list[str]], list[str]]
    | tuple[str | None, dict[str, list[str]], dict[str, dict[str, float]], list[str]]
):
    """Validate hydrated GEOIDs against ``gdf_mapped`` after dataset loading.

    When ``tract_input_overrides`` is provided (not ``None``), returns a 4-tuple
    ``(validated_geoid, validated_mods, validated_overrides, warnings)``.
    Legacy callers omitting ``tract_input_overrides`` receive the original 3-tuple.
    """
    valid_set = {str(g) for g in valid_geoids}
    warnings: list[str] = []

    validated_geoid: str | None = str(selected_geoid)
    if valid_set and validated_geoid not in valid_set:
        if geoid_from_url:
            warnings.append(f"Ignored unknown tract GEOID '{validated_geoid}'.")
        validated_geoid = None

    validated_mods: dict[str, list[str]] = {}
    for g, anchors in (tract_modifications or {}).items():
        g_str = str(g)
        if valid_set and g_str not in valid_set:
            if not (geoid_from_url and g_str == str(selected_geoid)):
                warnings.append(f"Ignored unknown tract GEOID '{g_str}' in simulated portfolio.")
            continue
        cleaned_anchors, bad_anchors = _decode_anchor_tokens(anchors or [])
        warnings.extend(
            f"Ignored unrecognized anchor '{bad}' for tract '{g_str}'." for bad in bad_anchors
        )
        if cleaned_anchors:
            validated_mods[g_str] = cleaned_anchors

    if tract_input_overrides is None:
        return validated_geoid, validated_mods, warnings

    validated_overrides: dict[str, dict[str, float]] = {}
    for g, raw_ovr in tract_input_overrides.items():
        g_str = str(g)
        if valid_set and g_str not in valid_set:
            if not (geoid_from_url and g_str == str(selected_geoid)):
                warnings.append(f"Ignored unknown tract GEOID '{g_str}' in calibration overrides.")
            continue
        cleaned_ovr = sanitize_tract_overrides(raw_ovr)
        if cleaned_ovr:
            validated_overrides[g_str] = cleaned_ovr

    return validated_geoid, validated_mods, validated_overrides, warnings


# ---------------------------------------------------------------------------
# Print-Ready HTML Executive Brief Builder
# ---------------------------------------------------------------------------


def _format_currency_compact(amount_dollars: float) -> str:
    """Format a dollar value cleanly for executive tables (e.g. $5.0M or $450,000)."""
    val = float(amount_dollars)
    if abs(val) >= 1_000_000:
        return f"${val / 1_000_000:,.1f}M"
    return f"${val:,.0f}"


def _format_capex_millions(capex_m: float) -> str:
    """Format capital investment in millions (e.g. $270M or $18.5M)."""
    val = float(capex_m)
    if abs(val - round(val)) < 0.05:
        return f"${round(val):,}M"
    return f"${val:,.1f}M"


def _build_anchor_tier_map(record: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """Map anchor names in a record to ``(label, css_class)`` feasibility tags."""
    tier_map: dict[str, tuple[str, str]] = {}
    for name in record.get("plausible_anchors", []) or []:
        tier_map[str(name)] = ("Plausible Fit", "badge-plausible")
    for name in record.get("stretch_anchors", []) or []:
        tier_map[str(name)] = ("Stretch Goal", "badge-stretch")
    for name in record.get("dream_anchors", []) or []:
        tier_map[str(name)] = ("Dream Scenario", "badge-dream")
    return tier_map


def export_scenario_html_brief(
    records: list[dict[str, Any]],
    selected_region: str,
    scope: str = "active",
    tract_display_names: dict[str, str] | None = None,
    data_provenance: dict[str, Any] | None = None,
) -> str:
    """Build a self-contained, print-ready HTML executive brief from scenario records.

    All dynamic tract names, region labels, anchor names, and provenance metadata
    are escaped with ``html.escape(..., quote=True)``.
    """

    def esc(value: Any) -> str:
        return html.escape(str(value), quote=True)

    names_lookup = {str(k): str(v) for k, v in (tract_display_names or {}).items()}
    prov = data_provenance or {}

    region_safe = esc(selected_region or "Pennsylvania")
    generated_at = esc(datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"))

    total_capex = sum(float(r.get("capex_millions", 0.0)) for r in records)
    total_const = int(sum(int(r.get("construction_jobs", 0)) for r in records))
    total_direct = int(sum(int(r.get("direct_jobs", 0)) for r in records))
    total_local_created = sum(float(r.get("local_jobs_created", 0.0)) for r in records)
    total_halo_jobs = sum(float(r.get("halo_total_jobs", 0.0)) for r in records)
    total_halo_indirect = sum(float(r.get("halo_indirect_jobs", 0.0)) for r in records)
    total_halo_induced = sum(float(r.get("halo_induced_jobs", 0.0)) for r in records)
    total_halo_retail = sum(float(r.get("halo_retail_jobs", 0.0)) for r in records)
    total_local_indirect = sum(float(r.get("local_indirect_jobs", 0.0)) for r in records)
    total_local_induced = sum(float(r.get("local_induced_jobs", 0.0)) for r in records)
    total_local_retail = sum(float(r.get("local_retail_jobs", 0.0)) for r in records)
    total_stabilized = int(sum(int(r.get("total_stabilized_jobs", 0)) for r in records))
    total_host_tax = sum(float(r.get("host_tax_lift", 0.0)) for r in records)
    total_halo_tax = sum(float(r.get("halo_tax_lift", 0.0)) for r in records)
    total_tax = sum(float(r.get("total_annual_tax_yield", 0.0)) for r in records)

    direct_labor_income = sum(float(r.get("direct_labor_income", 0.0)) for r in records)
    indirect_labor_income = sum(float(r.get("indirect_labor_income", 0.0)) for r in records)
    induced_labor_income = sum(float(r.get("induced_labor_income", 0.0)) for r in records)
    total_labor_income = sum(float(r.get("total_labor_income", 0.0)) for r in records)

    direct_value_added = sum(float(r.get("direct_value_added", 0.0)) for r in records)
    indirect_value_added = sum(float(r.get("indirect_value_added", 0.0)) for r in records)
    induced_value_added = sum(float(r.get("induced_value_added", 0.0)) for r in records)
    total_value_added = sum(float(r.get("total_value_added", 0.0)) for r in records)

    direct_economic_output = sum(float(r.get("direct_economic_output", 0.0)) for r in records)
    indirect_economic_output = sum(float(r.get("indirect_economic_output", 0.0)) for r in records)
    induced_economic_output = sum(float(r.get("induced_economic_output", 0.0)) for r in records)
    total_economic_output = sum(float(r.get("total_economic_output", 0.0)) for r in records)

    host_tax_federal = sum(float(r.get("host_tax_federal", 0.0)) for r in records)
    host_tax_state = sum(float(r.get("host_tax_state", 0.0)) for r in records)
    host_tax_county = sum(float(r.get("host_tax_county", 0.0)) for r in records)
    host_tax_municipal = sum(
        float(r.get("host_tax_municipal", r.get("host_tax_lift", 0.0))) for r in records
    )
    host_tax_all_tiers = host_tax_federal + host_tax_state + host_tax_county + host_tax_municipal

    halo_tax_federal = sum(float(r.get("halo_tax_federal", 0.0)) for r in records)
    halo_tax_state = sum(float(r.get("halo_tax_state", 0.0)) for r in records)
    halo_tax_county = sum(float(r.get("halo_tax_county", 0.0)) for r in records)
    halo_tax_municipal = sum(
        float(r.get("halo_tax_municipal", r.get("halo_tax_lift", 0.0))) for r in records
    )
    halo_tax_all_tiers = halo_tax_federal + halo_tax_state + halo_tax_county + halo_tax_municipal

    total_tax_federal = host_tax_federal + halo_tax_federal
    total_tax_state = host_tax_state + halo_tax_state
    total_tax_county = host_tax_county + halo_tax_county
    total_tax_municipal = host_tax_municipal + halo_tax_municipal
    total_multi_tier_tax = host_tax_all_tiers + halo_tax_all_tiers

    total_abated_tax = round(
        sum(float(r.get("abated_municipal_tax_total", 0.0)) for r in records), 2
    )
    total_job_grant = round(sum(float(r.get("job_grant_total", 0.0)) for r in records), 2)
    total_infra_outlay = round(sum(float(r.get("infrastructure_outlay", 0.0)) for r in records), 2)
    total_public_outlay = round(
        sum(
            float(
                r.get(
                    "total_public_outlay",
                    float(r.get("abated_municipal_tax_total", 0.0))
                    + float(r.get("job_grant_total", 0.0))
                    + float(r.get("infrastructure_outlay", 0.0)),
                )
            )
            for r in records
        ),
        2,
    )
    brief_incentive_roi = summarize_incentive_fiscal_roi(
        annual_municipal_tax=host_tax_municipal,
        total_public_outlay=total_public_outlay,
    )
    gross_fiscal_10yr = float(brief_incentive_roi["gross_fiscal_impact_10yr"] or 0.0)
    net_fiscal_10yr = float(brief_incentive_roi["net_fiscal_impact_10yr"] or 0.0)
    brief_bcr = brief_incentive_roi["benefit_cost_ratio"]
    brief_roi_pct = brief_incentive_roi["public_roi_pct"]
    brief_payback_yr = brief_incentive_roi["simple_payback_years"]
    brief_bcr_display = f"{brief_bcr:.2f}x" if brief_bcr is not None else "N/A"
    brief_roi_display = f"{brief_roi_pct:+.1f}%" if brief_roi_pct is not None else "N/A"
    brief_payback_display = (
        f"Year {brief_payback_yr:.1f}" if brief_payback_yr is not None else "N/A"
    )
    brief_net_sign = "+" if net_fiscal_10yr > 0 else ("-" if net_fiscal_10yr < 0 else "")
    brief_net_display = f"{brief_net_sign}{_format_currency_compact(abs(net_fiscal_10yr))}"
    brief_incentive_note = (
        "No incentives modeled — gross 10-year host municipal tax revenue is unencumbered."
        if total_public_outlay <= 0.0
        else (
            "Public outlays (abated municipal taxes, job grants, and paid-for infrastructure) "
            "are netted against 10-year host municipal tax lift."
        )
    )
    incentive_roi_section_html = (
        '<section class="brief-section">'
        "<h2>Incentive Package &amp; Public ROI</h2>"
        '<div class="table-wrap">'
        "<table>"
        "<caption>Public Incentive Package &amp; 10-Year Net Fiscal Return Summary</caption>"
        "<thead><tr>"
        '<th scope="col" style="width:65%">Incentive &amp; Fiscal Return Metric</th>'
        '<th scope="col" class="num" style="width:35%">Projected Value</th>'
        "</tr></thead>"
        "<tbody>"
        "<tr>"
        "<td>10-Year Gross Host Municipal Tax Lift</td>"
        f'<td class="num">{esc(_format_currency_compact(gross_fiscal_10yr))}</td>'
        "</tr>"
        "<tr>"
        "<td>Abated Municipal Tax (Over Abatement Term)</td>"
        f'<td class="num">{esc(_format_currency_compact(total_abated_tax))}</td>'
        "</tr>"
        "<tr>"
        "<td>Upfront Job Creation Grants</td>"
        f'<td class="num">{esc(_format_currency_compact(total_job_grant))}</td>'
        "</tr>"
        "<tr>"
        "<td>Paid-For Infrastructure Outlay</td>"
        f'<td class="num">{esc(_format_currency_compact(total_infra_outlay))}</td>'
        "</tr>"
        "<tr>"
        '<td class="strong">Total Public Outlay</td>'
        f'<td class="num strong">{esc(_format_currency_compact(total_public_outlay))}</td>'
        "</tr>"
        "<tr>"
        '<td class="strong">Net Fiscal Impact (10-Year)</td>'
        f'<td class="num strong">{esc(brief_net_display)}</td>'
        "</tr>"
        "<tr>"
        "<td>Benefit-Cost Ratio (Gross Gain / Public Outlay)</td>"
        f'<td class="num">{esc(brief_bcr_display)}</td>'
        "</tr>"
        "<tr>"
        "<td>Public ROI (%)</td>"
        f'<td class="num">{esc(brief_roi_display)}</td>'
        "</tr>"
        "<tr>"
        "<td>Simple Payback Period</td>"
        f'<td class="num">{esc(brief_payback_display)}</td>'
        "</tr>"
        "</tbody>"
        "</table>"
        "</div>"
        f'<p class="footer-note">{esc(brief_incentive_note)}</p>'
        "</section>"
    )

    total_indirect_jobs_all = total_local_indirect + total_halo_indirect
    total_induced_jobs_all = (
        total_local_induced + total_local_retail + total_halo_induced + total_halo_retail
    )
    avg_housing_lift = (
        sum(float(r.get("housing_lift_pct", 0.0)) for r in records) / len(records)
        if records
        else 0.0
    )
    avg_halo_housing_lift = (
        sum(float(r.get("halo_housing_lift_pct", 0.0)) for r in records) / len(records)
        if records
        else 0.0
    )
    max_build_years = max((int(r.get("max_build_years", 1)) for r in records), default=1)
    total_anchors = sum(len(r.get("deployed_anchors", []) or []) for r in records)
    unique_spillover_geoids: set[str] = set()
    for r in records:
        for sg in r.get("spillover_geoids", []) or []:
            unique_spillover_geoids.add(str(sg))
    synergy_active_any = any(bool(r.get("tod_synergy_active", False)) for r in records)

    all_job_categories: list[str] = []
    seen_cats: set[str] = set()
    for r in records:
        for cat in r.get("job_categories", []) or []:
            cat_str = str(cat)
            if cat_str not in seen_cats:
                all_job_categories.append(cat_str)
                seen_cats.add(cat_str)
    core_sectors_safe = esc(
        ", ".join(all_job_categories[:6])
        if all_job_categories
        else "Mixed Commercial & Civic Operations"
    )

    is_single = len(records) == 1 and scope != "all"
    if is_single:
        rec0 = records[0]
        geoid0 = str(rec0.get("geoid", ""))
        tract_label = names_lookup.get(geoid0) or f"Census Tract {geoid0}"
        title_safe = f"Economic Impact Executive Brief — {esc(tract_label)} ({region_safe})"
        footer_badge_safe = f"Tract {esc(geoid0)}"
        zone_summary = (
            f"{esc(rec0.get('topology_zone_type', 'Unknown'))} "
            f"({float(rec0.get('halo_radius_miles', 0.0)):.1f}-mile trade area)"
        )
    else:
        tract_count = len(records)
        title_safe = (
            f"Economic Impact Executive Brief — Multi-Tract Portfolio "
            f"({tract_count} Tract{'s' if tract_count != 1 else ''}, {region_safe})"
        )
        footer_badge_safe = f"{tract_count} Simulated Tract{'s' if tract_count != 1 else ''}"
        zone_summary = f"{len(unique_spillover_geoids):,} unique intersecting neighbor tracts"

    # Executive Summary Prose
    if total_anchors == 0:
        summary_prose = (
            f"No simulated anchor developments are currently deployed for this "
            f"{region_safe} scenario. Baseline Census LEHD LODES8 employment and "
            f"housing figures are shown below for reference."
        )
    elif is_single:
        geoid0 = esc(records[0].get("geoid", ""))
        summary_prose = (
            f"Deploying {total_anchors} simulated anchor investment"
            f"{'s' if total_anchors != 1 else ''} in Census Tract {geoid0} "
            f"({region_safe}) catalyzes {_format_capex_millions(total_capex)} in direct "
            f"capital investment and {total_const:,} temporary peak construction jobs. "
            f"At full maturation, the portfolio is projected to generate "
            f"{total_stabilized:,} stabilized jobs (including {round(total_halo_jobs):,} "
            f"regional spillover halo jobs across {len(unique_spillover_geoids):,} neighboring "
            f"tracts) and {_format_currency_compact(total_tax)} in annual municipal tax yield."
        )
    else:
        summary_prose = (
            f"Deploying {total_anchors} simulated anchor investments across "
            f"{len(records)} census tracts in {region_safe} catalyzes "
            f"{_format_capex_millions(total_capex)} in direct capital investment and "
            f"{total_const:,} temporary peak construction jobs. At full maturation, "
            f"the combined portfolio is projected to sustain {total_stabilized:,} "
            f"stabilized jobs (including {round(total_halo_jobs):,} regional spillover "
            f"halo jobs across {len(unique_spillover_geoids):,} neighboring tracts) and "
            f"{_format_currency_compact(total_tax)} in annual municipal tax yield."
        )

    # Deployed Anchor Portfolio HTML
    anchor_items_html: list[str] = []
    for rec in records:
        geoid = str(rec.get("geoid", ""))
        tract_name = names_lookup.get(geoid) or f"Census Tract {geoid}"
        tier_map = _build_anchor_tier_map(rec)
        anchors = rec.get("deployed_anchors", []) or []
        for anchor in anchors:
            anchor_str = str(anchor)
            idx = FEATURE_INDEX_BY_NAME.get(anchor_str)
            idx_badge = f"Anchor #{idx}" if idx is not None else "Custom Anchor"
            tier_label, tier_cls = tier_map.get(anchor_str, ("Simulated", "badge-neutral"))
            tract_prefix = (
                f'<span class="anchor-tract">{esc(tract_name)} ({esc(geoid)})</span>'
                if not is_single
                else ""
            )
            anchor_items_html.append(
                "<li>"
                f'<div class="anchor-main"><span class="anchor-name">{esc(anchor_str)}</span>{tract_prefix}</div>'
                f'<div class="anchor-badges">'
                f'<span class="badge {tier_cls}">{esc(tier_label)}</span>'
                f'<span class="badge badge-index">{esc(idx_badge)}</span>'
                "</div>"
                "</li>"
            )

    if anchor_items_html:
        anchors_section_html = f'<ul class="anchor-list">{"".join(anchor_items_html)}</ul>'
    else:
        anchors_section_html = (
            '<p class="empty-note">No simulated anchors deployed yet. Select a tract and '
            "deploy one or more commercial, civic, or transit anchors to model economic impact.</p>"
        )

    # Phased Workforce Trajectory Table (reusing exact build_phase_timeline_df math)
    combined_proj = {
        "max_build_years": max_build_years,
        "tot_const": total_const,
        "tot_direct": total_direct,
        "primary_indirect": total_local_indirect,
        "primary_induced": total_local_induced,
        "primary_retail": total_local_retail,
        "halo_total_jobs": total_halo_jobs,
    }
    timeline_df = build_phase_timeline_df(combined_proj)
    timeline_rows_html = []
    for year_label, row in timeline_df.iterrows():
        c_jobs = int(row["Construction Jobs (Temporary)"])
        d_jobs = int(row["Direct Permanent Jobs"])
        s_jobs = int(row["Indirect, Induced & Halo Jobs"])
        tot_yr = c_jobs + d_jobs + s_jobs
        timeline_rows_html.append(
            "<tr>"
            f"<td>{esc(year_label)}</td>"
            f'<td class="num">{c_jobs:,}</td>'
            f'<td class="num">{d_jobs:,}</td>'
            f'<td class="num">{s_jobs:,}</td>'
            f'<td class="num strong">{tot_yr:,}</td>'
            "</tr>"
        )

    # Multi-tract comparison table when >1 tract
    multi_tract_section_html = ""
    if len(records) > 1:
        tract_rows = []
        for rec in records:
            g = str(rec.get("geoid", ""))
            t_label = names_lookup.get(g) or f"Census Tract {g}"
            tract_rows.append(
                "<tr>"
                f'<td><strong>{esc(t_label)}</strong><div class="sub-meta">{esc(g)}</div></td>'
                f'<td class="num">{int(rec.get("anchor_count", 0))}</td>'
                f'<td class="num">{_format_capex_millions(float(rec.get("capex_millions", 0.0)))}</td>'
                f'<td class="num">{int(rec.get("construction_jobs", 0)):,}</td>'
                f'<td class="num">{int(rec.get("total_stabilized_jobs", 0)):,}</td>'
                f'<td class="num">{_format_currency_compact(float(rec.get("total_annual_tax_yield", 0.0)))}</td>'
                f'<td class="num accent">+{float(rec.get("housing_lift_pct", 0.0)):.1f}%</td>'
                "</tr>"
            )
        multi_tract_section_html = (
            '<section class="brief-section">'
            "<h2>Simulated Tracts Breakdown</h2>"
            '<div class="table-wrap">'
            "<table>"
            "<caption>Simulated Tracts Breakdown</caption>"
            "<thead><tr>"
            '<th scope="col" style="width:28%">Census Tract</th>'
            '<th scope="col" class="num" style="width:10%">Anchors</th>'
            '<th scope="col" class="num" style="width:12%">CapEx</th>'
            '<th scope="col" class="num" style="width:13%">Const. Jobs</th>'
            '<th scope="col" class="num" style="width:13%">Stab. Jobs</th>'
            '<th scope="col" class="num" style="width:13%">Annual Tax</th>'
            '<th scope="col" class="num" style="width:11%">Home Lift</th>'
            "</tr></thead>"
            f"<tbody>{''.join(tract_rows)}</tbody>"
            "</table>"
            "</div>"
            "</section>"
        )

    # Calibration Overrides Disclosure (when any tract has active overrides)
    override_records = [r for r in records if r.get("overrides_active")]
    overrides_section_html = ""
    if override_records:
        override_rows: list[str] = []
        for rec in override_records:
            g = str(rec.get("geoid", ""))
            t_label = names_lookup.get(g) or f"Census Tract {g}"
            ovr_capex = rec.get("override_capex_millions")
            ovr_direct = rec.get("override_direct_jobs")
            mult_scale = float(rec.get("multiplier_scale", DEFAULT_MULTIPLIER_SCALE))
            local_cap = float(rec.get("local_capture_share", DEFAULT_LOCAL_CAPTURE))
            halo_cap = float(rec.get("halo_capture_share", 1.0 - local_cap))
            halo_tax_ratio = float(rec.get("halo_tax_ratio", DEFAULT_HALO_TAX_RATIO))

            capex_cell = (
                esc(_format_capex_millions(float(ovr_capex)))
                if ovr_capex is not None
                else "Preset default"
            )
            direct_cell = (
                esc(f"{round(float(ovr_direct)):,}") if ovr_direct is not None else "Preset default"
            )
            mult_cell = esc(f"{mult_scale:.2f}x")
            capture_cell = esc(f"{round(local_cap * 100)}% / {round(halo_cap * 100)}%")
            if abs(halo_tax_ratio - DEFAULT_HALO_TAX_RATIO) > 1e-6:
                capture_cell += f'<div class="sub-meta">Halo tax ratio: {esc(f"{round(halo_tax_ratio * 100)}%")}</div>'

            override_rows.append(
                "<tr>"
                f'<td><strong>{esc(t_label)}</strong><div class="sub-meta">{esc(g)}</div></td>'
                f'<td class="num">{capex_cell}</td>'
                f'<td class="num">{direct_cell}</td>'
                f'<td class="num">{mult_cell}</td>'
                f'<td class="num">{capture_cell}</td>'
                "</tr>"
            )
        overrides_section_html = (
            '<section class="brief-section">'
            "<h2>Calibration Overrides &amp; Assumptions</h2>"
            '<div class="table-wrap">'
            "<table>"
            "<caption>Per-tract calibration overrides and custom model assumptions</caption>"
            "<thead><tr>"
            '<th scope="col" style="width:34%">Census Tract</th>'
            '<th scope="col" class="num" style="width:16%">CapEx Override</th>'
            '<th scope="col" class="num" style="width:16%">Direct Jobs</th>'
            '<th scope="col" class="num" style="width:16%">Multiplier Scale</th>'
            '<th scope="col" class="num" style="width:18%">Local / Halo Capture</th>'
            "</tr></thead>"
            f"<tbody>{''.join(override_rows)}</tbody>"
            "</table>"
            "</div>"
            "</section>"
        )

    # Low / Base / High Sensitivity Range Table (matching export_scenario_json)
    sens_local_low = round(
        sum(
            float(
                r.get(
                    "sensitivity_local_jobs_low",
                    float(r.get("local_jobs_created", 0.0)) * SENSITIVITY_LOW_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_local_base = round(
        sum(
            float(
                r.get(
                    "sensitivity_local_jobs_base",
                    float(r.get("local_jobs_created", 0.0)) * SENSITIVITY_BASE_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_local_high = round(
        sum(
            float(
                r.get(
                    "sensitivity_local_jobs_high",
                    float(r.get("local_jobs_created", 0.0)) * SENSITIVITY_HIGH_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_halo_low = round(
        sum(
            float(
                r.get(
                    "sensitivity_halo_jobs_low",
                    float(r.get("halo_total_jobs", 0.0)) * SENSITIVITY_LOW_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_halo_base = round(
        sum(
            float(
                r.get(
                    "sensitivity_halo_jobs_base",
                    float(r.get("halo_total_jobs", 0.0)) * SENSITIVITY_BASE_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_halo_high = round(
        sum(
            float(
                r.get(
                    "sensitivity_halo_jobs_high",
                    float(r.get("halo_total_jobs", 0.0)) * SENSITIVITY_HIGH_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_tax_low = round(
        sum(
            float(
                r.get(
                    "sensitivity_total_tax_low",
                    float(r.get("total_annual_tax_yield", 0.0)) * SENSITIVITY_LOW_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_tax_base = round(
        sum(
            float(
                r.get(
                    "sensitivity_total_tax_base",
                    float(r.get("total_annual_tax_yield", 0.0)) * SENSITIVITY_BASE_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )
    sens_tax_high = round(
        sum(
            float(
                r.get(
                    "sensitivity_total_tax_high",
                    float(r.get("total_annual_tax_yield", 0.0)) * SENSITIVITY_HIGH_FACTOR,
                )
            )
            for r in records
        ),
        2,
    )

    sensitivity_section_html = (
        '<section class="brief-section">'
        "<h2>Sensitivity Range Analysis (Low / Base / High)</h2>"
        '<div class="table-wrap">'
        "<table>"
        "<caption>Sensitivity range projections across low (0.8x), base (1.0x), and high (1.2x) bands</caption>"
        "<thead><tr>"
        '<th scope="col" style="width:40%">Impact Metric</th>'
        '<th scope="col" class="num" style="width:20%">Low (0.8x)</th>'
        '<th scope="col" class="num" style="width:20%">Base (1.0x)</th>'
        '<th scope="col" class="num" style="width:20%">High (1.2x)</th>'
        "</tr></thead>"
        "<tbody>"
        "<tr>"
        "<td>Local Net Jobs Created</td>"
        f'<td class="num">{round(sens_local_low):,}</td>'
        f'<td class="num strong">{round(sens_local_base):,}</td>'
        f'<td class="num">{round(sens_local_high):,}</td>'
        "</tr>"
        "<tr>"
        "<td>Regional Spillover Halo Jobs</td>"
        f'<td class="num">{round(sens_halo_low):,}</td>'
        f'<td class="num strong">{round(sens_halo_base):,}</td>'
        f'<td class="num">{round(sens_halo_high):,}</td>'
        "</tr>"
        "<tr>"
        "<td>Total Annual Municipal Tax Lift</td>"
        f'<td class="num">${round(sens_tax_low):,}</td>'
        f'<td class="num strong">${round(sens_tax_base):,}</td>'
        f'<td class="num">${round(sens_tax_high):,}</td>'
        "</tr>"
        "</tbody>"
        "</table>"
        "</div>"
        "</section>"
    )

    # Data Provenance details
    lodes_years = esc(prov.get("lodes_years", "2016 & 2021"))
    acs_year = esc(prov.get("acs_year", "2022"))
    acs_status = esc(prov.get("acs_status", "ACS 5-Year B25077_001E / modeled proxy fallback"))
    tiger_year = esc(prov.get("tiger_year", "2021"))
    data_sources_line = (
        f"Data Sources: U.S. Census LEHD LODES8 ({lodes_years}), "
        f"American Community Survey ({acs_year} — {acs_status}), "
        f"U.S. Census TIGER/Line Tracts ({tiger_year}), HUD QCT &amp; Federal Opportunity Zones, "
        "and OpenStreetMap."
    )

    synergy_badge = (
        '<span class="meta-pill meta-pill-synergy">TOD Synergy Active (+25%)</span>'
        if synergy_active_any
        else ""
    )
    override_badge = (
        f'<span class="meta-pill meta-pill-override">Custom Calibration Active '
        f"({len(override_records)} Tract{'s' if len(override_records) != 1 else ''})</span>"
        if override_records
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title_safe}</title>
  <style>
    :root {{
      --primary: #004541;
      --primary-container: #0f5e59;
      --surface: #ffffff;
      --surface-tint: #f4f7fb;
      --border: #bec9c7;
      --ink: #111c2d;
      --muted: #3f4947;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      background: #f9f9ff;
      color: var(--ink);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      font-size: 14px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }}
    .brief-container {{
      max-width: 920px;
      margin: 0 auto;
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
    }}
    .brief-topbar {{
      background: var(--surface-tint);
      border-bottom: 1px solid var(--border);
      padding: 12px 24px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
    }}
    .topbar-kicker {{
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      letter-spacing: 0.02em;
    }}
    .topbar-tag {{
      font-size: 11px;
      font-weight: 700;
      color: var(--primary);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .brief-body {{
      padding: 24px;
    }}
    .memo-header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 16px;
      margin-bottom: 20px;
    }}
    h1 {{
      margin: 0 0 8px 0;
      font-size: 20px;
      line-height: 1.3;
      color: var(--ink);
    }}
    .meta-row {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .meta-pill {{
      font-size: 11px;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface-tint);
      border: 1px solid var(--border);
      border-radius: 4px;
      padding: 2px 8px;
      font-variant-numeric: tabular-nums;
    }}
    .meta-pill-synergy {{
      color: var(--primary);
      background: #e6f4f1;
      border-color: #8fd3cc;
    }}
    .meta-pill-override {{
      color: #92400e;
      background: #fffbeb;
      border-color: #fde68a;
    }}
    .summary-prose {{
      margin: 0;
      color: var(--muted);
      font-size: 14px;
      line-height: 1.55;
    }}
    .brief-section {{
      margin-bottom: 22px;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    h2 {{
      margin: 0 0 8px 0;
      font-size: 11px;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--muted);
    }}
    .table-wrap {{
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      word-wrap: break-word;
    }}
    caption {{
      caption-side: top;
      text-align: left;
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      background: var(--surface-tint);
      padding: 8px 14px;
      border-bottom: 1px solid var(--border);
    }}
    thead {{
      display: table-header-group;
    }}
    th {{
      background: var(--surface-tint);
      color: var(--muted);
      font-size: 11px;
      font-weight: 600;
      text-align: left;
      padding: 9px 14px;
      border-bottom: 1px solid var(--border);
    }}
    td {{
      padding: 9px 14px;
      border-bottom: 1px solid #e3e9ea;
      color: var(--ink);
      vertical-align: top;
    }}
    tbody tr:last-child td {{
      border-bottom: none;
    }}
    tr {{
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
      font-weight: 600;
    }}
    .strong {{
      font-weight: 700;
    }}
    .accent {{
      color: var(--primary);
      font-weight: 700;
    }}
    .sub-meta {{
      font-size: 11px;
      color: var(--muted);
      font-variant-numeric: tabular-nums;
    }}
    .anchor-list {{
      list-style: none;
      margin: 0;
      padding: 0;
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
    }}
    .anchor-list li {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 10px 14px;
      border-bottom: 1px solid #e3e9ea;
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .anchor-list li:last-child {{
      border-bottom: none;
    }}
    .anchor-main {{
      display: flex;
      flex-direction: column;
      gap: 2px;
    }}
    .anchor-name {{
      font-weight: 500;
      color: var(--ink);
    }}
    .anchor-tract {{
      font-size: 12px;
      color: var(--muted);
    }}
    .anchor-badges {{
      display: flex;
      gap: 6px;
      flex-shrink: 0;
      flex-wrap: wrap;
    }}
    .badge {{
      font-size: 11px;
      font-weight: 600;
      padding: 2px 8px;
      border-radius: 4px;
      border: 1px solid var(--border);
      white-space: nowrap;
    }}
    .badge-index {{
      color: var(--primary);
      background: var(--surface-tint);
    }}
    .badge-plausible {{
      color: #065f46;
      background: #ecfdf5;
      border-color: #a7f3d0;
    }}
    .badge-stretch {{
      color: #92400e;
      background: #fffbeb;
      border-color: #fde68a;
    }}
    .badge-dream {{
      color: #6b21a8;
      background: #faf5ff;
      border-color: #e9d5ff;
    }}
    .badge-neutral {{
      color: var(--muted);
      background: var(--surface-tint);
    }}
    .phase-grid {{
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 12px;
      margin-bottom: 12px;
    }}
    .phase-card {{
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      background: var(--surface-tint);
      break-inside: avoid;
      page-break-inside: avoid;
    }}
    .phase-card h3 {{
      margin: 0 0 6px 0;
      font-size: 13px;
      color: var(--primary);
    }}
    .phase-card p {{
      margin: 0 0 4px 0;
      font-size: 12px;
      color: var(--ink);
    }}
    .phase-card p:last-child {{
      margin-bottom: 0;
    }}
    .empty-note {{
      margin: 0;
      padding: 12px 14px;
      border: 1px solid var(--border);
      border-radius: 8px;
      background: var(--surface-tint);
      color: var(--muted);
      font-size: 13px;
    }}
    .memo-footer {{
      padding-top: 14px;
      border-top: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      font-size: 12px;
      color: var(--muted);
    }}
    .footer-note {{
      margin: 4px 0 0 0;
      font-size: 11px;
      color: var(--muted);
    }}
    .footer-badge {{
      font-size: 11px;
      font-weight: 600;
      white-space: nowrap;
      font-variant-numeric: tabular-nums;
    }}
    @page {{
      size: letter;
      margin: 0.55in;
    }}
    @media print {{
      body {{
        background: #ffffff;
        padding: 0;
        font-size: 12px;
        print-color-adjust: exact;
        -webkit-print-color-adjust: exact;
      }}
      .brief-container {{
        max-width: none;
        border: none;
        border-radius: 0;
      }}
      .brief-body {{
        padding: 16px 0 0 0;
      }}
      .brief-topbar {{
        padding: 8px 0;
        background: transparent;
      }}
      .phase-grid {{
        grid-template-columns: repeat(3, 1fr);
      }}
    }}
    @media (max-width: 640px) {{
      body {{ padding: 12px; }}
      .phase-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <article class="brief-container">
    <header class="brief-topbar">
      <span class="topbar-kicker">PA Economic &amp; Infrastructure Gap Analysis</span>
      <span class="topbar-tag">Print-Ready Executive Brief</span>
    </header>
    <div class="brief-body">
      <section class="memo-header">
        <h1>{title_safe}</h1>
        <div class="meta-row">
          <span class="meta-pill">Region: {region_safe}</span>
          <span class="meta-pill">Scope: {esc("All Simulated Tracts" if scope == "all" else "Active Tract")}</span>
          <span class="meta-pill">Spillover: {zone_summary}</span>
          <span class="meta-pill">Generated: {generated_at}</span>
          {synergy_badge}
          {override_badge}
        </div>
        <p class="summary-prose">{summary_prose}</p>
      </section>

      <section class="brief-section">
        <h2>Projected Economic &amp; Fiscal Impact</h2>
        <div class="table-wrap">
          <table>
            <caption>Projected Economic &amp; Fiscal Impact</caption>
            <thead>
              <tr>
                <th scope="col" style="width:65%">Impact Metric</th>
                <th scope="col" class="num" style="width:35%">Simulated Value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Capital Investment</td>
                <td class="num">{_format_capex_millions(total_capex)}</td>
              </tr>
              <tr>
                <td>Construction Jobs (Temporary Peak)</td>
                <td class="num">{total_const:,}</td>
              </tr>
              <tr>
                <td>Direct Permanent Jobs</td>
                <td class="num">{total_direct:,}</td>
              </tr>
              <tr>
                <td>Local Net Jobs Created</td>
                <td class="num">{round(total_local_created):,}</td>
              </tr>
              <tr>
                <td>Regional Spillover Halo Jobs</td>
                <td class="num">{round(total_halo_jobs):,}</td>
              </tr>
              <tr>
                <td>Total Stabilized Jobs</td>
                <td class="num strong">{total_stabilized:,}</td>
              </tr>
              <tr>
                <td>Total Labor Income (Annual Payroll &amp; Benefits)</td>
                <td class="num">{_format_currency_compact(total_labor_income)}</td>
              </tr>
              <tr>
                <td>Total Value Added (Regional GDP Contribution)</td>
                <td class="num">{_format_currency_compact(total_value_added)}</td>
              </tr>
              <tr>
                <td>Total Economic Output</td>
                <td class="num">{_format_currency_compact(total_economic_output)}</td>
              </tr>
              <tr>
                <td>Annual Municipal Tax Yield (Host + Halo)</td>
                <td class="num">{_format_currency_compact(total_tax)}</td>
              </tr>
              <tr>
                <td>Total 4-Tier Fiscal Impact (Federal, State, County &amp; Municipal)</td>
                <td class="num strong">{_format_currency_compact(total_multi_tier_tax)}</td>
              </tr>
              <tr>
                <td>Housing Value Lift</td>
                <td class="num accent">+{avg_housing_lift:.1f}%</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="brief-section">
        <h2>Economic Indicator Summary (Direct, Indirect &amp; Induced)</h2>
        <div class="table-wrap">
          <table>
            <caption>Economic Indicator Summary (Direct, Indirect &amp; Induced)</caption>
            <thead>
              <tr>
                <th scope="col" style="width:20%">Impact Type</th>
                <th scope="col" class="num" style="width:20%">Employment</th>
                <th scope="col" class="num" style="width:20%">Labor Income</th>
                <th scope="col" class="num" style="width:20%">Value Added (GDP)</th>
                <th scope="col" class="num" style="width:20%">Economic Output</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Direct</td>
                <td class="num">{total_direct:,}</td>
                <td class="num">{_format_currency_compact(direct_labor_income)}</td>
                <td class="num">{_format_currency_compact(direct_value_added)}</td>
                <td class="num">{_format_currency_compact(direct_economic_output)}</td>
              </tr>
              <tr>
                <td>Indirect</td>
                <td class="num">{round(total_indirect_jobs_all):,}</td>
                <td class="num">{_format_currency_compact(indirect_labor_income)}</td>
                <td class="num">{_format_currency_compact(indirect_value_added)}</td>
                <td class="num">{_format_currency_compact(indirect_economic_output)}</td>
              </tr>
              <tr>
                <td>Induced</td>
                <td class="num">{round(total_induced_jobs_all):,}</td>
                <td class="num">{_format_currency_compact(induced_labor_income)}</td>
                <td class="num">{_format_currency_compact(induced_value_added)}</td>
                <td class="num">{_format_currency_compact(induced_economic_output)}</td>
              </tr>
              <tr>
                <td class="strong">Total</td>
                <td class="num strong">{total_stabilized:,}</td>
                <td class="num strong">{_format_currency_compact(total_labor_income)}</td>
                <td class="num strong">{_format_currency_compact(total_value_added)}</td>
                <td class="num strong">{_format_currency_compact(total_economic_output)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="brief-section">
        <h2>4-Tier Fiscal Impact Summary</h2>
        <div class="table-wrap">
          <table>
            <caption>4-Tier Fiscal Impact Summary</caption>
            <thead>
              <tr>
                <th scope="col" style="width:28%">Government Tax Tier</th>
                <th scope="col" class="num" style="width:24%">Host Tract</th>
                <th scope="col" class="num" style="width:24%">Regional Halo</th>
                <th scope="col" class="num" style="width:24%">Combined Total</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Federal</td>
                <td class="num">{_format_currency_compact(host_tax_federal)}</td>
                <td class="num">{_format_currency_compact(halo_tax_federal)}</td>
                <td class="num">{_format_currency_compact(total_tax_federal)}</td>
              </tr>
              <tr>
                <td>State</td>
                <td class="num">{_format_currency_compact(host_tax_state)}</td>
                <td class="num">{_format_currency_compact(halo_tax_state)}</td>
                <td class="num">{_format_currency_compact(total_tax_state)}</td>
              </tr>
              <tr>
                <td>County</td>
                <td class="num">{_format_currency_compact(host_tax_county)}</td>
                <td class="num">{_format_currency_compact(halo_tax_county)}</td>
                <td class="num">{_format_currency_compact(total_tax_county)}</td>
              </tr>
              <tr>
                <td>Municipal</td>
                <td class="num">{_format_currency_compact(host_tax_municipal)}</td>
                <td class="num">{_format_currency_compact(halo_tax_municipal)}</td>
                <td class="num">{_format_currency_compact(total_tax_municipal)}</td>
              </tr>
              <tr>
                <td class="strong">Total (All 4 Tiers)</td>
                <td class="num strong">{_format_currency_compact(host_tax_all_tiers)}</td>
                <td class="num strong">{_format_currency_compact(halo_tax_all_tiers)}</td>
                <td class="num strong">{_format_currency_compact(total_multi_tier_tax)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {incentive_roi_section_html}

      <section class="brief-section">
        <h2>Deployed Anchor Portfolio</h2>
        {anchors_section_html}
      </section>

      {overrides_section_html}

      {sensitivity_section_html}

      {multi_tract_section_html}

      <section class="brief-section">
        <h2>Regional Spillover Impact</h2>
        <div class="table-wrap">
          <table>
            <caption>Regional Spillover Impact</caption>
            <thead>
              <tr>
                <th scope="col" style="width:65%">Spillover Component</th>
                <th scope="col" class="num" style="width:35%">Projected Value</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td>Trade-Area Context &amp; Neighboring Tracts</td>
                <td class="num">{zone_summary} ({len(unique_spillover_geoids):,} tracts)</td>
              </tr>
              <tr>
                <td>Halo Indirect Jobs (Supply Chain)</td>
                <td class="num">+{round(total_halo_indirect):,}</td>
              </tr>
              <tr>
                <td>Halo Induced Jobs (Worker Spending)</td>
                <td class="num">+{round(total_halo_induced):,}</td>
              </tr>
              <tr>
                <td>Halo Retail &amp; Dining Service Jobs</td>
                <td class="num">+{round(total_halo_retail):,}</td>
              </tr>
              <tr>
                <td>Total Regional Spillover Jobs</td>
                <td class="num strong">+{round(total_halo_jobs):,}</td>
              </tr>
              <tr>
                <td>Halo Municipal Tax Lift</td>
                <td class="num">+${total_halo_tax:,.0f}</td>
              </tr>
              <tr>
                <td>Secondary Neighbor Housing Lift</td>
                <td class="num accent">+{avg_halo_housing_lift:.1f}%</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <section class="brief-section">
        <h2>Phased Workforce Milestones</h2>
        <div class="phase-grid">
          <div class="phase-card">
            <h3>Phase 1: Years 0&ndash;{max_build_years} (Development)</h3>
            <p><strong>Peak Construction:</strong> {total_const:,} temporary jobs</p>
            <p><strong>CapEx Deployed:</strong> {_format_capex_millions(total_capex)}</p>
          </div>
          <div class="phase-card">
            <h3>Phase 2: Years {max_build_years + 1}&ndash;{max_build_years + 3} (Ramp-Up)</h3>
            <p><strong>Direct Hiring:</strong> {total_direct:,} permanent jobs</p>
            <p><strong>Core Sectors:</strong> {core_sectors_safe}</p>
            <p><strong>Host Tax Base (50%):</strong> ${total_host_tax * 0.5:,.0f}</p>
          </div>
          <div class="phase-card">
            <h3>Phase 3: Years {max_build_years + 4}+ (Maturation)</h3>
            <p><strong>Full Stabilization:</strong> {total_stabilized:,} total jobs</p>
            <p><strong>Full Annual Tax Yield:</strong> ${total_tax:,.0f}</p>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <caption>Phased Workforce Milestones</caption>
            <thead>
              <tr>
                <th scope="col" style="width:20%">Milestone</th>
                <th scope="col" class="num" style="width:20%">Construction (Temp)</th>
                <th scope="col" class="num" style="width:20%">Direct Permanent</th>
                <th scope="col" class="num" style="width:20%">Indirect, Induced &amp; Halo</th>
                <th scope="col" class="num" style="width:20%">Combined Jobs</th>
              </tr>
            </thead>
            <tbody>
              {"".join(timeline_rows_html)}
            </tbody>
          </table>
        </div>
      </section>

      <footer class="memo-footer">
        <div>
          <div>{data_sources_line}</div>
          <p class="footer-note">
            Note: Economic impact figures are stylized Input-Output (I-O) planning estimates for
            comparative scenario evaluation and do not constitute formal fiscal appraisals.
          </p>
        </div>
        <span class="footer-badge">{footer_badge_safe}</span>
      </footer>
    </div>
  </article>
</body>
</html>
"""
