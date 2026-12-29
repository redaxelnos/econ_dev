import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, MutableMapping, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from shapely import wkt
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
    },
}

_MEDICAL_AMENITIES = frozenset({"Hospital", "Clinic", "Dentist", "Doctors", "Pharmacy"})
_FOOD_AMENITIES = frozenset({"Supermarket", "Convenience", "Mall"})
_EDUCATION_AMENITIES = frozenset({"University", "College"})
_FINANCIAL_AMENITIES = frozenset({"Bank"})


def recommend_tract_anchors(
    baseline_jobs: Optional[float],
    detected_features: Optional[Iterable[str]],
) -> Tuple[str, str]:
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
    tract_modifications: MutableMapping[str, List[str]],
    geoid: str,
    anchor: str,
) -> Tuple[List[str], bool]:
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


def make_loader_status(
    source: str,
    ok: bool,
    partial: bool = False,
    error: Optional[str] = None,
    record_count: int = 0,
    skipped: bool = False,
) -> Dict[str, Any]:
    """Return a plain, @st.cache_data-serializable status dictionary."""
    return {
        "source": source,
        "ok": bool(ok),
        "partial": bool(partial),
        "error": error,
        "record_count": int(record_count),
        "skipped": bool(skipped),
    }


def _clean_error_message(error: Optional[str], max_len: int = 180) -> str:
    """Strip HTML tags, collapse whitespace, and truncate overly verbose API error bodies."""
    if not error:
        return "Unknown error"
    import re

    cleaned = re.sub(r"<[^>]+>", " ", str(error))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned or "Unknown error"


def format_status_warning(status: Dict[str, Any]) -> Optional[str]:
    """Return a human-readable warning banner message if a loader failed or partially loaded."""
    if not status or status.get("skipped"):
        return None
    if status.get("ok") and not status.get("partial"):
        return None

    source = status.get("source", "External Data Source")
    error = _clean_error_message(status.get("error"))
    count = status.get("record_count", 0)
    if status.get("partial"):
        return (
            f"**Degraded Data — {source} (Partial Load):** Loaded {count:,} records before "
            f"encountering an error ({error}). Results may be incomplete."
        )
    return (
        f"**Degraded Data — {source} Unavailable:** Could not load data ({error}). "
        f"Affected map layers or inspector details may be missing."
    )


def fetch_permit_data() -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Fetch Pittsburgh commercial permit data from WPRDC with explicit error reporting."""
    source = "WPRDC Commercial Permits"
    wprdc_url = "https://data.wprdc.org/api/3/action/datastore_search"
    params = {
        "resource_id": "20162fb2-7a09-43c1-b0b3-34e87754d9a8",
        "q": "COMMERCIAL",
        "limit": 1000,
    }
    try:
        response = requests.get(
            wprdc_url,
            params=params,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        records = payload["result"]["records"]
        df_permits = pd.DataFrame(records)
        if df_permits.empty:
            return gpd.GeoDataFrame(), make_loader_status(source, ok=True, record_count=0)

        df_permits["cost"] = pd.to_numeric(
            df_permits.get("estimated_cost", 0), errors="coerce"
        ).fillna(0)
        lat_col = "latitude" if "latitude" in df_permits.columns else "y"
        lon_col = "longitude" if "longitude" in df_permits.columns else "x"
        if lat_col not in df_permits.columns or lon_col not in df_permits.columns:
            return gpd.GeoDataFrame(), make_loader_status(
                source,
                ok=False,
                error="Response missing latitude/longitude columns",
            )
        df_permits = df_permits.dropna(subset=[lat_col, lon_col])
        gdf = gpd.GeoDataFrame(
            df_permits,
            geometry=gpd.points_from_xy(df_permits[lon_col], df_permits[lat_col]),
            crs="EPSG:4326",
        )
        gdf = gdf[gdf["cost"] > 0]
        return gdf, make_loader_status(source, ok=True, record_count=len(gdf))
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        return gpd.GeoDataFrame(), make_loader_status(source, ok=False, error=str(exc))


def _is_osm_empty_response(exc: Exception, ox_module: Any) -> bool:
    """Return True if an OSMnx exception represents a valid empty query response."""
    ox_errors = getattr(ox_module, "_errors", None)
    insufficient_cls = getattr(ox_errors, "InsufficientResponseError", None)
    if insufficient_cls is not None and isinstance(exc, insufficient_cls):
        return True
    return exc.__class__.__name__ == "InsufficientResponseError"


def fetch_osm_regional(
    query_str: Optional[str], ox_module: Any
) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Fetch regional OpenStreetMap amenities with explicit error vs empty handling."""
    source = "OpenStreetMap (Regional)"
    if not query_str:
        return gpd.GeoDataFrame(), make_loader_status(source, ok=True, skipped=True, record_count=0)
    try:
        gdf = ox_module.features_from_place(query_str, tags=OSM_TAGS)
        if gdf.empty:
            return gpd.GeoDataFrame(), make_loader_status(source, ok=True, record_count=0)
        gdf = gdf.to_crs(epsg=4326)
        return gdf, make_loader_status(source, ok=True, record_count=len(gdf))
    except Exception as exc:
        if _is_osm_empty_response(exc, ox_module):
            return gpd.GeoDataFrame(), make_loader_status(source, ok=True, record_count=0)
        if isinstance(
            exc,
            (
                requests.RequestException,
                TimeoutError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ),
        ) or exc.__class__.__module__.startswith("osmnx"):
            return gpd.GeoDataFrame(), make_loader_status(source, ok=False, error=str(exc))
        raise


def fetch_osm_tract(wkt_polygon: str, ox_module: Any) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Fetch tract-level OpenStreetMap amenities with explicit error vs empty handling."""
    source = "OpenStreetMap (Tract)"
    try:
        polygon = wkt.loads(wkt_polygon)
        gdf = ox_module.features_from_polygon(polygon, tags=OSM_TAGS)
        if gdf.empty:
            return gpd.GeoDataFrame(), make_loader_status(source, ok=True, record_count=0)
        gdf = gdf.to_crs(epsg=4326)
        return gdf, make_loader_status(source, ok=True, record_count=len(gdf))
    except Exception as exc:
        if _is_osm_empty_response(exc, ox_module):
            return gpd.GeoDataFrame(), make_loader_status(source, ok=True, record_count=0)
        if isinstance(
            exc,
            (
                requests.RequestException,
                TimeoutError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ),
        ) or exc.__class__.__module__.startswith("osmnx"):
            return gpd.GeoDataFrame(), make_loader_status(source, ok=False, error=str(exc))
        raise


def fetch_federal_boundaries(layer_type: str) -> Tuple[gpd.GeoDataFrame, Dict[str, Any]]:
    """Fetch paginated ArcGIS QCT or OZ boundaries and report full, partial, or failed status."""
    source = "ArcGIS HUD QCT" if layer_type == "QCT" else "ArcGIS Opportunity Zones"
    url = (
        "https://services6.arcgis.com/zDzo4EZXf1AjkPjO/ArcGIS/rest/services/Qualified_Census_Tracts_2025/FeatureServer/0/query"
        if layer_type == "QCT"
        else "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Opportunity_Zones/FeatureServer/0/query"
    )
    out_fields = "GEOID,TRACT,NAME" if layer_type == "QCT" else "TRACT,STATE_NAME"
    where_clause = "GEOID LIKE '42%'" if layer_type == "QCT" else "TRACT LIKE '42%'"

    all_features: List[Dict[str, Any]] = []
    offset = 0
    error_msg: Optional[str] = None

    while offset < 4000:
        params = {
            "where": where_clause,
            "outFields": out_fields,
            "resultRecordCount": 1000,
            "resultOffset": offset,
            "f": "geojson",
        }
        try:
            response = requests.get(
                url,
                params=params,
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=15,
            )
            if not response.ok:
                error_msg = f"HTTP {response.status_code} at offset {offset}"
                break
            payload = response.json()
            if "error" in payload:
                err_detail = payload["error"]
                if isinstance(err_detail, dict):
                    parts = []
                    if err_detail.get("code") is not None:
                        parts.append(f"Error {err_detail['code']}")
                    if err_detail.get("message"):
                        parts.append(str(err_detail["message"]))
                    if err_detail.get("details"):
                        details = err_detail["details"]
                        parts.append(
                            "; ".join(str(d) for d in details)
                            if isinstance(details, list)
                            else str(details)
                        )
                    error_msg = ": ".join(parts) if parts else str(err_detail)
                else:
                    error_msg = str(err_detail)
                break
            features = payload.get("features", [])
            if not features:
                break
            all_features.extend(features)
            if len(features) < 1000:
                break
            offset += 1000
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            error_msg = f"{exc} (at offset {offset})"
            break

    if all_features:
        gdf = gpd.GeoDataFrame.from_features(
            {"type": "FeatureCollection", "features": all_features},
            crs="EPSG:4326",
        )
        if not gdf.empty:
            gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
            is_partial = error_msg is not None
            return gdf, make_loader_status(
                source,
                ok=not is_partial,
                partial=is_partial,
                error=error_msg,
                record_count=len(gdf),
            )

    if error_msg is not None:
        return gpd.GeoDataFrame(), make_loader_status(
            source, ok=False, partial=False, error=error_msg, record_count=0
        )
    return gpd.GeoDataFrame(), make_loader_status(
        source, ok=True, partial=False, error=None, record_count=0
    )


def compute_percentile_bounds(series: pd.Series) -> Tuple[float, float]:
    """Compute clipped 5th and 95th percentile bounds for choropleth coloring."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return 0.0, 1.0
    p5, p95 = np.percentile(clean, [5, 95])
    vmin, vmax = float(p5), float(p95)
    if vmin == vmax:
        vmax = vmin + 1.0
    return vmin, vmax


def clamp_value(value: Any, vmin: float, vmax: float) -> Optional[float]:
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


def resolve_region_geoid(gdf_mapped: gpd.GeoDataFrame, coords: List[float]) -> Optional[str]:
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


def build_tract_labels(gdf_mapped: gpd.GeoDataFrame) -> Tuple[List[str], Dict[str, str]]:
    """Build sorted GEOID list and searchable human-readable labels."""
    if gdf_mapped is None or gdf_mapped.empty or "GEOID" not in gdf_mapped.columns:
        return [], {}

    has_namelsad = "NAMELSAD" in gdf_mapped.columns
    has_name = "NAME" in gdf_mapped.columns

    labels: Dict[str, str] = {}
    for _, row in gdf_mapped.iterrows():
        geoid = str(row["GEOID"])
        if has_namelsad and pd.notna(row["NAMELSAD"]):
            labels[geoid] = f"{geoid} — {row['NAMELSAD']}"
        elif has_name and pd.notna(row["NAME"]):
            labels[geoid] = f"{geoid} — Tract {row['NAME']}"
        else:
            labels[geoid] = geoid

    sorted_geoids = sorted(labels.keys())
    return sorted_geoids, labels


def build_spillover_spatial_lookup(gdf_mapped: Optional[gpd.GeoDataFrame]) -> Dict[str, Any]:
    """Build an O(1) string-GEOID position map and STRtree spatial index for spillover queries."""
    if gdf_mapped is None or gdf_mapped.empty:
        return {
            "geoid_values": [],
            "geoid_to_pos": {},
            "sindex": None,
        }

    geoid_values = [str(val) for val in gdf_mapped["GEOID"].tolist()]
    geoid_to_pos: Dict[str, int] = {}
    for pos, geoid in enumerate(geoid_values):
        geoid_to_pos.setdefault(geoid, pos)

    return {
        "geoid_values": geoid_values,
        "geoid_to_pos": geoid_to_pos,
        "sindex": gdf_mapped.sindex,
    }


def compute_spillover_halo(
    gdf_mapped: gpd.GeoDataFrame,
    primary_geoid: str,
    anchors: List[str],
    spatial_lookup: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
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
    geoid_to_pos: Dict[str, int] = lookup["geoid_to_pos"]
    geoid_values: List[str] = lookup["geoid_values"]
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
            spillover_geoids: List[str] = []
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
    tract_modifications: Dict[str, List[str]],
) -> Tuple[List[str], List[str]]:
    """Return (simulated_geoids, spillover_geoids) across all tracts with deployed anchors."""
    simulated_geoids = [str(g) for g, mods in tract_modifications.items() if mods]
    simulated_set = set(simulated_geoids)
    halo_set = set()
    spatial_lookup = (
        build_spillover_spatial_lookup(gdf_mapped)
        if simulated_geoids and gdf_mapped is not None and not gdf_mapped.empty
        else None
    )
    for geoid in simulated_geoids:
        halo_info = compute_spillover_halo(
            gdf_mapped,
            geoid,
            tract_modifications.get(geoid, []),
            spatial_lookup=spatial_lookup,
        )
        for neighbor in halo_info["spillover_geoids"]:
            if neighbor not in simulated_set:
                halo_set.add(neighbor)
    return sorted(simulated_set), sorted(halo_set)


def filter_counterfactual_tracts(
    gdf_mapped: gpd.GeoDataFrame,
    simulated_geoids: List[str],
    spillover_geoids: List[str],
    focus_mode: str,
) -> Tuple[gpd.GeoDataFrame, bool]:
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


def _parse_finite_float(value: Any) -> Optional[float]:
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


def sanitize_tract_overrides(overrides: Optional[Dict[str, Any]]) -> Dict[str, float]:
    """Validate and clamp per-tract override inputs to safe numeric bounds."""
    if not isinstance(overrides, dict):
        return {}

    cleaned: Dict[str, float] = {}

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

    return cleaned


def compute_preset_baseline_totals(anchors: Iterable[str]) -> Dict[str, float]:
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
    totals["capex"] = round(totals["capex"], 2)
    return totals


def compute_sensitivity_band(projection: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    """Compute Low (0.8x), Base (1.0x), and High (1.2x) sensitivity bands."""
    local_jobs = float(projection.get("primary_jobs_created", 0.0))
    halo_jobs = float(projection.get("halo_total_jobs", 0.0))
    host_tax = float(projection.get("tot_tax", 0.0))
    halo_tax = float(projection.get("halo_tax", 0.0))
    total_tax = host_tax + halo_tax

    def _band(base_val: float) -> Dict[str, float]:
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
    }


def build_sensitivity_summary_df(
    projection: Dict[str, Any],
    focus: str = "local",
) -> pd.DataFrame:
    """Build a compact Low / Base / High sensitivity table for UI display."""
    band = projection.get("sensitivity_band") or compute_sensitivity_band(projection)

    def _fmt_jobs(vals: Dict[str, float]) -> Tuple[str, str, str]:
        return (
            f"{round(vals['low']):,}",
            f"{round(vals['base']):,}",
            f"{round(vals['high']):,}",
        )

    def _fmt_dollars(vals: Dict[str, float]) -> Tuple[str, str, str]:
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
        ]
    else:
        specs = [
            ("Local Jobs Created", _fmt_jobs(band["local_jobs_created"])),
            ("Halo Jobs", _fmt_jobs(band["halo_jobs"])),
            ("Host Municipal Tax Lift", _fmt_dollars(band["host_tax_lift"])),
            ("Total Annual Tax Lift", _fmt_dollars(band["total_annual_tax_lift"])),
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
    anchors: List[str],
    halo_info: Optional[Dict[str, Any]] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute Input-Output (I-O) projections with optional inline calibration overrides."""
    base_j = float(
        row_data["baseline_jobs"]
        if "baseline_jobs" in row_data and pd.notna(row_data["baseline_jobs"])
        else row_data["C000_21"]
    )
    raw_home_val = (
        row_data["median_home_value"]
        if "median_home_value" in row_data and pd.notna(row_data["median_home_value"])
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
    has_commercial = False
    has_transit = False
    max_build_years = 1
    job_categories = set()
    dream_flags: List[str] = []
    stretch_flags: List[str] = []
    plausible_flags: List[str] = []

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
    else:
        tot_indirect_pre = base_indirect * secondary_scale
        tot_induced_pre = base_induced * secondary_scale
        tot_retail_pre = base_retail * secondary_scale
        tot_tax_pre = base_tax * secondary_scale
        tot_housing_pre = base_housing_pct * secondary_scale

    synergy_active = has_commercial and has_transit
    synergy_multiplier = 1.25 if synergy_active else 1.0

    tot_direct = int(tot_direct_pre * synergy_multiplier)
    tot_indirect = int(tot_indirect_pre * synergy_multiplier)
    tot_induced = int(tot_induced_pre * synergy_multiplier)
    tot_retail = int(tot_retail_pre * synergy_multiplier)
    tot_tax = int(tot_tax_pre * synergy_multiplier)
    tot_housing_pct = tot_housing_pre * synergy_multiplier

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
        "zone_type": halo_data.get("zone_type", "Unknown"),
        "halo_radius_miles": halo_data.get("halo_radius_miles", 0.0),
        "spillover_geoids": list(halo_data.get("spillover_geoids", [])),
    }
    result["sensitivity_band"] = compute_sensitivity_band(result)
    return result


def build_io_breakdown_df(projection: Dict[str, Any]) -> pd.DataFrame:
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


def build_halo_breakdown_df(projection: Dict[str, Any]) -> pd.DataFrame:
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


def build_phase_timeline_df(projection: Dict[str, Any]) -> pd.DataFrame:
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


def build_scenario_export_records(
    gdf_mapped: gpd.GeoDataFrame,
    tract_modifications: Dict[str, List[str]],
    selected_geoid: str,
    selected_region: str,
    scope: str = "active",
    precomputed_halos: Optional[Dict[str, Dict[str, Any]]] = None,
    precomputed_projections: Optional[Dict[str, Dict[str, Any]]] = None,
    tract_input_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Build exportable scenario records for either the active tract or all simulated tracts."""
    if scope == "all":
        target_geoids = sorted(str(g) for g, mods in tract_modifications.items() if mods)
        if not target_geoids:
            target_geoids = [str(selected_geoid)]
    else:
        target_geoids = [str(selected_geoid)]

    spatial_lookup = None
    geoid_to_pos: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []
    for geoid in target_geoids:
        proj = precomputed_projections.get(geoid) if precomputed_projections is not None else None
        if proj is None:
            if spatial_lookup is None:
                spatial_lookup = build_spillover_spatial_lookup(gdf_mapped)
                geoid_to_pos = spatial_lookup["geoid_to_pos"]
            row_pos = geoid_to_pos.get(geoid)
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
                "sensitivity_local_jobs_low": band["local_jobs_created"]["low"],
                "sensitivity_local_jobs_base": band["local_jobs_created"]["base"],
                "sensitivity_local_jobs_high": band["local_jobs_created"]["high"],
                "sensitivity_halo_jobs_low": band["halo_jobs"]["low"],
                "sensitivity_halo_jobs_base": band["halo_jobs"]["base"],
                "sensitivity_halo_jobs_high": band["halo_jobs"]["high"],
                "sensitivity_total_tax_low": band["total_annual_tax_lift"]["low"],
                "sensitivity_total_tax_base": band["total_annual_tax_lift"]["base"],
                "sensitivity_total_tax_high": band["total_annual_tax_lift"]["high"],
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


def export_scenario_csv(records: List[Dict[str, Any]]) -> str:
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
    records: List[Dict[str, Any]],
    selected_region: str,
    scope: str,
) -> str:
    """Serialize scenario export records with summary metadata to a JSON string."""
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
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
            },
        },
        "tracts": records,
    }
    return json.dumps(payload, indent=2)


def _normalize_modifications_key(
    tract_modifications: Optional[Dict[str, Iterable[str]]],
) -> Tuple[Tuple[str, Tuple[str, ...]], ...]:
    """Return a canonical hashable representation of tract modifications."""
    if not isinstance(tract_modifications, dict):
        return ()
    items: List[Tuple[str, Tuple[str, ...]]] = []
    for geoid in sorted(tract_modifications.keys(), key=str):
        anchors = tract_modifications[geoid]
        if not anchors:
            continue
        cleaned = tuple(str(a) for a in anchors if str(a).strip())
        if cleaned:
            items.append((str(geoid), cleaned))
    return tuple(items)


def _normalize_overrides_key(
    tract_input_overrides: Optional[Dict[str, Dict[str, Any]]],
) -> Tuple[Tuple[str, Tuple[Tuple[str, float], ...]], ...]:
    """Return a canonical hashable representation of per-tract input overrides."""
    if not isinstance(tract_input_overrides, dict):
        return ()
    items: List[Tuple[str, Tuple[Tuple[str, float], ...]]] = []
    for geoid in sorted(tract_input_overrides.keys(), key=str):
        cleaned = sanitize_tract_overrides(tract_input_overrides[geoid])
        if cleaned:
            items.append((str(geoid), tuple(sorted(cleaned.items()))))
    return tuple(items)


def get_memoized_scenario_exports(
    session_state: MutableMapping[str, Any],
    gdf_mapped: gpd.GeoDataFrame,
    tract_modifications: Dict[str, List[str]],
    selected_geoid: str,
    selected_region: str,
    scope: str = "active",
    precomputed_halos: Optional[Dict[str, Dict[str, Any]]] = None,
    precomputed_projections: Optional[Dict[str, Dict[str, Any]]] = None,
    cache_state_key: str = "_scenario_export_payload_cache",
    tract_input_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], str, str]:
    """Return memoized ``(records, csv_payload, json_payload)`` keyed by export inputs."""
    cache_key = (
        str(scope),
        str(selected_region),
        str(selected_geoid),
        _normalize_modifications_key(tract_modifications),
        _normalize_overrides_key(tract_input_overrides),
    )
    cached = session_state.get(cache_state_key)
    if isinstance(cached, dict) and cached.get("key") == cache_key:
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
    session_state[cache_state_key] = {
        "key": cache_key,
        "records": records,
        "csv_payload": csv_payload,
        "json_payload": json_payload,
    }
    return records, csv_payload, json_payload
