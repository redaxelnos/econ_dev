#!/usr/bin/env python3
"""Scheduled data refresh pipeline for PA Economic Gap Analysis.

Fetches the latest available federal datasets for Pennsylvania:
  - Census LODES8 WAC employment files (latest year & 5-year prior baseline)
  - Census TIGER/Line Pennsylvania tract boundaries (simplified to tolerance=0.001)
  - Census ACS 5-Year B25077_001E median home values (API with CENSUS_API_KEY or
    public ACS Table-Based Summary File fallback)
  - HUD Qualified Census Tracts (QCT) boundaries
  - HUD Federal Opportunity Zones (OZ) boundaries
  - WPRDC Pittsburgh commercial building permits (validated coordinates & positive cost)
  - OpenStreetMap Pennsylvania commercial & civic amenities (Overpass API centers)

Validates schemas, non-empty row counts, positive permit costs, coordinate bounds,
and Pennsylvania GEOID prefixes ('42') in a staging directory before atomically
updating versioned GeoParquet snapshots and data/data_manifest.json.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import geopandas as gpd
import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lodes_aggregation import (  # noqa: E402
    EXPANDED_PROFILE_COLUMNS,
    EXPANDED_WAC_COLUMNS,
    aggregate_wac_chunks,
    build_xwalk_map,
)

_LODES_WAC_USECOLS = frozenset({"w_geocode", *EXPANDED_WAC_COLUMNS})


def _wac_col_filter(col_name: str) -> bool:
    return col_name in _LODES_WAC_USECOLS


PA_STATE_FIPS = "42"
SIMPLIFY_TOLERANCE = 0.001
USER_AGENT = "PA-Econ-Gap-Refresh-Pipeline/1.0"
REQUEST_TIMEOUT = 30

LODES_BASE_URL = "https://lehd.ces.census.gov/data/lodes/LODES8/pa"
TIGER_BASE_URL = "https://www2.census.gov/geo/tiger"
ACS_API_BASE_URL = "https://api.census.gov/data"
ACS_SF_BASE_URL = "https://www2.census.gov/programs-surveys/acs/summary_file"
HUD_QCT_SERVICE_URL = (
    "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
    "Qualified_Census_Tracts/FeatureServer"
)
HUD_OZ_SERVICE_URL = (
    "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/"
    "Opportunity_Zones/FeatureServer"
)
WPRDC_CKAN_BASE_URL = "https://data.wprdc.org/api/3/action"
WPRDC_PERMITS_PACKAGE_ID = "pli-permits"
WPRDC_PERMITS_LIMIT = 2000
PA_LAT_MIN = 39.7
PA_LAT_MAX = 42.3
PA_LON_MIN = -80.6
PA_LON_MAX = -74.6

OSM_TAGS: dict[str, list[str]] = {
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
OSM_OVERPASS_ENDPOINTS: tuple[str, ...] = (
    "https://overpass.private.coffee/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
PA_OSM_BBOX_TILES: tuple[tuple[float, float, float, float], ...] = (
    (PA_LAT_MIN, PA_LON_MIN, 41.0, -77.6),
    (PA_LAT_MIN, -77.6, 41.0, PA_LON_MAX),
    (41.0, PA_LON_MIN, PA_LAT_MAX, -77.6),
    (41.0, -77.6, PA_LAT_MAX, PA_LON_MAX),
)


class ValidationError(RuntimeError):
    """Raised when fetched dataset fails schema, row-count, or GEOID validation."""


def _http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    return session


def redact_secrets(text: str, api_key: str | None = None) -> str:
    """Redact Census API keys and URL `key` query parameters from error text."""
    redacted = text
    if api_key:
        variants = sorted(
            {
                api_key,
                quote(api_key, safe=""),
                quote(api_key),
                quote_plus(api_key),
            },
            key=len,
            reverse=True,
        )
        for variant in variants:
            if variant:
                redacted = redacted.replace(variant, "[REDACTED]")
    return re.sub(
        r"([?&]key=)([^&\s'\"<>]+)",
        r"\1[REDACTED]",
        redacted,
        flags=re.IGNORECASE,
    )


def _head_exists(session: requests.Session, url: str, timeout: int = 15) -> bool:
    try:
        resp = session.head(url, timeout=timeout, allow_redirects=True)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def discover_latest_lodes_years(
    session: requests.Session,
    max_year: int | None = None,
    min_year: int = 2018,
    lookback: int = 5,
) -> tuple[int, int]:
    """Discover the latest available PA LODES8 WAC year and its 5-year prior baseline."""
    start_probe = max_year or dt.datetime.now(dt.UTC).year
    for year in range(start_probe, min_year - 1, -1):
        end_url = f"{LODES_BASE_URL}/wac/pa_wac_S000_JT00_{year}.csv.gz"
        if _head_exists(session, end_url):
            base_year = year - lookback
            base_url = f"{LODES_BASE_URL}/wac/pa_wac_S000_JT00_{base_year}.csv.gz"
            if _head_exists(session, base_url):
                return base_year, year
    raise RuntimeError(
        f"Unable to discover valid PA LODES8 WAC pair between {min_year} and {start_probe}."
    )


def discover_latest_tiger_year(
    session: requests.Session,
    max_year: int | None = None,
    min_year: int = 2020,
) -> int:
    """Discover the latest available TIGER/Line Pennsylvania tract shapefile year."""
    start_probe = max_year or dt.datetime.now(dt.UTC).year
    for year in range(start_probe, min_year - 1, -1):
        url = f"{TIGER_BASE_URL}/TIGER{year}/TRACT/tl_{year}_42_tract.zip"
        if _head_exists(session, url):
            return year
    raise RuntimeError(
        f"Unable to discover TIGER PA tract shapefile between {min_year} and {start_probe}."
    )


def discover_latest_acs_year(
    session: requests.Session,
    api_key: str | None = None,
    max_year: int | None = None,
    min_year: int = 2020,
) -> tuple[int, str]:
    """Discover the latest available ACS 5-Year vintage and transport mode ('api' or 'summary_file')."""
    start_probe = max_year or dt.datetime.now(dt.UTC).year
    if api_key:
        for year in range(start_probe, min_year - 1, -1):
            base_url = f"{ACS_API_BASE_URL}/{year}/acs/acs5"
            params: list[tuple[str, str]] = [
                ("get", "B25077_001E,B19013_001E,B01003_001E"),
                ("for", "tract:*"),
                ("in", f"state:{PA_STATE_FIPS}"),
                ("in", "county:003"),
                ("key", api_key),
            ]
            try:
                resp = session.get(base_url, params=params, timeout=15)
                if resp.status_code == 200 and resp.headers.get("content-type", "").startswith(
                    "application/json"
                ):
                    payload = resp.json()
                    if isinstance(payload, list) and len(payload) > 1:
                        return year, "api"
            except (requests.RequestException, ValueError):
                continue

    required_sf_tables = ("b25077", "b19013", "b01003")
    for year in range(start_probe, min_year - 1, -1):
        if all(
            _head_exists(
                session,
                f"{ACS_SF_BASE_URL}/{year}/table-based-SF/data/5YRData/acsdt5y{year}-{table_id}.dat",
            )
            for table_id in required_sf_tables
        ):
            return year, "summary_file"

    raise RuntimeError(
        f"Unable to discover ACS 5-Year B25077 dataset between {min_year} and {start_probe}."
    )


def clean_acs_home_values(values: pd.Series) -> pd.Series:
    """Parse ACS positive currency estimates (e.g. B25077_001E, B19013_001E), turning suppression codes into NaN.

    Census ACS uses negative sentinel codes (e.g. -666666666, -999999999) and
    non-numeric symbols ('-', '**', '***') when a tract estimate is suppressed
    or unavailable.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(numeric > 0, np.nan).astype("float64")


def clean_acs_nonnegative_values(values: pd.Series) -> pd.Series:
    """Parse ACS non-negative count estimates (e.g. B01003_001E population), turning negative sentinels into NaN."""
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.where(numeric >= 0, np.nan).astype("float64")


def fetch_lodes8(start_year: int, end_year: int) -> tuple[pd.DataFrame, str]:
    """Fetch PA LODES8 crosswalk and WAC files and aggregate full industry/workforce columns to tract GEOIDs."""
    xwalk_url = f"{LODES_BASE_URL}/pa_xwalk.csv.gz"
    end_url = f"{LODES_BASE_URL}/wac/pa_wac_S000_JT00_{end_year}.csv.gz"
    start_url = f"{LODES_BASE_URL}/wac/pa_wac_S000_JT00_{start_year}.csv.gz"

    xwalk = pd.read_csv(xwalk_url, usecols=["tabblk2020", "trct"], dtype=str)
    xwalk_map = build_xwalk_map(xwalk)
    del xwalk

    def _aggregate_wac(url: str) -> pd.DataFrame:
        return aggregate_wac_chunks(
            pd.read_csv(
                url,
                usecols=_wac_col_filter,
                dtype={"w_geocode": str},
                chunksize=50_000,
            ),
            xwalk_map,
            value_columns=EXPANDED_WAC_COLUMNS,
        )

    tract_end = _aggregate_wac(end_url)
    tract_start = _aggregate_wac(start_url)

    df_jobs = pd.merge(
        tract_end,
        tract_start,
        on="trct",
        suffixes=("_end", "_start"),
        how="outer",
    ).fillna(0)

    df_jobs = df_jobs.rename(
        columns={
            "trct": "GEOID",
            "C000_end": "baseline_jobs",
            "C000_start": "start_jobs",
            "CE03_end": "baseline_high_wage_jobs",
            "CE03_start": "start_high_wage_jobs",
        }
    )
    df_jobs["GEOID"] = df_jobs["GEOID"].astype(str).str.strip()
    df_jobs["job_growth"] = df_jobs["baseline_jobs"] - df_jobs["start_jobs"]
    df_jobs["high_wage_growth"] = (
        df_jobs["baseline_high_wage_jobs"] - df_jobs["start_high_wage_jobs"]
    )
    for col in EXPANDED_PROFILE_COLUMNS:
        if col == "CE03":
            df_jobs["CE03"] = df_jobs["baseline_high_wage_jobs"]
            df_jobs["CE03_change"] = df_jobs["high_wage_growth"]
        else:
            df_jobs[col] = df_jobs[f"{col}_end"]
            df_jobs[f"{col}_change"] = df_jobs[f"{col}_end"] - df_jobs[f"{col}_start"]

    keep_cols = [
        "GEOID",
        "baseline_jobs",
        "start_jobs",
        "baseline_high_wage_jobs",
        "start_high_wage_jobs",
        "job_growth",
        "high_wage_growth",
        *EXPANDED_PROFILE_COLUMNS,
        *[f"{col}_change" for col in EXPANDED_PROFILE_COLUMNS],
    ]
    df_jobs = df_jobs[keep_cols].copy()
    endpoint_id = f"{end_url} (vs {start_year})"
    return df_jobs, endpoint_id


def fetch_tiger_tracts(year: int) -> tuple[gpd.GeoDataFrame, str]:
    """Fetch and simplify Pennsylvania Census tract geometries from TIGER/Line."""
    tiger_url = f"{TIGER_BASE_URL}/TIGER{year}/TRACT/tl_{year}_42_tract.zip"
    gdf = gpd.read_file(tiger_url)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4269")
    gdf = gdf.to_crs("EPSG:4326")
    keep_cols = [c for c in ["GEOID", "NAME", "NAMELSAD", "geometry"] if c in gdf.columns]
    gdf = gdf[keep_cols].copy()
    gdf["GEOID"] = gdf["GEOID"].astype(str).str.strip()
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=SIMPLIFY_TOLERANCE, preserve_topology=True)
    return gdf, tiger_url


def _fetch_acs_summary_table(
    session: requests.Session,
    year: int,
    table_id: str,
    estimate_col: str,
    out_col: str,
    cleaner,
) -> pd.DataFrame:
    """Fetch a single ACS 5-Year table-based summary file for PA census tracts."""
    url = f"{ACS_SF_BASE_URL}/{year}/table-based-SF/data/5YRData/acsdt5y{year}-{table_id}.dat"
    resp = session.get(url, timeout=120)
    resp.raise_for_status()
    df_raw = pd.read_csv(
        io.StringIO(resp.text),
        sep="|",
        usecols=["GEO_ID", estimate_col],
        dtype=str,
    )
    pa_tracts = df_raw[
        df_raw["GEO_ID"].str.startswith(f"1400000US{PA_STATE_FIPS}", na=False)
    ].copy()
    pa_tracts["GEOID"] = pa_tracts["GEO_ID"].str.slice(-11)
    pa_tracts[out_col] = cleaner(pa_tracts[estimate_col])
    return pa_tracts[["GEOID", out_col]].drop_duplicates(subset=["GEOID"]).copy()


def fetch_acs_b25077(
    session: requests.Session,
    year: int,
    mode: str,
    api_key: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Fetch ACS 5-Year B25077_001E, B19013_001E, and B01003_001E for all PA Census tracts."""
    if mode == "api":
        base_url = f"{ACS_API_BASE_URL}/{year}/acs/acs5"
        vars_param = "B25077_001E,B19013_001E,B01003_001E"
        endpoint = f"{base_url}?get={vars_param}&for=tract:*&in=state:{PA_STATE_FIPS}&in=county:*"
        params: list[tuple[str, str]] = [
            ("get", vars_param),
            ("for", "tract:*"),
            ("in", f"state:{PA_STATE_FIPS}"),
            ("in", "county:*"),
        ]
        if api_key:
            params.append(("key", api_key))
        try:
            resp = session.get(base_url, params=params, timeout=60)
            resp.raise_for_status()
        except requests.RequestException as exc:
            status_code = exc.response.status_code if exc.response is not None else None
            if status_code is not None:
                raise RuntimeError(
                    f"ACS API request failed with HTTP {status_code} for {endpoint}."
                ) from None
            raise RuntimeError(
                f"ACS API request failed ({exc.__class__.__name__}) for {endpoint}."
            ) from None
        rows = resp.json()
        if not isinstance(rows, list) or len(rows) < 2:
            raise ValidationError(f"ACS API returned unexpected payload for {year}.")
        df = pd.DataFrame(rows[1:], columns=rows[0])
        df["GEOID"] = (
            df["state"].astype(str).str.zfill(2)
            + df["county"].astype(str).str.zfill(3)
            + df["tract"].astype(str).str.zfill(6)
        )
        df["median_home_value"] = clean_acs_home_values(df["B25077_001E"])
        if "B19013_001E" in df.columns:
            df["median_household_income"] = clean_acs_home_values(df["B19013_001E"])
        else:
            df["median_household_income"] = np.nan
        if "B01003_001E" in df.columns:
            df["total_population"] = clean_acs_nonnegative_values(df["B01003_001E"])
        else:
            df["total_population"] = np.nan
        return (
            df[["GEOID", "median_home_value", "median_household_income", "total_population"]]
            .drop_duplicates(subset=["GEOID"])
            .copy(),
            endpoint,
        )

    endpoint = f"{ACS_SF_BASE_URL}/{year}/table-based-SF/data/5YRData/acsdt5y{year}-b25077.dat"
    df_merged = _fetch_acs_summary_table(
        session, year, "b25077", "B25077_E001", "median_home_value", clean_acs_home_values
    )
    for table_id, est_col, out_col, cleaner in (
        ("b19013", "B19013_E001", "median_household_income", clean_acs_home_values),
        ("b01003", "B01003_E001", "total_population", clean_acs_nonnegative_values),
    ):
        try:
            df_extra = _fetch_acs_summary_table(session, year, table_id, est_col, out_col, cleaner)
            df_merged = df_merged.merge(df_extra, on="GEOID", how="left")
        except (requests.RequestException, ValueError, KeyError):
            df_merged[out_col] = np.nan
    return df_merged, endpoint


def discover_arcgis_layer(session: requests.Session, service_url: str) -> tuple[int, str]:
    """Discover the primary feature layer ID and name from an ArcGIS FeatureServer."""
    resp = session.get(f"{service_url}?f=json", timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    meta = resp.json()
    if "error" in meta:
        raise RuntimeError(f"ArcGIS service error for {service_url}: {meta['error']}")
    layers = meta.get("layers", [])
    if not layers:
        raise RuntimeError(f"No layers found in ArcGIS service {service_url}")
    return int(layers[0]["id"]), str(layers[0]["name"])


def fetch_arcgis_pa_layer(
    session: requests.Session,
    service_url: str,
    layer_type: str,
) -> tuple[gpd.GeoDataFrame, str, str]:
    """Fetch paginated PA features from a HUD ArcGIS FeatureServer."""
    layer_id, layer_name = discover_arcgis_layer(session, service_url)
    query_url = f"{service_url}/{layer_id}/query"

    if layer_type == "QCT":
        out_fields = "GEOID,TRACT,NAME"
        where_clause = f"GEOID LIKE '{PA_STATE_FIPS}%'"
        designation = "HUD Distressed Area (QCT)"
        vintage_match = re.search(r"(20\d{2})", layer_name)
        vintage = vintage_match.group(1) if vintage_match else layer_name
    elif layer_type == "OZ":
        out_fields = "GEOID10,TRACT,STATE_NAME"
        where_clause = f"STATE='{PA_STATE_FIPS}'"
        designation = "Federal Opportunity Zone"
        vintage = "2018 Designation (2010 Census Tracts)"
    else:
        raise ValueError(f"Unsupported ArcGIS layer_type: {layer_type}")

    all_features: list[dict[str, Any]] = []
    offset = 0
    page_size = 1000
    while offset < 10_000:
        params = {
            "where": where_clause,
            "outFields": out_fields,
            "resultRecordCount": page_size,
            "resultOffset": offset,
            "f": "geojson",
        }
        resp = session.get(query_url, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        if "error" in payload:
            raise RuntimeError(f"ArcGIS query error on {query_url}: {payload['error']}")
        features = payload.get("features", [])
        if not features:
            break
        all_features.extend(features)
        if len(features) < page_size:
            break
        offset += page_size

    if not all_features:
        raise ValidationError(f"No PA features returned from {query_url} ({layer_type}).")

    gdf = gpd.GeoDataFrame.from_features(
        {"type": "FeatureCollection", "features": all_features}, crs="EPSG:4326"
    )
    if layer_type == "OZ" and "GEOID10" in gdf.columns:
        gdf = gdf.rename(columns={"GEOID10": "GEOID"})
    gdf["GEOID"] = gdf["GEOID"].astype(str).str.strip()
    if "TRACT" in gdf.columns:
        gdf["TRACT"] = gdf["TRACT"].astype(str).str.strip()
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=SIMPLIFY_TOLERANCE, preserve_topology=True)
    gdf["Designation"] = designation
    return gdf, query_url, vintage


def discover_wprdc_permit_resource(session: requests.Session) -> tuple[str, str, str]:
    """Discover the active WPRDC CKAN datastore resource for Pittsburgh PLI building permits."""
    resources: list[dict[str, Any]] = []
    pkg_show_url = f"{WPRDC_CKAN_BASE_URL}/package_show"
    try:
        resp = session.get(
            pkg_show_url,
            params={"id": WPRDC_PERMITS_PACKAGE_ID},
            timeout=REQUEST_TIMEOUT,
        )
        if resp.status_code == 200:
            payload = resp.json()
            if payload.get("success") and isinstance(payload.get("result"), dict):
                resources = payload["result"].get("resources", [])
    except (requests.RequestException, ValueError):
        resources = []

    if not resources:
        search_url = f"{WPRDC_CKAN_BASE_URL}/package_search"
        resp = session.get(
            search_url,
            params={"q": "pittsburgh pli permits", "rows": 5},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
        for pkg in payload.get("result", {}).get("results", []):
            if (
                pkg.get("name") == WPRDC_PERMITS_PACKAGE_ID
                or "pli" in str(pkg.get("title", "")).lower()
            ):
                resources.extend(pkg.get("resources", []))

    active = [r for r in resources if r.get("datastore_active") and r.get("id")]
    if not active:
        raise RuntimeError(
            f"Unable to discover active WPRDC datastore resource for package '{WPRDC_PERMITS_PACKAGE_ID}'."
        )

    def _sort_key(res: dict[str, Any]) -> tuple[int, str]:
        is_csv = 1 if str(res.get("format", "")).upper() == "CSV" else 0
        modified = str(res.get("last_modified") or res.get("created") or "")
        return (is_csv, modified)

    active.sort(key=_sort_key, reverse=True)
    chosen = active[0]
    return (
        str(chosen["id"]),
        str(chosen.get("name") or "PLI Permits"),
        str(chosen.get("last_modified") or chosen.get("created") or ""),
    )


def fetch_wprdc_commercial_permits(
    session: requests.Session,
    limit: int = WPRDC_PERMITS_LIMIT,
) -> tuple[gpd.GeoDataFrame, str, str, str]:
    """Fetch and normalize Pittsburgh commercial building permits from the active WPRDC resource."""
    resource_id, resource_name, last_modified = discover_wprdc_permit_resource(session)
    sql_url = f"{WPRDC_CKAN_BASE_URL}/datastore_search_sql"
    search_url = f"{WPRDC_CKAN_BASE_URL}/datastore_search"

    records: list[dict[str, Any]] = []
    endpoint_url = f"{search_url}?resource_id={resource_id}"

    sql_query = (
        f"SELECT permit_id, permit_type, work_description, address, neighborhood, "
        f"issue_date, commercial_or_residential, total_project_value, latitude, longitude "
        f'FROM "{resource_id}" '
        f"WHERE commercial_or_residential = 'Commercial' "
        f"AND total_project_value > 0 "
        f"AND latitude IS NOT NULL AND longitude IS NOT NULL "
        f"ORDER BY issue_date DESC LIMIT {int(limit)}"
    )
    try:
        resp = session.get(sql_url, params={"sql": sql_query}, timeout=REQUEST_TIMEOUT)
        if resp.status_code == 200:
            payload = resp.json()
            if payload.get("success"):
                records = payload.get("result", {}).get("records", [])
    except (requests.RequestException, ValueError):
        records = []

    if not records:
        resp = session.get(
            search_url,
            params={
                "resource_id": resource_id,
                "filters": json.dumps({"commercial_or_residential": "Commercial"}),
                "limit": int(limit),
            },
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("success"):
            raise RuntimeError(f"WPRDC datastore_search failed for resource {resource_id}.")
        records = payload.get("result", {}).get("records", [])

    if not records:
        raise ValidationError(
            f"No commercial permit records returned for WPRDC resource {resource_id}."
        )

    df = pd.DataFrame(records)
    cost_col = "total_project_value" if "total_project_value" in df.columns else "estimated_cost"
    lat_col = "latitude" if "latitude" in df.columns else "y"
    lon_col = "longitude" if "longitude" in df.columns else "x"

    missing_source_cols = [c for c in (cost_col, lat_col, lon_col) if c not in df.columns]
    if missing_source_cols:
        raise ValidationError(
            f"wprdc_permits: missing expected source columns {missing_source_cols} "
            f"in resource {resource_id}."
        )

    df["cost"] = pd.to_numeric(df[cost_col], errors="coerce")
    df["latitude"] = pd.to_numeric(df[lat_col], errors="coerce")
    df["longitude"] = pd.to_numeric(df[lon_col], errors="coerce")

    valid_mask = (
        df["cost"].notna()
        & (df["cost"] > 0)
        & df["latitude"].notna()
        & df["longitude"].notna()
        & df["latitude"].between(PA_LAT_MIN, PA_LAT_MAX)
        & df["longitude"].between(PA_LON_MIN, PA_LON_MAX)
    )
    df = df.loc[valid_mask].copy()
    if df.empty:
        raise ValidationError(
            f"wprdc_permits: no valid positive-cost commercial permits within PA bounds "
            f"for resource {resource_id}."
        )

    keep_cols = [
        c
        for c in (
            "permit_id",
            "permit_type",
            "work_description",
            "address",
            "neighborhood",
            "issue_date",
            "cost",
            "latitude",
            "longitude",
        )
        if c in df.columns
    ]
    df = df[keep_cols].copy()
    df["cost"] = df["cost"].astype("float64")
    df["latitude"] = df["latitude"].astype("float64")
    df["longitude"] = df["longitude"].astype("float64")

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )

    vintage_date = (
        last_modified[:10] if last_modified else dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    )
    vintage = f"{resource_name} (Resource {resource_id[:8]}, updated {vintage_date})"
    return gdf, endpoint_url, vintage, resource_id


def build_overpass_bbox_query(
    south: float,
    west: float,
    north: float,
    east: float,
    timeout: int = 90,
) -> str:
    """Build a compact Overpass QL query returning tag-filtered POI centers within a bbox."""
    clauses = []
    for tag_key, allowed_values in OSM_TAGS.items():
        pattern = "|".join(re.escape(val) for val in allowed_values)
        clauses.append(f'  nwr["{tag_key}"~"^({pattern})$"]({south},{west},{north},{east});')
    body = "\n".join(clauses)
    return f"[out:json][timeout:{int(timeout)}];\n(\n{body}\n);\nout center tags;"


def parse_overpass_elements(elements: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    """Normalize raw Overpass JSON elements into a deduplicated PA GeoDataFrame."""
    allowed_sets = {k: set(v) for k, v in OSM_TAGS.items()}
    seen_ids: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []

    for el in elements or []:
        if not isinstance(el, dict):
            continue
        el_type = str(el.get("type") or "")
        el_id = str(el.get("id") or "")
        if el_type and el_id:
            key = (el_type, el_id)
            if key in seen_ids:
                continue
            seen_ids.add(key)

        center = el.get("center") if isinstance(el.get("center"), dict) else {}
        raw_lat = el.get("lat") if el.get("lat") is not None else center.get("lat")
        raw_lon = el.get("lon") if el.get("lon") is not None else center.get("lon")
        try:
            lat = float(raw_lat)
            lon = float(raw_lon)
        except (TypeError, ValueError):
            continue
        if not (PA_LAT_MIN <= lat <= PA_LAT_MAX and PA_LON_MIN <= lon <= PA_LON_MAX):
            continue

        tags = el.get("tags") if isinstance(el.get("tags"), dict) else {}
        record: dict[str, Any] = {"latitude": lat, "longitude": lon}
        matched_any = False
        for tag_key, allowed in allowed_sets.items():
            raw_val = tags.get(tag_key)
            val_str = str(raw_val).strip().lower() if raw_val is not None else ""
            if val_str in allowed:
                record[tag_key] = val_str
                matched_any = True
            else:
                record[tag_key] = None

        if matched_any:
            rows.append(record)

    if not rows:
        return gpd.GeoDataFrame(
            columns=["amenity", "shop", "healthcare", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    df = pd.DataFrame(rows)
    gdf = gpd.GeoDataFrame(
        df[["amenity", "shop", "healthcare"]],
        geometry=gpd.points_from_xy(df["longitude"], df["latitude"]),
        crs="EPSG:4326",
    )
    return gdf


def fetch_pa_osm_amenities(
    session: requests.Session,
    gdf_tiger: gpd.GeoDataFrame | None = None,
    endpoints: tuple[str, ...] = OSM_OVERPASS_ENDPOINTS,
    tiles: tuple[tuple[float, float, float, float], ...] = PA_OSM_BBOX_TILES,
    timeout: int = 90,
    tile_delay_seconds: float = 1.0,
) -> tuple[gpd.GeoDataFrame, str, str]:
    """Fetch PA OpenStreetMap amenities in 4 bbox tiles with Overpass mirror rotation."""
    all_elements: list[dict[str, Any]] = []
    used_endpoints: list[str] = []

    for tile_idx, (south, west, north, east) in enumerate(tiles):
        query = build_overpass_bbox_query(south, west, north, east, timeout=timeout)
        tile_elements: list[dict[str, Any]] | None = None
        last_error: Exception | None = None

        for endpoint in endpoints:
            try:
                resp = session.post(endpoint, data={"data": query}, timeout=timeout + 15)
                resp.raise_for_status()
                payload = resp.json()
                if not isinstance(payload, dict) or "elements" not in payload:
                    raise RuntimeError(f"Malformed Overpass JSON payload from {endpoint}.")
                tile_elements = payload["elements"]
                if endpoint not in used_endpoints:
                    used_endpoints.append(endpoint)
                break
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = exc
                continue

        if tile_elements is None:
            raise RuntimeError(
                f"All Overpass endpoints failed for PA tile {tile_idx + 1}/{len(tiles)} "
                f"({last_error.__class__.__name__ if last_error else 'unknown error'})."
            )
        all_elements.extend(tile_elements)
        if tile_delay_seconds > 0 and tile_idx < len(tiles) - 1:
            time.sleep(tile_delay_seconds)

    gdf_osm = parse_overpass_elements(all_elements)
    if gdf_osm.empty:
        raise ValidationError("osm_amenities: Overpass returned 0 matching PA amenities.")

    if gdf_tiger is not None and not gdf_tiger.empty and "GEOID" in gdf_tiger.columns:
        tracts_for_join = gdf_tiger[["GEOID", "geometry"]].copy()
        if tracts_for_join.crs is None:
            tracts_for_join = tracts_for_join.set_crs("EPSG:4326")
        elif tracts_for_join.crs.to_epsg() != 4326:
            tracts_for_join = tracts_for_join.to_crs("EPSG:4326")
        joined = gpd.sjoin(gdf_osm, tracts_for_join, how="inner", predicate="intersects")
        joined = joined[~joined.index.duplicated(keep="first")].reset_index(drop=True)
        gdf_osm = joined[["GEOID", "amenity", "shop", "healthcare", "geometry"]].copy()
        gdf_osm["GEOID"] = gdf_osm["GEOID"].astype(str).str.strip()

    today_str = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d")
    vintage = f"OpenStreetMap Overpass Extract ({today_str})"
    endpoint_label = used_endpoints[0] if used_endpoints else endpoints[0]
    return gdf_osm, endpoint_label, vintage


def validate_geodataframe(
    gdf: gpd.GeoDataFrame,
    dataset_name: str,
    required_columns: list[str],
    require_pa_geoid: bool = True,
) -> None:
    """Validate schema, non-empty row count, geometries, and PA GEOID prefixes."""
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise ValidationError(f"{dataset_name}: expected GeoDataFrame, got {type(gdf).__name__}")
    if gdf.empty:
        raise ValidationError(f"{dataset_name}: dataset is empty (0 rows).")

    missing = [col for col in required_columns if col not in gdf.columns]
    if missing:
        raise ValidationError(f"{dataset_name}: missing required columns {missing}.")

    if gdf.geometry.isna().any() or gdf.geometry.is_empty.any():
        raise ValidationError(f"{dataset_name}: contains null or empty geometries.")

    if require_pa_geoid:
        geoids = gdf["GEOID"].astype(str).str.strip()
        if geoids.isna().any() or (geoids == "").any():
            raise ValidationError(f"{dataset_name}: contains blank or null GEOID values.")
        non_pa = geoids[~geoids.str.startswith(PA_STATE_FIPS)]
        if not non_pa.empty:
            sample = non_pa.head(5).tolist()
            raise ValidationError(
                f"{dataset_name}: found {len(non_pa)} GEOIDs without PA prefix '{PA_STATE_FIPS}' "
                f"(examples: {sample})."
            )


def validate_tracts_snapshot(gdf_tracts: gpd.GeoDataFrame) -> None:
    """Validate combined TIGER + LODES8 + ACS tracts GeoDataFrame."""
    expanded_change_cols = [f"{col}_change" for col in EXPANDED_PROFILE_COLUMNS]
    required = [
        "GEOID",
        "baseline_jobs",
        "start_jobs",
        "baseline_high_wage_jobs",
        "job_growth",
        "high_wage_growth",
        "median_home_value",
        "median_household_income",
        "total_population",
        *EXPANDED_PROFILE_COLUMNS,
        *expanded_change_cols,
        "geometry",
    ]
    validate_geodataframe(gdf_tracts, "pa_tracts_lodes8_acs", required, require_pa_geoid=True)

    valid_home_vals = gdf_tracts["median_home_value"].dropna()
    if valid_home_vals.empty:
        raise ValidationError("pa_tracts_lodes8_acs: no valid ACS B25077_001E home values found.")
    if (valid_home_vals <= 0).any():
        raise ValidationError(
            "pa_tracts_lodes8_acs: found non-positive ACS B25077_001E values; "
            "suppression codes must be converted to NaN."
        )

    valid_income = gdf_tracts["median_household_income"].dropna()
    if valid_income.empty:
        raise ValidationError(
            "pa_tracts_lodes8_acs: no valid ACS B19013_001E median household income values found."
        )
    if (valid_income <= 0).any():
        raise ValidationError(
            "pa_tracts_lodes8_acs: found non-positive ACS B19013_001E median household income; "
            "suppression codes must be converted to NaN."
        )

    valid_pop = gdf_tracts["total_population"].dropna()
    if valid_pop.empty:
        raise ValidationError(
            "pa_tracts_lodes8_acs: no valid ACS B01003_001E total population values found."
        )
    if (valid_pop < 0).any():
        raise ValidationError(
            "pa_tracts_lodes8_acs: found negative ACS B01003_001E total population; "
            "suppression codes must be converted to NaN."
        )

    for col in EXPANDED_PROFILE_COLUMNS:
        col_vals = pd.to_numeric(gdf_tracts[col], errors="coerce")
        if col_vals.isna().any() or (col_vals < 0).any():
            raise ValidationError(
                f"pa_tracts_lodes8_acs: LODES8 column '{col}' contains null or negative counts."
            )

    for change_col in expanded_change_cols:
        change_vals = pd.to_numeric(gdf_tracts[change_col], errors="coerce")
        if change_vals.isna().any():
            raise ValidationError(
                f"pa_tracts_lodes8_acs: LODES8 change column '{change_col}' contains null or non-numeric values."
            )


def validate_permits_snapshot(gdf_permits: gpd.GeoDataFrame) -> None:
    """Validate WPRDC commercial building permits GeoDataFrame."""
    required = ["cost", "latitude", "longitude", "geometry"]
    validate_geodataframe(gdf_permits, "wprdc_permits", required, require_pa_geoid=False)

    costs = pd.to_numeric(gdf_permits["cost"], errors="coerce")
    if costs.isna().any() or (costs <= 0).any():
        raise ValidationError(
            "wprdc_permits: all published commercial permits must have positive cost > 0."
        )

    lats = pd.to_numeric(gdf_permits["latitude"], errors="coerce")
    lons = pd.to_numeric(gdf_permits["longitude"], errors="coerce")
    if lats.isna().any() or lons.isna().any():
        raise ValidationError("wprdc_permits: contains null latitude or longitude values.")
    if (
        not lats.between(PA_LAT_MIN, PA_LAT_MAX).all()
        or not lons.between(PA_LON_MIN, PA_LON_MAX).all()
    ):
        raise ValidationError(
            f"wprdc_permits: coordinates out of Pennsylvania bounds "
            f"(lat [{PA_LAT_MIN}, {PA_LAT_MAX}], lon [{PA_LON_MIN}, {PA_LON_MAX}])."
        )


def validate_osm_snapshot(gdf_osm: gpd.GeoDataFrame) -> None:
    """Validate Pennsylvania OpenStreetMap amenities GeoDataFrame."""
    required = ["amenity", "shop", "healthcare", "geometry"]
    require_pa_geoid = "GEOID" in gdf_osm.columns
    validate_geodataframe(
        gdf_osm,
        "osm_amenities",
        required,
        require_pa_geoid=require_pa_geoid,
    )
    has_tag = gdf_osm["amenity"].notna() | gdf_osm["shop"].notna() | gdf_osm["healthcare"].notna()
    if not has_tag.all():
        raise ValidationError(
            "osm_amenities: every row must have at least one non-null amenity, shop, or healthcare tag."
        )
    ys = gdf_osm.geometry.y
    xs = gdf_osm.geometry.x
    if not ys.between(PA_LAT_MIN, PA_LAT_MAX).all() or not xs.between(PA_LON_MIN, PA_LON_MAX).all():
        raise ValidationError(
            f"osm_amenities: coordinates out of Pennsylvania bounds "
            f"(lat [{PA_LAT_MIN}, {PA_LAT_MAX}], lon [{PA_LON_MIN}, {PA_LON_MAX}])."
        )


def build_and_write_snapshots(output_dir: Path, api_key: str | None = None) -> dict[str, Any]:
    """Fetch, validate, stage, and atomically publish all versioned snapshots and manifest."""
    output_dir.mkdir(parents=True, exist_ok=True)
    session = _http_session()
    now_utc = dt.datetime.now(dt.UTC)
    refreshed_at_utc = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    snapshot_id = now_utc.strftime("%Y%m%dT%H%M%SZ")

    print("Discovering latest upstream federal dataset vintages...")
    lodes_start, lodes_end = discover_latest_lodes_years(session)
    tiger_year = discover_latest_tiger_year(session)
    acs_year, acs_mode = discover_latest_acs_year(session, api_key=api_key)
    print(
        f"  LODES8: {lodes_start}-{lodes_end} | TIGER: {tiger_year} | "
        f"ACS 5-Year: {acs_year} ({acs_mode})"
    )

    print("Fetching Census LODES8 WAC data...")
    df_jobs, lodes_endpoint = fetch_lodes8(lodes_start, lodes_end)

    print("Fetching Census TIGER/Line PA tracts...")
    gdf_tiger, tiger_endpoint = fetch_tiger_tracts(tiger_year)

    print("Fetching Census ACS 5-Year B25077_001E median home values...")
    df_acs, acs_endpoint = fetch_acs_b25077(session, acs_year, acs_mode, api_key=api_key)

    print("Fetching HUD Qualified Census Tracts (QCT)...")
    gdf_qct, qct_endpoint, qct_vintage = fetch_arcgis_pa_layer(session, HUD_QCT_SERVICE_URL, "QCT")

    print("Fetching HUD Opportunity Zones (OZ)...")
    gdf_oz, oz_endpoint, oz_vintage = fetch_arcgis_pa_layer(session, HUD_OZ_SERVICE_URL, "OZ")
    print("Fetching WPRDC Pittsburgh Commercial Building Permits...")
    gdf_permits, permits_endpoint, permits_vintage, permits_resource_id = (
        fetch_wprdc_commercial_permits(session)
    )

    print("Fetching OpenStreetMap Pennsylvania commercial & civic amenities...")
    osm_refreshed_at_utc = refreshed_at_utc
    try:
        gdf_osm, osm_endpoint, osm_vintage = fetch_pa_osm_amenities(session, gdf_tiger=gdf_tiger)
    except (ValidationError, RuntimeError, requests.RequestException) as osm_exc:
        # Preserve prior validated OSM snapshot if Overpass is temporarily unreachable
        existing_manifest_path = output_dir / "data_manifest.json"
        carried_forward = False
        if existing_manifest_path.exists():
            try:
                prev_manifest = json.loads(existing_manifest_path.read_text(encoding="utf-8"))
                prev_osm_meta = prev_manifest.get("datasets", {}).get("osm_amenities")
                if isinstance(prev_osm_meta, dict) and prev_osm_meta.get("file"):
                    prev_osm_path = output_dir / str(prev_osm_meta["file"])
                    if prev_osm_path.exists():
                        prev_gdf = gpd.read_parquet(prev_osm_path)
                        validate_osm_snapshot(prev_gdf)
                        gdf_osm = prev_gdf
                        osm_endpoint = str(
                            prev_osm_meta.get("upstream_endpoint") or OSM_OVERPASS_ENDPOINTS[0]
                        )
                        osm_vintage = str(
                            prev_osm_meta.get("vintage") or "Carried-Forward Snapshot"
                        )
                        osm_refreshed_at_utc = str(
                            prev_osm_meta.get("refreshed_at_utc") or refreshed_at_utc
                        )
                        carried_forward = True
                        print(
                            f"WARNING: Overpass refresh failed ({osm_exc}); "
                            f"carrying forward validated OSM snapshot ({len(gdf_osm):,} records).",
                            file=sys.stderr,
                        )
            except (OSError, ValueError, ValidationError):
                carried_forward = False
        if not carried_forward:
            raise

    # Merge TIGER + LODES8 + ACS on 11-digit PA GEOID
    gdf_tracts = gdf_tiger.merge(df_jobs, on="GEOID", how="left")
    int_fill_cols = [
        "baseline_jobs",
        "start_jobs",
        "baseline_high_wage_jobs",
        "start_high_wage_jobs",
        "job_growth",
        "high_wage_growth",
        *[col for col in EXPANDED_PROFILE_COLUMNS if col in gdf_tracts.columns],
        *[
            f"{col}_change"
            for col in EXPANDED_PROFILE_COLUMNS
            if f"{col}_change" in gdf_tracts.columns
        ],
    ]
    for col in int_fill_cols:
        gdf_tracts[col] = gdf_tracts[col].fillna(0).astype("int64")

    gdf_tracts = gdf_tracts.merge(df_acs, on="GEOID", how="left")

    # Validate everything BEFORE writing or touching existing snapshots
    print("Validating datasets...")
    validate_tracts_snapshot(gdf_tracts)
    validate_geodataframe(gdf_qct, "hud_qct", ["GEOID", "TRACT", "NAME", "Designation", "geometry"])
    validate_geodataframe(
        gdf_oz, "opportunity_zones", ["GEOID", "TRACT", "STATE_NAME", "Designation", "geometry"]
    )
    validate_permits_snapshot(gdf_permits)
    validate_osm_snapshot(gdf_osm)

    tracts_filename = f"pa_tracts_lodes8_acs_{snapshot_id}.parquet"
    qct_filename = f"pa_qct_{snapshot_id}.parquet"
    oz_filename = f"pa_oz_{snapshot_id}.parquet"
    permits_filename = f"pa_permits_{snapshot_id}.parquet"
    osm_filename = f"pa_osm_amenities_{snapshot_id}.parquet"

    acs_valid_count = int(gdf_tracts["median_home_value"].notna().sum())
    acs_suppressed_count = int(gdf_tracts["median_home_value"].isna().sum())
    income_valid_count = int(gdf_tracts["median_household_income"].notna().sum())
    income_suppressed_count = int(gdf_tracts["median_household_income"].isna().sum())
    population_valid_count = int(gdf_tracts["total_population"].notna().sum())
    population_suppressed_count = int(gdf_tracts["total_population"].isna().sum())

    manifest: dict[str, Any] = {
        "schema_version": 2,
        "has_expanded_profile": True,
        "snapshot_id": snapshot_id,
        "refreshed_at_utc": refreshed_at_utc,
        "geometry_simplify_tolerance": SIMPLIFY_TOLERANCE,
        "datasets": {
            "lodes8": {
                "name": "Census LODES8 WAC (Workplace Area Characteristics)",
                "vintage": f"{lodes_start}-{lodes_end}",
                "start_year": lodes_start,
                "end_year": lodes_end,
                "source_agency": "U.S. Census Bureau (LEHD)",
                "upstream_endpoint": lodes_endpoint,
                "record_count": len(df_jobs),
                "has_expanded_profile_columns": True,
                "expanded_profile_column_count": len(EXPANDED_PROFILE_COLUMNS),
                "refreshed_at_utc": refreshed_at_utc,
                "file": tracts_filename,
            },
            "tiger_tracts": {
                "name": "Census TIGER/Line Pennsylvania Tracts",
                "vintage": str(tiger_year),
                "source_agency": "U.S. Census Bureau (Geography Division)",
                "upstream_endpoint": tiger_endpoint,
                "record_count": len(gdf_tracts),
                "refreshed_at_utc": refreshed_at_utc,
                "file": tracts_filename,
            },
            "acs_b25077": {
                "name": "ACS 5-Year Median Value of Owner-Occupied Housing (B25077_001E)",
                "vintage": f"{acs_year - 4}-{acs_year} ({acs_year} ACS 5-Year)",
                "year": acs_year,
                "source_agency": "U.S. Census Bureau (American Community Survey)",
                "upstream_endpoint": acs_endpoint,
                "record_count": len(df_acs),
                "valid_value_count": acs_valid_count,
                "suppressed_count": acs_suppressed_count,
                "income_valid_value_count": income_valid_count,
                "income_suppressed_count": income_suppressed_count,
                "population_valid_value_count": population_valid_count,
                "population_suppressed_count": population_suppressed_count,
                "refreshed_at_utc": refreshed_at_utc,
                "file": tracts_filename,
            },
            "hud_qct": {
                "name": "HUD Qualified Census Tracts (QCT)",
                "vintage": qct_vintage,
                "source_agency": "U.S. Department of Housing and Urban Development (HUD)",
                "upstream_endpoint": qct_endpoint,
                "record_count": len(gdf_qct),
                "refreshed_at_utc": refreshed_at_utc,
                "file": qct_filename,
            },
            "opportunity_zones": {
                "name": "Federal Qualified Opportunity Zones (OZ)",
                "vintage": oz_vintage,
                "source_agency": "U.S. Department of Housing and Urban Development (HUD) / U.S. Treasury",
                "upstream_endpoint": oz_endpoint,
                "record_count": len(gdf_oz),
                "refreshed_at_utc": refreshed_at_utc,
                "file": oz_filename,
            },
            "wprdc_permits": {
                "name": "Western PA Regional Data Center Commercial Building Permits (Pittsburgh)",
                "vintage": permits_vintage,
                "resource_id": permits_resource_id,
                "source_agency": "City of Pittsburgh Department of Permits, Licenses, and Inspections (WPRDC)",
                "upstream_endpoint": permits_endpoint,
                "record_count": len(gdf_permits),
                "refreshed_at_utc": refreshed_at_utc,
                "file": permits_filename,
            },
            "osm_amenities": {
                "name": "OpenStreetMap Pennsylvania Commercial & Civic Amenities",
                "vintage": osm_vintage,
                "source_agency": "OpenStreetMap Contributors (Overpass API)",
                "upstream_endpoint": osm_endpoint,
                "record_count": len(gdf_osm),
                "refreshed_at_utc": osm_refreshed_at_utc,
                "file": osm_filename,
            },
        },
    }

    # Stage writes in a temporary directory inside output_dir and verify read-back
    staging_dir = Path(tempfile.mkdtemp(prefix=".staging_", dir=str(output_dir)))
    try:
        staged_tracts = staging_dir / tracts_filename
        staged_qct = staging_dir / qct_filename
        staged_oz = staging_dir / oz_filename
        staged_permits = staging_dir / permits_filename
        staged_osm = staging_dir / osm_filename
        staged_manifest = staging_dir / "data_manifest.json"

        gdf_tracts.to_parquet(staged_tracts, index=False, compression="snappy")
        gdf_qct.to_parquet(staged_qct, index=False, compression="snappy")
        gdf_oz.to_parquet(staged_oz, index=False, compression="snappy")
        gdf_permits.to_parquet(staged_permits, index=False, compression="snappy")
        gdf_osm.to_parquet(staged_osm, index=False, compression="snappy")
        staged_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        # Verify read-back of staged Parquet files
        validate_tracts_snapshot(gpd.read_parquet(staged_tracts))
        validate_geodataframe(
            gpd.read_parquet(staged_qct),
            "hud_qct_readback",
            ["GEOID", "TRACT", "NAME", "Designation", "geometry"],
        )
        validate_geodataframe(
            gpd.read_parquet(staged_oz),
            "opportunity_zones_readback",
            ["GEOID", "TRACT", "STATE_NAME", "Designation", "geometry"],
        )
        validate_permits_snapshot(gpd.read_parquet(staged_permits))
        validate_osm_snapshot(gpd.read_parquet(staged_osm))

        # Promote new Parquet files, then atomically replace data_manifest.json
        new_files = {tracts_filename, qct_filename, oz_filename, permits_filename, osm_filename}
        for fname in new_files:
            os.replace(staging_dir / fname, output_dir / fname)
        os.replace(staged_manifest, output_dir / "data_manifest.json")

        # Clean up superseded versioned Parquet snapshots
        for old_file in output_dir.glob("pa_*.parquet"):
            if old_file.name not in new_files:
                old_file.unlink()
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    print(f"Successfully wrote validated snapshots to {output_dir} (snapshot_id={snapshot_id}).")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Refresh PA Economic Gap Parquet snapshots.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory to write versioned Parquet snapshots and data_manifest.json.",
    )
    args = parser.parse_args(argv)
    api_key = os.environ.get("CENSUS_API_KEY") or None
    try:
        build_and_write_snapshots(args.output_dir, api_key=api_key)
    except (
        ValidationError,
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        requests.RequestException,
    ) as exc:
        safe_details = redact_secrets(str(exc), api_key=api_key)
        print(
            f"ERROR: Data refresh failed; existing snapshots were preserved. Details: {safe_details}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
