"""Verify live upstream feeds for econ_dev and write data_manifest.json."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import requests


HEADERS = {"User-Agent": "econ-dev-data-refresh-ci/1.0"}
TIMEOUT_SECONDS = 20

UPSTREAM_SOURCES = [
    {
        "name": "census_lodes8_pa_crosswalk",
        "url": "https://lehd.ces.census.gov/data/lodes/LODES8/pa/pa_xwalk.csv.gz",
        "kind": "head",
    },
    {
        "name": "census_lodes8_pa_wac_2021",
        "url": "https://lehd.ces.census.gov/data/lodes/LODES8/pa/wac/pa_wac_S000_JT00_2021.csv.gz",
        "kind": "head",
    },
    {
        "name": "census_lodes8_pa_wac_2016",
        "url": "https://lehd.ces.census.gov/data/lodes/LODES8/pa/wac/pa_wac_S000_JT00_2016.csv.gz",
        "kind": "head",
    },
    {
        "name": "census_tiger_2021_pa_tracts",
        "url": "https://www2.census.gov/geo/tiger/TIGER2021/TRACT/tl_2021_42_tract.zip",
        "kind": "head",
    },
    {
        "name": "wprdc_commercial_permits",
        "url": "https://data.wprdc.org/api/3/action/datastore_search",
        "kind": "wprdc",
        "params": {
            "resource_id": "20162fb2-7a09-43c1-b0b3-34e87754d9a8",
            "q": "COMMERCIAL",
            "limit": 5,
        },
        "expected_columns": ["estimated_cost"],
    },
    {
        "name": "hud_qualified_census_tracts_pa",
        "url": "https://services6.arcgis.com/zDzo4EZXf1AjkPjO/ArcGIS/rest/services/Qualified_Census_Tracts_2025/FeatureServer/0/query",
        "kind": "arcgis_count",
        "params": {
            "where": "GEOID LIKE '42%'",
            "returnCountOnly": "true",
            "f": "json",
        },
    },
    {
        "name": "hud_opportunity_zones_pa",
        "url": "https://services.arcgis.com/VTyQ9soqVukalItT/arcgis/rest/services/Opportunity_Zones/FeatureServer/0/query",
        "kind": "arcgis_count",
        "params": {
            "where": "TRACT LIKE '42%'",
            "returnCountOnly": "true",
            "f": "json",
        },
    },
]


def verify_source(source: dict) -> dict:
    checked_at = datetime.now(timezone.utc).isoformat()
    entry = {
        "source": source["name"],
        "url": source["url"],
        "checked_at": checked_at,
        "status": "ok",
        "record_count": None,
    }

    try:
        if source["kind"] == "head":
            resp = requests.head(source["url"], headers=HEADERS, timeout=TIMEOUT_SECONDS, allow_redirects=True)
            entry["http_status"] = resp.status_code
            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit():
                entry["content_length_bytes"] = int(content_length)
            if not resp.ok:
                entry["status"] = "error"
            elif content_length and int(content_length) == 0:
                entry["status"] = "error"
                entry["error"] = "Upstream file reported zero content length"
        elif source["kind"] == "wprdc":
            resp = requests.get(
                source["url"],
                params=source["params"],
                headers=HEADERS,
                timeout=TIMEOUT_SECONDS,
            )
            entry["http_status"] = resp.status_code
            resp.raise_for_status()
            payload = resp.json()
            result = payload.get("result", {})
            records = result.get("records", [])
            total = int(result.get("total", len(records)))
            entry["record_count"] = total
            if total <= 0 or not records:
                entry["status"] = "error"
                entry["error"] = "WPRDC query returned empty records"
            else:
                cols = set(records[0].keys())
                missing = [c for c in source.get("expected_columns", []) if c not in cols]
                if missing:
                    entry["status"] = "error"
                    entry["error"] = f"Missing expected columns: {missing}"
        elif source["kind"] == "arcgis_count":
            resp = requests.get(
                source["url"],
                params=source["params"],
                headers=HEADERS,
                timeout=TIMEOUT_SECONDS,
            )
            entry["http_status"] = resp.status_code
            resp.raise_for_status()
            payload = resp.json()
            count = payload.get("count")
            entry["record_count"] = count
            if not isinstance(count, int) or count <= 0:
                entry["status"] = "error"
                entry["error"] = f"Invalid or empty feature count: {count}"
    except Exception as exc:
        entry["status"] = "error"
        entry["error"] = str(exc)

    return entry


def main() -> int:
    results = [verify_source(src) for src in UPSTREAM_SOURCES]
    ok_count = sum(1 for r in results if r["status"] == "ok")

    manifest = {
        "repository": "redaxelnos/econ_dev",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sources_checked": len(results),
        "sources_healthy": ok_count,
        "datasets": results,
    }

    if ok_count == 0:
        print("All upstream data source checks failed; refusing to write manifest.", file=sys.stderr)
        return 1

    manifest_path = Path(__file__).resolve().parent.parent / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {manifest_path} ({ok_count}/{len(results)} sources healthy)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
