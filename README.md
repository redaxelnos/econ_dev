# Pennsylvania Economic & Infrastructure Gap Analysis

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + Folium + GeoPandas + OSMnx** spatial analytics and counterfactual Input-Output (I-O) simulation dashboard evaluating Pennsylvania census-tract job growth (U.S. Census LEHD LODES8), median home values (Census ACS 5-Year `B25077_001E`), federal distressed designations (HUD Qualified Census Tracts and Federal Opportunity Zones), Pittsburgh commercial permit velocity (WPRDC), and OpenStreetMap commercial and civic infrastructure gaps.

### Key Capabilities

- **Multi-Region Spatial Explorer:** Switch across Statewide PA, Pittsburgh, Philadelphia, Harrisburg, Allentown, Erie, Scranton, and Lancaster with keyboard-accessible map navigation and synchronized tract selection.
- **Job Growth & High-Wage Diagnostics:** Computes `2018–2023` (configurable) tract-level total job growth (`C000`) and high-wage job growth (`CE03`, >$40k/yr) from U.S. Census LEHD LODES8 Workplace Area Characteristics (WAC).
- **Investment Risk & Federal Designation Overlays:** Integrates HUD Qualified Census Tracts (QCT `2025`) and Federal Opportunity Zones (OZ) to classify tracts into investment risk and opportunity tiers.
- **Capital Velocity & Local Infrastructure:** Overlays Pittsburgh commercial building permits (WPRDC) and OpenStreetMap civic, healthcare, and commercial anchor amenities via `osmnx`.
- **Counterfactual Anchor I-O Simulator:** Deploy 29 illustrative commercial, institutional, and transit anchor profiles with dynamic urban/suburban/rural spillover halos to estimate local host jobs, regional spillover, municipal tax lift, and phased development timelines.
- **Live Provenance & Methodology Disclosures:** Documents active dataset vintages, 24-hour cache TTLs, and explicit labeling whenever live Census ACS home values fall back to modeled estimates.

## Live Demo

> **Status:** `pending_deployment` (see [`portfolio-metadata.json`](portfolio-metadata.json)). A verified public deployment URL has not yet been linked. Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `app.py` as the entrypoint (with `packages.txt` for native GIS libraries) or launch in GitHub Codespaces using `.devcontainer/devcontainer.json`. Once a public deployment URL is confirmed live, update `homepage_url` and `live_demo_status` in `portfolio-metadata.json`, link it here, and merge to `main` (which automatically runs [`.github/workflows/sync-metadata.yml`](.github/workflows/sync-metadata.yml) using a short-lived GitHub App token via `vars.METADATA_SYNC_APP_ID` / `secrets.METADATA_SYNC_APP_PRIVATE_KEY` or `vars.DATA_REFRESH_APP_ID` / `secrets.DATA_REFRESH_APP_PRIVATE_KEY` with `Administration: write`, optional fallback `secrets.METADATA_SYNC_TOKEN`, or `--dry-run` with a warning annotation on `push` if credentials are not configured); you can also trigger a live sync manually via `workflow_dispatch` or verify locally with `sync-github-metadata --dry-run` (or `--check-homepage`).

## Repository Contents

| Path | Description |
| :--- | :--- |
| [`app.py`](app.py) | Main Streamlit application, live Census/HUD/WPRDC/OSM loaders, Folium map, and counterfactual I-O impact dashboard. |
| [`lodes_aggregation.py`](lodes_aggregation.py) | Census LEHD LODES8 block-to-tract aggregation helpers. |
| [`simulation_utils.py`](simulation_utils.py) | Counterfactual anchor I-O spillover calculation helpers. |
| [`scenario_snapshots.py`](scenario_snapshots.py) | Scenario snapshot serialization and comparison utilities. |
| [`a11y_controls.py`](a11y_controls.py) | Keyboard-accessible map navigation controls and synchronized tract selector helpers. |
| [`a11y_helpers.py`](a11y_helpers.py) | Accessible summary cards, companion HTML tables, and WCAG-aligned helper styles. |
| [`data/data_manifest.json`](data/data_manifest.json) | Machine-readable snapshot provenance, upstream vintages, timestamps, and verified record counts. |
| [`portfolio-metadata.json`](portfolio-metadata.json) | Standardized GitHub repository metadata manifest (`description`, `topics`, `homepage_url`, `entrypoint`, `live_demo_status`). |
| [`packages/portfolio-docs-tooling/`](packages/portfolio-docs-tooling/) | Shared zero-dependency Python CLI package (`validate-readme-and-metadata`, `sync-github-metadata`) and canonical unit tests consumed across portfolio repositories. |
| [`.github/workflows/sync-metadata.yml`](.github/workflows/sync-metadata.yml) | Automated GitHub Actions workflow syncing `portfolio-metadata.json` on pushes to `main` touching metadata or sync files (falling back to `--dry-run` with a warning if App credentials are absent) and manual `workflow_dispatch` using a short-lived GitHub App token (`Administration: write`). |
| [`requirements.txt`](requirements.txt) | Exact-pinned Python 3.11 package dependencies compiled from `pyproject.toml`. |
| [`packages.txt`](packages.txt) | Native Linux GIS system libraries (`libspatialindex-dev`, `gdal-bin`, `libgdal-dev`) for GeoPandas and spatial indexing. |
| [`.streamlit/config.toml`](.streamlit/config.toml) | Shared light theme tokens aligned with the portfolio's Bootstrap Flatly palette. |
| [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) | GitHub Codespaces / VS Code Dev Container configuration installing `packages.txt` and `requirements.txt` and launching Streamlit on port `8501`. |
| [`.github/workflows/docs-check.yml`](.github/workflows/docs-check.yml) | Standalone GitHub Actions workflow validating `README.md` and `portfolio-metadata.json`. |
| [`tests/`](tests/) | Automated unit, spatial, and accessibility tests (`pytest`). |
| [`LICENSE`](LICENSE) | MIT License. |

## Local Setup & Running

### Option 1: GitHub Codespaces / Dev Container

Open the repository in GitHub Codespaces. `.devcontainer/devcontainer.json` automatically installs the native GIS packages in `packages.txt`, installs `requirements.txt`, opens `README.md` and `app.py`, and launches `streamlit run app.py` on port `8501`.

### Option 2: Local Python 3.11+ Environment

1. Install native geospatial system libraries listed in `packages.txt`:

   On Debian/Ubuntu:
   ```bash
   sudo apt-get update && sudo apt-get install -y libspatialindex-dev gdal-bin libgdal-dev
   ```

   On macOS (via Homebrew):
   ```bash
   brew install gdal spatialindex
   ```

2. Create a virtual environment and install pinned dependencies:
   ```bash
   git clone https://github.com/redaxelnos/econ_dev.git
   cd econ_dev
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

### Run Automated Tests & Documentation Checks

```bash
pytest
pip install --no-deps "portfolio-docs-tooling @ git+https://github.com/redaxelnos/econ_dev.git@5ffd4ba7db71780454aa37b6edfe82a3ff31f03e#subdirectory=packages/portfolio-docs-tooling"
validate-readme-and-metadata
sync-github-metadata --dry-run
```

## Configuration & Optional Secrets

No API keys or secrets are strictly required to launch the application — all upstream endpoints are public federal, municipal, or OpenStreetMap services. You may optionally set environment variables or `.streamlit/secrets.toml` keys (never commit `.streamlit/secrets.toml` with real credentials) matching `build_data_config()` in `app.py`:

| Variable / Secret Key | Required | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `CENSUS_API_KEY` | Optional | `""` | Increases Census ACS 5-Year (`B25077_001E`) API rate limits. When unset or unreachable, `app.py` automatically falls back to labeled `Modeled Home Value Estimate` values. |
| `LODES_START_YEAR` / `LODES_END_YEAR` | Optional | `2018` / `2023` | Override default U.S. Census LODES8 job growth comparison years. |
| `TIGER_YEAR` | Optional | `2024` | Override default U.S. Census TIGER/Line Pennsylvania tract boundary vintage. |
| `ACS_YEAR` | Optional | `2023` | Override default U.S. Census ACS 5-Year median home value vintage. |
| `QCT_VINTAGE` | Optional | `2025` | Override default HUD Qualified Census Tracts vintage. |

## Data Sources & Freshness

All datasets are queried live at runtime and cached in memory via `@st.cache_data` (24-hour TTL):

| Dataset | Source | Default Vintage / Endpoint |
| :--- | :--- | :--- |
| Census LODES8 PA Workplace Area Characteristics (`C000`, `CE03`) & Crosswalk | U.S. Census Bureau LEHD (`lehd.ces.census.gov`) | `2018` & `2023` (`pa_wac_S000_JT00_2018.csv.gz`, `2023.csv.gz`, `pa_xwalk.csv.gz`) |
| PA Census Tract Geometries | U.S. Census TIGER/Line (`www2.census.gov`) | `2024` (`tl_2024_42_tract.zip`) |
| Median Home Values (`B25077_001E`) | U.S. Census ACS 5-Year API (`api.census.gov`) | `2023` (optional `CENSUS_API_KEY`; falls back to labeled modeled estimates) |
| HUD Qualified Census Tracts | HUD ArcGIS FeatureServer (`services6.arcgis.com`) | `2025` (`Qualified_Census_Tracts_2025`) |
| Federal Opportunity Zones | ArcGIS FeatureServer (`services.arcgis.com`) | Active federal designations (`Opportunity_Zones`) |
| Pittsburgh Commercial Building Permits | Western Pennsylvania Regional Data Center (WPRDC) CKAN API | Live API query (`data.wprdc.org/api/3/action/datastore_search`) |
| Regional & Tract Civic/Commercial Amenities | OpenStreetMap via `osmnx` | Live Overpass API query |

### Automated & Manual Refresh

- **Automated Snapshot Refresh:** Runs on a weekly schedule (and manually via `workflow_dispatch`) in [`.github/workflows/data-refresh.yml`](.github/workflows/data-refresh.yml), refreshing Parquet snapshots and recording provenance metadata in [`data/data_manifest.json`](data/data_manifest.json).
- **Clear Runtime Cache:** Restart the Streamlit server or press **C** in the running app to clear `@st.cache_data` and fetch fresh upstream responses.
- **Override Vintages:** Set `LODES_START_YEAR`, `LODES_END_YEAR`, `TIGER_YEAR`, `ACS_YEAR`, or `QCT_VINTAGE` in your environment or `.streamlit/secrets.toml` without modifying `app.py`.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
