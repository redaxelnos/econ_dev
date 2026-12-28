# Pennsylvania Economic & Infrastructure Gap Analysis

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + Folium + GeoPandas** geospatial analytics platform evaluating economic momentum, high-wage job growth, federal distressed-area designations, capital investment velocity, and counterfactual anchor-investment spillovers across Pennsylvania census tracts.

### Key Capabilities
- **Regional & Statewide Scoping:** Instant navigation across Statewide PA, Pittsburgh, Philadelphia, Harrisburg, Allentown, Erie, Scranton, and Lancaster.
- **Job Growth & High-Wage Diagnostics:** Computes 2016–2021 tract-level total job growth (`C000`) and high-wage job growth (`CE03`, >$40k/yr) from U.S. Census LEHD LODES8 Workplace Area Characteristics (WAC) data, paired with ACS median home values.
- **Federal Designation Overlays:** Integrates HUD Qualified Census Tracts (QCT 2025) and Federal Opportunity Zones (OZ) to classify tracts into investment risk and opportunity tiers.
- **Capital Velocity & Local Infrastructure:** Overlays Pittsburgh commercial building permits (WPRDC) and OpenStreetMap civic/healthcare/commercial anchor amenities via `osmnx`.
- **Counterfactual Spatial Spillover Simulator:** Models dynamic urban/suburban/rural halo radii around user-selected anchor interventions to estimate neighboring tract spillover effects.

## Live Demo

Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `app.py` as the entrypoint (with `packages.txt` for system GIS libraries) or launch immediately in GitHub Codespaces using `.devcontainer/devcontainer.json`. Once a verified production deployment URL is available, link it here and set it as the repository's GitHub `homepageUrl`.

## Repository Contents

| Path | Description |
| --- | --- |
| `app.py` | Main Streamlit application, data loaders, spatial spillover engine, and Folium map interface. |
| `pyproject.toml` | Source of truth for direct Python 3.11+ runtime dependencies. |
| `requirements.txt` | Exact-pinned Python 3.11 lockfile compiled from `pyproject.toml` via `uv pip compile`. |
| `packages.txt` | System-level APT dependencies (`libspatialindex-dev`, `gdal-bin`, `libgdal-dev`) for Streamlit Community Cloud and Codespaces. |
| `.devcontainer/devcontainer.json` | GitHub Codespaces / VS Code Dev Container configuration (Python 3.11) opening `README.md` and `app.py`. |
| `scripts/refresh_data.py` | Data snapshot and endpoint refresh script supporting Parquet snapshots and manifest updates. |
| `data/` & `data_manifest.json` | Cached Parquet geospatial snapshots and feed freshness manifests. |
| `tests/` | Automated unit tests for data loaders, accessibility helpers, map controls, and simulation utilities. |
| `LICENSE` | MIT License. |

## Local Setup & Running

### Option 1: GitHub Codespaces / Dev Container
Open the repository in GitHub Codespaces. `.devcontainer/devcontainer.json` automatically installs `packages.txt`, runs `pip3 install --user -r requirements.txt`, opens `README.md` and `app.py`, and launches Streamlit on port `8501`.

### Option 2: Local Python 3.11 Environment
1. Install system geospatial libraries (Debian/Ubuntu):
   ```bash
   sudo apt-get update && sudo apt-get install -y libspatialindex-dev gdal-bin libgdal-dev
   ```
2. Create a virtual environment and install pinned dependencies:
   ```bash
   git clone https://github.com/redaxelnos/econ_dev.git
   cd econ_dev
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Configuration & Secrets

No API keys or `.streamlit/secrets.toml` entries are required to run `app.py`. All federal, municipal, and OpenStreetMap feeds are queried from public endpoints. Optional `CENSUS_API_KEY` may be configured as a GitHub Actions secret for scheduled Census ACS refresh runs.

## Data Sources, Freshness & Manual Refresh

| Dataset | Source / Upstream Endpoint | Notes / Vintage |
| --- | --- | --- |
| Census LODES8 PA Workplace Area Characteristics (`C000`, `CE03`) & Crosswalk | U.S. Census Bureau LEHD (`https://lehd.ces.census.gov/data/lodes/LODES8/pa/`) | 2016 & 2021 vintages |
| PA Census Tract Geometries (`tl_2021_42_tract.zip`) | U.S. Census TIGER/Line 2021 (`https://www2.census.gov/geo/tiger/TIGER2021/TRACT/`) | 2021 vintage |
| HUD Qualified Census Tracts (`Qualified_Census_Tracts_2025`) & Federal Opportunity Zones | HUD ArcGIS Feature Services (`services6.arcgis.com` / `services.arcgis.com`) | 2025 QCT / active OZ designations |
| Pittsburgh Commercial Building Permits | Western Pennsylvania Regional Data Center (WPRDC) CKAN API (`https://data.wprdc.org/api/3/action/datastore_search`) | Live API query (cached 24h) |
| Regional & Tract Civic/Commercial Amenities | OpenStreetMap via `osmnx` (Overpass API) | Live Overpass query (cached 24h) |

### Automated & Manual Refresh Steps
- **Automated Refresh:** Scheduled GitHub Actions workflows (`.github/workflows/data-refresh.yml` and `.github/workflows/refresh_data.yml`, also triggerable via `workflow_dispatch`) verify upstream feeds and refresh Parquet snapshots, recording status and timestamps in [`data_manifest.json`](data_manifest.json) and `data/data_manifest.json`.
- **Clear Runtime Cache:** Restart the Streamlit server or press **C** in the running app to clear `@st.cache_data` and pull fresh API responses.
- **Manual Snapshot Refresh:** Run `python scripts/refresh_data.py` locally to regenerate Parquet snapshots and update manifests.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
