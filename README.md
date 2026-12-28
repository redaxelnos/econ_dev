# Pennsylvania Economic & Infrastructure Gap Analysis

![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

**Author:** Alexander Morrison, MPP

## Overview

An interactive **Streamlit + Folium + GeoPandas + OSMnx** spatial analytics and counterfactual Input-Output (I-O) simulation dashboard evaluating Pennsylvania census-tract job growth (Census LEHD LODES8), median home values (Census ACS 5-Year `B25077_001E`), federal distressed designations (HUD Qualified Census Tracts and Opportunity Zones), Pittsburgh commercial permit velocity (WPRDC), and OpenStreetMap commercial infrastructure gaps.

### Key Capabilities
- **Multi-Region Spatial Explorer:** Switch across Statewide PA, Pittsburgh, Philadelphia, Harrisburg, Allentown, Erie, Scranton, and Lancaster with keyboard-accessible map navigation and tract selection.
- **Investment Risk & Equity Overlays:** Combines Census LODES8 total and high-wage job growth with HUD QCT and Federal Opportunity Zone overlays.
- **Counterfactual Anchor I-O Simulator:** Deploy 29 illustrative commercial, institutional, and transit anchor profiles to estimate local host jobs, regional halo spillover, municipal tax lift, and phased development timelines.
- **Live Provenance & Methodology Disclosures:** Documents active dataset vintages, 24-hour cache TTLs, and explicit labeling whenever live Census ACS home values fall back to modeled estimates.
An interactive **Streamlit + Folium + GeoPandas** geospatial analytics platform evaluating economic momentum, high-wage job growth, federal distressed-area designations, capital investment velocity, and counterfactual anchor-investment spillovers across Pennsylvania census tracts.

### Key Capabilities
- **Regional & Statewide Scoping:** Instant navigation across Statewide PA, Pittsburgh, Philadelphia, Harrisburg, Allentown, Erie, Scranton, and Lancaster.
- **Job Growth & High-Wage Diagnostics:** Computes 2016–2021 tract-level total job growth (`C000`) and high-wage job growth (`CE03`, >$40k/yr) from U.S. Census LODES8 data.
- **Federal Designation Overlays:** Integrates HUD Qualified Census Tracts (QCT 2025) and Federal Opportunity Zones (OZ) to classify tracts into investment risk and opportunity tiers.
- **Capital Velocity & Local Infrastructure:** Overlays Pittsburgh commercial building permits (WPRDC) and OpenStreetMap civic/healthcare/commercial anchor amenities via `osmnx`.
- **Counterfactual Spatial Spillover Simulator:** Models dynamic urban/suburban/rural halo radii around user-selected anchor interventions to estimate neighboring tract spillover effects.

## Live Demo

> A verified public deployment URL has not yet been linked. Once deployed (e.g., on Streamlit Community Cloud), add the active URL to both this section and the GitHub repository's `Website` (`homepageUrl`) field.

## Repository Contents

| Path | Description |
| --- | --- |
| `app.py` | Main Streamlit application, live Census/HUD/WPRDC/OSM loaders, Folium map, and counterfactual I-O impact dashboard. |
| `a11y_controls.py` | Keyboard-accessible map navigation controls and synchronized tract selector helpers. |
| `a11y_helpers.py` | Accessible summary cards, companion HTML tables, and WCAG-aligned helper styles. |
| `requirements.txt` | Pinned Python package dependencies. |
| `packages.txt` | Native Linux GIS system libraries required by GeoPandas / spatial indexing (`libspatialindex-dev`, `gdal-bin`, `libgdal-dev`). |
| `.streamlit/config.toml` | Shared light theme tokens aligned with the portfolio's Bootstrap Flatly palette. |
| `.devcontainer/devcontainer.json` | GitHub Codespaces / Dev Container configuration (opens `README.md` and `app.py`, installs `packages.txt` and `requirements.txt`, and launches Streamlit). |
| `tests/` | Automated unit and accessibility tests (`pytest`). |

## Local Setup & Running

### System Prerequisites
- Python 3.11+
- Native GIS libraries listed in `packages.txt` (required for `geopandas`, `pyogrio`/`fiona`, and `rtree` spatial indexing on Debian/Ubuntu):
  - `libspatialindex-dev`
  - `gdal-bin`
  - `libgdal-dev`

On Debian/Ubuntu (matching `.devcontainer/devcontainer.json`):
```bash
sudo apt-get update && sudo apt-get install -y libspatialindex-dev gdal-bin libgdal-dev
```

On macOS (via Homebrew):
```bash
brew install gdal spatialindex
```

### Installation
```bash
git clone https://github.com/redaxelnos/econ_dev.git
cd econ_dev
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configuration & Optional Secrets
No secrets are strictly required to launch the application. However, you may optionally configure a Census API key or override dataset vintages via environment variables or `.streamlit/secrets.toml` (never commit `.streamlit/secrets.toml` with real keys):

| Variable / Secret Key | Required | Purpose |
| --- | --- | --- |
| `CENSUS_API_KEY` | Optional | Increases Census ACS 5-Year (`B25077_001E`) API rate limits. If unavailable, the app automatically falls back to labeled `Modeled Home Value Estimate` values. |
| `LODES_START_YEAR` / `LODES_END_YEAR` | Optional | Override default LODES8 job growth comparison years (`2018`–`2023`). |
| `TIGER_YEAR` / `ACS_YEAR` / `QCT_VINTAGE` | Optional | Override default Census TIGER (`2024`), ACS (`2023`), or HUD QCT (`2025`) vintages. |

### Run the Application
```bash
streamlit run app.py
```

### Run Automated Tests
```bash
pytest
```

## GitHub Codespaces / Dev Container
This repository includes `.devcontainer/devcontainer.json`, which automatically installs the system packages in `packages.txt`, installs `requirements.txt`, opens `README.md` and `app.py`, and launches `streamlit run app.py` on port `8501`.
| `app.py` | Main Streamlit application, live federal/regional data loaders, spatial spillover engine, and Folium map interface. |
| `requirements.txt` | Pinned Python 3.11 dependencies. |
| `packages.txt` | System-level APT dependencies (`libspatialindex-dev`, `gdal-bin`, `libgdal-dev`) for Streamlit Community Cloud and Codespaces. |
| `.devcontainer/devcontainer.json` | GitHub Codespaces / VS Code Dev Container configuration (Python 3.11) opening `README.md` and `app.py`. |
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
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Configuration & Secrets

No API keys or `.streamlit/secrets.toml` entries are required. All external endpoints queried by `app.py` are public federal, municipal, or OpenStreetMap services.

## Data Sources & Manual Refresh

All datasets are fetched live at runtime and cached in-memory via `@st.cache_data`:

| Dataset | Source | Vintage / Last-Known Refresh |
| --- | --- | --- |
| Census LODES8 PA Workplace Area Characteristics (`pa_wac_S000_JT00_2016.csv.gz`, `2021.csv.gz`) & Crosswalk (`pa_xwalk.csv.gz`) | U.S. Census Bureau LEHD (`lehd.ces.census.gov`) | 2016 & 2021 vintages (queried live; app last updated **2026-09-03**) |
| PA Census Tract Geometries (`tl_2021_42_tract.zip`) | U.S. Census TIGER/Line 2021 (`www2.census.gov`) | 2021 vintage (queried live) |
| HUD Qualified Census Tracts (`Qualified_Census_Tracts_2025`) | ArcGIS FeatureServer | 2025 vintage (queried live) |
| Federal Opportunity Zones (`Opportunity_Zones`) | ArcGIS FeatureServer | Active federal designations (queried live) |
| Pittsburgh Commercial Building Permits | Western Pennsylvania Regional Data Center (WPRDC) CKAN API | Live API query (`limit=1000`) |
| Regional & Tract Civic/Commercial Amenities | OpenStreetMap via `osmnx` | Live Overpass query |

### Manual Refresh Steps
- **Clear Runtime Cache:** Restart the Streamlit server or press **C** in the running app to clear `@st.cache_data` and pull fresh API responses.
- **Advance Census / HUD Vintages:** Update the year strings in `load_census_data()` (`2021`, `TIGER2021`) and `load_federal_boundaries()` (`Qualified_Census_Tracts_2025`) inside `app.py` when newer annual releases publish.
- **Automated Refresh:** Scheduled GitHub Actions data-refresh workflows and snapshot manifests are deferred to a separate follow-up task.
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)

## Overview

An interactive geospatial Streamlit application for evaluating economic growth, high-wage job trajectories, infrastructure density, and federal investment designations across Pennsylvania census tracts.

Key capabilities include:
- **Job Growth & High-Wage Analytics:** Compares 2016 vs. 2021 U.S. Census LEHD LODES8 Workplace Area Characteristics (WAC) at the census tract level.
- **Federal Designation Overlays:** Integrates HUD Qualified Census Tracts (QCT) and Federal Opportunity Zones (OZ) to classify tracts by investment risk and opportunity.
- **Capital Velocity & Local Infrastructure:** Overlays Western Pennsylvania Regional Data Center (WPRDC) commercial building permits for Pittsburgh and OpenStreetMap (OSM) community amenities.
- **Counterfactual Spillover Simulation:** Models dynamic spatial spillover halos when simulating new anchor investments in a selected tract.

## Live Demo

Deploy directly via [Streamlit Community Cloud](https://streamlit.io/cloud) using `app.py` as the entrypoint (with `packages.txt` for system GIS libraries) or launch immediately in GitHub Codespaces using `.devcontainer/devcontainer.json`. Once a production deployment URL is verified, set it as the repository's GitHub `homepageUrl`.

## Local Setup

```bash
git clone https://github.com/redaxelnos/econ_dev.git
cd econ_dev
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

### GitHub Codespaces

This repository includes `.devcontainer/devcontainer.json`, which installs system GIS libraries from `packages.txt` and Python dependencies from `requirements.txt`, opens `README.md` and `app.py`, and launches the Streamlit server on port `8501`.

## Environment Variables & Secrets

No API keys or Streamlit secrets are required. All federal, municipal, and OpenStreetMap feeds are queried from public endpoints.

## Data Sources & Freshness

| Source | Description | Upstream Endpoint |
| --- | --- | --- |
| U.S. Census LEHD LODES8 (PA) | 2016 & 2021 Workplace Area Characteristics (`C000`, `CE03`) and block-to-tract crosswalk | `https://lehd.ces.census.gov/data/lodes/LODES8/pa/` |
| U.S. Census TIGER/Line 2021 | Pennsylvania Census Tract boundaries (`tl_2021_42_tract.zip`) | `https://www2.census.gov/geo/tiger/TIGER2021/TRACT/` |
| WPRDC Commercial Permits | Pittsburgh commercial building permit activity | `https://data.wprdc.org/api/3/action/datastore_search` |
| HUD ArcGIS Feature Services | Qualified Census Tracts (2025) & Federal Opportunity Zones | `services6.arcgis.com` / `services.arcgis.com` |
| OpenStreetMap (via OSMnx) | Regional and tract-level community infrastructure polygons | Overpass API |

Automated endpoint verification runs on a weekly schedule (and manually via `workflow_dispatch`) in `.github/workflows/data-refresh.yml`, recording feed status, timestamps, and verified counts in [`data_manifest.json`](data_manifest.json).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
