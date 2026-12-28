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
