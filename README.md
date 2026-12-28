# Pennsylvania Economic & Infrastructure Gap Analysis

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
