# Pennsylvania Economic & Infrastructure Gap Analysis

**Author:** Alexander Morrison, MPP

## Overview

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

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
