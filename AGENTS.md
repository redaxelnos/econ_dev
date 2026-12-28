# AGENTS.md

## Local Verification Commands

Run these commands from the repository root before opening a pull request. They match the checks executed in `.github/workflows/ci.yml`.

### 1. Install System Geospatial Dependencies (Debian/Ubuntu)

```bash
sudo apt-get update
tr -d '\r' < packages.txt | grep -v '^\s*#' | grep -v '^\s*$' | xargs -r sudo apt-get install -y --no-install-recommends
```

### 2. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Syntax Compilation Check

```bash
python -m py_compile app.py
```

### 4. Dependency Import Smoke Check

Do not import `app.py` directly because it invokes top-level Streamlit UI and data-loading code at module load time. Verify all declared runtime dependencies instead:

```bash
python -c "
import streamlit
import pandas
import geopandas
import osmnx
import folium
import requests
import numpy
import branca
import sklearn
import streamlit_folium
print('All econ_dev dependencies imported successfully')
"
```
