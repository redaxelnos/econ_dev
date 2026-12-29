# AGENTS.md

## Local Code Quality Checks

Before committing or opening a pull request, run the exact lint, formatting, and pre-commit checks enforced by CI:

```bash
ruff check .
ruff format --check .
pre-commit run --all-files
```

To automatically apply Ruff formatting fixes locally:

```bash
ruff format .
```

To run the test suite (matching the `test` job in `.github/workflows/ci.yml`):

```bash
pip install pytest==9.2.0
pytest -v
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.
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
pip install ruff==0.17.6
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
import shapely
import streamlit_folium
print('All econ_dev dependencies imported successfully')
"
```

### 5. Unit Test Suite

Install the exact-pinned `pytest` version used in CI and run the full test suite:

```bash
pip install pytest==9.2.0
pytest -v
```

## Dependency Management

- `pyproject.toml` is the source of truth for direct runtime dependencies (`requires-python = ">=3.11"`).
- `requirements.txt` is an exact-pinned (`==`) lockfile compiled for Linux Python 3.11 (`x86_64-unknown-linux-gnu`) and must use LF line endings. Do not hand-edit `requirements.txt`.
- Keep system-level geospatial packages in `packages.txt` intact (`libspatialindex-dev`, `gdal-bin`, `libgdal-dev`).

### Regenerating `requirements.txt`

After adding, removing, or modifying a direct dependency in `pyproject.toml`, regenerate `requirements.txt` with:

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

To intentionally upgrade pinned package versions:

```bash
uv pip compile pyproject.toml --upgrade --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt
```

### Verifying the Lockfile Locally

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt && git diff --exit-code requirements.txt
```
