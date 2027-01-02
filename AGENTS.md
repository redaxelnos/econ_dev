# AGENTS.md

## Local Verification Commands

Run these commands from the repository root before committing or opening a pull request. They match the checks executed by the `verify` and `verify-lockfile` jobs in `.github/workflows/ci.yml`.

### 1. Install System Geospatial Dependencies (Debian/Ubuntu)

```bash
sudo apt-get update
tr -d '\r' < packages.txt | grep -v '^\s*#' | grep -v '^\s*$' | xargs -r sudo apt-get install -y --no-install-recommends
```

### 2. Install Python Dependencies (Python 3.11)

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install ruff==0.17.6 pytest==9.2.0 pyyaml
```

### 3. Compile All Python Files

```bash
python -m compileall -q .
```

### 4. Validate TOML and GitHub Workflow YAML Files

Verify all `.toml` files and `.github/workflows/*.yml` files parse cleanly with no syntax errors or duplicate YAML keys:

```bash
python - <<'PY'
import pathlib
import tomllib
import yaml

for p in sorted(pathlib.Path(".").rglob("*.toml")):
    if ".git" in p.parts:
        continue
    tomllib.loads(p.read_text(encoding="utf-8"))
    print(f"Validated TOML: {p}")

class UniqueKeyLoader(yaml.SafeLoader):
    pass

def construct_mapping(loader, node, deep=False):
    mapping = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping

UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    construct_mapping,
)

workflow_files = sorted(pathlib.Path(".github/workflows").glob("*.y*ml"))
assert workflow_files, "No workflow files found"
for wf in workflow_files:
    data = yaml.load(wf.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    assert isinstance(data, dict) and "jobs" in data, f"Invalid workflow: {wf}"
    print(f"Validated workflow YAML: {wf}")
PY
```

### 5. Check AST Integrity Across All Tracked Python Files

Ensure all tracked `.py` files have no duplicate top-level function/class definitions and that `app.py` defines a single `main()`, a single `if __name__ == "__main__":` guard, and a single `st.set_page_config()` call inside `main()`:

```bash
python - <<'PY'
import ast
import pathlib
import subprocess

tracked_py = subprocess.check_output(["git", "ls-files", "*.py"], text=True).splitlines()
assert tracked_py, "No tracked Python files found"

errors = []
for rel in tracked_py:
    p = pathlib.Path(rel)
    if not p.exists():
        continue
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=rel)

    seen = set()
    duplicates = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name in seen:
                duplicates.append((node.name, node.lineno))
            seen.add(node.name)
    if duplicates:
        errors.append(f"Duplicate top-level definitions in {rel}: {duplicates}")

    if rel == "app.py":
        main_defs = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "main"
        ]
        if len(main_defs) != 1:
            errors.append(
                f"Expected exactly 1 top-level main() definition in app.py, found {len(main_defs)}"
            )

        main_guards = [
            node
            for node in tree.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.ops) == 1
            and isinstance(node.test.ops[0], ast.Eq)
            and len(node.test.comparators) == 1
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        ]
        if len(main_guards) != 1:
            errors.append(
                f"Expected exactly 1 if __name__ == '__main__' guard in app.py, found {len(main_guards)}"
            )

        set_page_config_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "set_page_config"
        ]
        if len(set_page_config_calls) != 1:
            errors.append(
                f"Expected exactly 1 st.set_page_config call in app.py, found {len(set_page_config_calls)} at lines {set_page_config_calls}"
            )
        elif len(main_defs) == 1:
            main_page_config_calls = [
                node
                for node in ast.walk(main_defs[0])
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "set_page_config"
            ]
            if len(main_page_config_calls) != 1:
                errors.append(
                    "st.set_page_config() must be called inside main(), not at module top level"
                )

if errors:
    raise SystemExit("\n".join(errors))
print(f"AST integrity check passed for all {len(tracked_py)} tracked Python files.")
PY
```

### 6. Lint and Format Check with Ruff

```bash
ruff check .
ruff format --check .
```

To automatically apply Ruff formatting fixes locally:

```bash
ruff format .
```

### 7. Dependency Import Smoke Check

Verify all declared direct runtime dependencies from `pyproject.toml`:

```bash
python -c "
import branca
import ev_grid_shared
import folium
import geopandas
import numpy
import openpyxl
import osmnx
import pandas
import requests
import shapely
import streamlit
import streamlit_folium
print('All econ_dev dependencies imported successfully')
"
```

### 8. Workflow Timeout & Unit Test Suite

```bash
python -m pytest -v tests/test_workflow_timeouts.py
python -m pytest -v
```

### 9. Lockfile Parity and Format Check

Matches the `verify-lockfile` job in `.github/workflows/ci.yml`:

```bash
uv pip compile pyproject.toml --python-version 3.11 --python-platform x86_64-unknown-linux-gnu -o requirements.txt && git diff --exit-code requirements.txt
```

## Local Pre-Commit Hooks

`.pre-commit-config.yaml` defines optional local Git hooks (`trailing-whitespace`, `end-of-file-fixer`, `check-yaml`, `check-merge-conflict`, `ruff`, and `ruff-format`). These are local developer hooks rather than a CI job:

```bash
pre-commit run --all-files
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.

## Pull Request & Branch Protection Policy

- Always submit changes to `main` via pull requests rather than direct pushes or GitHub web UI file uploads (`Add files via upload`). Direct uploads bypass local `.pre-commit-config.yaml` hooks and pull request CI checks.
- Repository administrators should enable GitHub branch protection rules on `main` requiring the `verify` and `verify-lockfile` status checks from `.github/workflows/ci.yml` to pass before merging.

## Dependency Management

- `pyproject.toml` is the source of truth for direct runtime dependencies (`requires-python = ">=3.11"`).
- `requirements.txt` is a lockfile compiled for Linux Python 3.11 (`x86_64-unknown-linux-gnu`) and must use LF line endings. Entries must be either exact-pinned (`==`) versions or 40-character commit-SHA-pinned Git URLs (e.g. `ev-grid-shared @ git+https://...@<40-hex-sha>#subdirectory=...`). Do not hand-edit `requirements.txt`.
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

## Automated Data-Refresh Pull Requests

- `.github/workflows/data-refresh.yml` opens or updates pull requests on branch `automated/data-refresh` for refreshed snapshots and `data/data_manifest.json`.
- **Permissions**: The workflow keeps `GITHUB_TOKEN` read-only (`permissions: contents: read`) and mints a short-lived GitHub App token via `actions/create-github-app-token` using `vars.DATA_REFRESH_APP_ID` and `secrets.DATA_REFRESH_APP_PRIVATE_KEY` (`contents: write`, `pull-requests: write`). If running on a fork or falling back to `GITHUB_TOKEN`, enable **Settings -> Actions -> General -> Workflow permissions -> Allow GitHub Actions to create and approve pull requests** in GitHub repository settings; otherwise PR creation fails with `GitHub Actions is not permitted to create or approve pull requests`.
- **Failure fallback**: If token generation or PR creation fails, the workflow emits an actionable `::error::` annotation and uploads `data/` as a 7-day fallback artifact (`econ-dev-data-refresh-fallback`) while still failing the run.
- **Manual `workflow_dispatch` verification**:

```bash
gh workflow run data-refresh.yml --ref main
```

- **CI trigger note**: Pull requests created with the default `GITHUB_TOKEN` do not automatically trigger `.github/workflows/ci.yml`. If a refresh PR is opened with `GITHUB_TOKEN`, close and reopen the PR or push a follow-up/empty commit to run `ci.yml` before merging (PRs opened with the configured GitHub App token trigger `ci.yml` automatically).

## Automated Repository Metadata Sync

- `.github/workflows/sync-metadata.yml` installs the commit-SHA-pinned `portfolio-docs-tooling` package (`packages/portfolio-docs-tooling`), validates `README.md` and `portfolio-metadata.json`, and syncs repository `description`, `homepage_url`, and `topics` to GitHub on pushes to `main` touching `portfolio-metadata.json` or `.github/workflows/sync-metadata.yml`, as well as on manual `workflow_dispatch`.
- **Permissions and credentials**: The workflow keeps `GITHUB_TOKEN` read-only (`permissions: contents: read` at both workflow and job levels) and mints a short-lived GitHub App token via `actions/create-github-app-token` requesting only `permission-administration: write`. Configure either dedicated App credentials (`vars.METADATA_SYNC_APP_ID` and `secrets.METADATA_SYNC_APP_PRIVATE_KEY`) or the shared portfolio App credentials (`vars.DATA_REFRESH_APP_ID` and `secrets.DATA_REFRESH_APP_PRIVATE_KEY`) with `Administration: write` enabled on the repository installation (optional fallback: `secrets.METADATA_SYNC_TOKEN`).
- **Dry-run fallback vs. manual runs**: On `push` to `main` when App credentials (and fallback secret) are not configured, the workflow skips token minting, emits a `::warning::` annotation, and runs `sync-github-metadata --dry-run --repo "${{ github.repository }}"` so validation passes without mutating GitHub. On `workflow_dispatch` without credentials, the workflow fails with exit code `1` and an actionable `::error::` annotation.
- **Local verification**:

```bash
pip install --no-deps "portfolio-docs-tooling @ git+https://github.com/redaxelnos/econ_dev.git@5ffd4ba7db71780454aa37b6edfe82a3ff31f03e#subdirectory=packages/portfolio-docs-tooling"
validate-readme-and-metadata
sync-github-metadata --dry-run
```
