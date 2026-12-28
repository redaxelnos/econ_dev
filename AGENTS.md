# AGENTS.md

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
