# portfolio-docs-tooling

Zero-dependency, Python standard-library-only CLI package for validating repository `README.md` structure and `portfolio-metadata.json` manifests and syncing repository metadata (`description`, `topics`, `homepage_url`) to GitHub.

## Installation

Install directly from a 40-character commit-SHA-pinned Git URL:

```bash
pip install --no-deps "portfolio-docs-tooling @ git+https://github.com/redaxelnos/econ_dev.git@<40-hex-commit-sha>#subdirectory=packages/portfolio-docs-tooling"
```

## CLI Entry Points

Run from the root of any consumer repository (or pass `--repo-root <path>`):

```bash
validate-readme-and-metadata
sync-github-metadata --dry-run
sync-github-metadata --dry-run --check-homepage
```
