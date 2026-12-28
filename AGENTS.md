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

To run the test suite:

```bash
pytest
```

## Standards

- Ruff configuration is defined in `pyproject.toml` (pinned to `ruff==0.17.6` in CI and `.pre-commit-config.yaml`).
- Do not disable lint rules, add `# noqa` suppressions for fixable issues, or mask failures with `--exit-zero`.
