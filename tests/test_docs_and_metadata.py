"""Tests for scripts/validate_readme_and_metadata.py and scripts/sync_github_metadata.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_script(name: str) -> Any:
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


validate_readme_and_metadata = _load_script("validate_readme_and_metadata")
sync_github_metadata = _load_script("sync_github_metadata")


def _write_valid_fixture(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("print('ok')\n", encoding="utf-8")
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "# Sample Project\n\n"
        "## Overview\n\n"
        "See [LICENSE](LICENSE).\n\n"
        "```bash\n"
        "python app.py\n"
        "```\n",
        encoding="utf-8",
    )
    (tmp_path / "portfolio-metadata.json").write_text(
        json.dumps(
            {
                "description": "Sample portfolio repository.",
                "topics": ["python", "streamlit", "analytics"],
                "homepage_url": "",
                "entrypoint": "app.py",
                "live_demo_status": "pending_deployment",
            }
        ),
        encoding="utf-8",
    )


def test_repository_readme_and_metadata_pass() -> None:
    errors = validate_readme_and_metadata.validate_repository(REPO_ROOT)
    assert errors == []


def test_duplicate_h2_heading_fails(tmp_path: Path) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "README.md").write_text(
        "# Sample\n\n## Overview\n\nText.\n\n## Overview\n\nDuplicate.\n",
        encoding="utf-8",
    )
    errors = validate_readme_and_metadata.validate_repository(tmp_path)
    assert any("Duplicate H2 heading" in err for err in errors)


def test_multiple_h1_headings_fail(tmp_path: Path) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "README.md").write_text(
        "# First Title\n\n# Second Title\n\n## Overview\n",
        encoding="utf-8",
    )
    errors = validate_readme_and_metadata.validate_repository(tmp_path)
    assert any("Expected exactly 1 H1 heading" in err for err in errors)


def test_unbalanced_code_fence_fails(tmp_path: Path) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "README.md").write_text(
        "# Sample\n\n## Overview\n\n```bash\necho hello\n",
        encoding="utf-8",
    )
    errors = validate_readme_and_metadata.validate_repository(tmp_path)
    assert any("Unbalanced triple-backtick code fence" in err for err in errors)


def test_broken_relative_link_fails(tmp_path: Path) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "README.md").write_text(
        "# Sample\n\n## Overview\n\nSee [Missing](does_not_exist.py).\n",
        encoding="utf-8",
    )
    errors = validate_readme_and_metadata.validate_repository(tmp_path)
    assert any("Broken relative link target" in err for err in errors)


def test_placeholder_marker_fails(tmp_path: Path) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "README.md").write_text(
        "# Sample\n\n## Overview\n\n*(Placeholder)* coming soon.\n",
        encoding="utf-8",
    )
    errors = validate_readme_and_metadata.validate_repository(tmp_path)
    assert any("placeholder marker" in err for err in errors)


def test_invalid_metadata_fails(tmp_path: Path) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "portfolio-metadata.json").write_text(
        json.dumps(
            {
                "description": "",
                "topics": ["OnlyOne"],
                "homepage_url": "https://example.com",
                "entrypoint": "missing.py",
                "live_demo_status": "pending_deployment",
            }
        ),
        encoding="utf-8",
    )
    errors = validate_readme_and_metadata.validate_repository(tmp_path)
    assert any("description" in err for err in errors)
    assert any("topics" in err for err in errors)
    assert any("homepage_url" in err for err in errors)
    assert any("entrypoint" in err for err in errors)


def test_sync_script_dry_run_succeeds(capsys) -> None:
    exit_code = sync_github_metadata.main(
        ["--repo-root", str(REPO_ROOT), "--repo", "redaxelnos/test-repo", "--dry-run"]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["repo"] == "redaxelnos/test-repo"
    assert isinstance(payload["description"], str) and payload["description"]
    assert len(payload["topics"]) >= 3
