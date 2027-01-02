"""Tests for scripts/validate_readme_and_metadata.py and scripts/sync_github_metadata.py."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import urllib.error
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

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


class _FakeResponse:
    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_check_homepage_reachability_accepts_2xx_and_3xx() -> None:
    fake_opener = mock.MagicMock()
    fake_opener.open.return_value = _FakeResponse(200)
    with mock.patch.object(
        sync_github_metadata.urllib.request, "build_opener", return_value=fake_opener
    ):
        assert sync_github_metadata.check_homepage_reachability("https://example.com") == 200

    redirect_err = urllib.error.HTTPError("https://example.com", 302, "Found", {}, io.BytesIO(b""))
    fake_opener.open.side_effect = redirect_err
    with mock.patch.object(
        sync_github_metadata.urllib.request, "build_opener", return_value=fake_opener
    ):
        assert sync_github_metadata.check_homepage_reachability("https://example.com") == 302


def test_check_homepage_reachability_falls_back_to_get_on_405() -> None:
    methods_seen: list[str] = []

    def fake_open(req: Any, timeout: float = 15.0) -> _FakeResponse:
        methods_seen.append(req.get_method())
        if req.get_method() == "HEAD":
            raise urllib.error.HTTPError(
                req.full_url, 405, "Method Not Allowed", {}, io.BytesIO(b"")
            )
        return _FakeResponse(200)

    fake_opener = mock.MagicMock()
    fake_opener.open.side_effect = fake_open
    with mock.patch.object(
        sync_github_metadata.urllib.request, "build_opener", return_value=fake_opener
    ):
        assert sync_github_metadata.check_homepage_reachability("https://example.com") == 200
    assert methods_seen == ["HEAD", "GET"]


def test_check_homepage_reachability_rejects_4xx_and_network_errors() -> None:
    fake_opener = mock.MagicMock()
    fake_opener.open.side_effect = urllib.error.HTTPError(
        "https://example.com", 404, "Not Found", {}, io.BytesIO(b"")
    )
    with mock.patch.object(
        sync_github_metadata.urllib.request, "build_opener", return_value=fake_opener
    ):
        with pytest.raises(RuntimeError, match="HTTP 404"):
            sync_github_metadata.check_homepage_reachability("https://example.com")

    fake_opener.open.side_effect = urllib.error.URLError("DNS lookup failed")
    with mock.patch.object(
        sync_github_metadata.urllib.request, "build_opener", return_value=fake_opener
    ):
        with pytest.raises(RuntimeError, match="unreachable"):
            sync_github_metadata.check_homepage_reachability("https://example.com")


def test_sync_script_check_homepage_skips_non_live_status(tmp_path: Path, capsys) -> None:
    _write_valid_fixture(tmp_path)
    with mock.patch.object(sync_github_metadata, "check_homepage_reachability") as mock_check:
        exit_code = sync_github_metadata.main(
            [
                "--repo-root",
                str(tmp_path),
                "--repo",
                "redaxelnos/test-repo",
                "--check-homepage",
                "--dry-run",
            ]
        )
    assert exit_code == 0
    mock_check.assert_not_called()
    assert json.loads(capsys.readouterr().out)["repo"] == "redaxelnos/test-repo"


def test_sync_script_check_homepage_runs_for_live_status(tmp_path: Path, capsys) -> None:
    _write_valid_fixture(tmp_path)
    (tmp_path / "portfolio-metadata.json").write_text(
        json.dumps(
            {
                "description": "Sample portfolio repository.",
                "topics": ["python", "streamlit", "analytics"],
                "homepage_url": "https://example.com/demo",
                "entrypoint": "app.py",
                "live_demo_status": "live",
            }
        ),
        encoding="utf-8",
    )
    with mock.patch.object(
        sync_github_metadata, "check_homepage_reachability", return_value=200
    ) as mock_check:
        exit_code = sync_github_metadata.main(
            [
                "--repo-root",
                str(tmp_path),
                "--repo",
                "redaxelnos/test-repo",
                "--check-homepage",
                "--dry-run",
            ]
        )
    assert exit_code == 0
    mock_check.assert_called_once_with("https://example.com/demo")
    assert json.loads(capsys.readouterr().out)["homepage"] == "https://example.com/demo"

    with mock.patch.object(
        sync_github_metadata,
        "check_homepage_reachability",
        side_effect=RuntimeError("Homepage URL returned HTTP 503"),
    ):
        failed_code = sync_github_metadata.main(
            [
                "--repo-root",
                str(tmp_path),
                "--repo",
                "redaxelnos/test-repo",
                "--check-homepage",
                "--dry-run",
            ]
        )
    assert failed_code == 1
    assert "HTTP 503" in capsys.readouterr().err


def test_sync_metadata_workflow_uses_github_app_token_and_broadened_paths() -> None:
    wf_text = (REPO_ROOT / ".github" / "workflows" / "sync-metadata.yml").read_text(
        encoding="utf-8"
    )
    assert not re.search(r"^\s*contents:\s*write\b", wf_text, re.MULTILINE)
    assert "actions/create-github-app-token@acaece7d8da19e4b5d04e168913c70a76932682e" in wf_text
    assert "vars.DATA_REFRESH_APP_ID" in wf_text
    assert "secrets.DATA_REFRESH_APP_PRIVATE_KEY" in wf_text
    assert "permission-administration: write" in wf_text
    assert "secrets.METADATA_SYNC_TOKEN" in wf_text
    assert '"portfolio-metadata.json"' in wf_text
    assert '".github/workflows/sync-metadata.yml"' in wf_text
    assert '"scripts/sync_github_metadata.py"' in wf_text
    assert "workflow_dispatch:" in wf_text


def test_sync_metadata_workflow_supports_dedicated_app_and_push_dry_run_fallback() -> None:
    wf_text = (REPO_ROOT / ".github" / "workflows" / "sync-metadata.yml").read_text(
        encoding="utf-8"
    )
    assert "vars.METADATA_SYNC_APP_ID" in wf_text
    assert "secrets.METADATA_SYNC_APP_PRIVATE_KEY" in wf_text
    assert 'if [ "${CREDENTIAL_SOURCE}" = "dry_run" ]' in wf_text
    assert "::warning title=Metadata sync running in dry-run mode::" in wf_text
    assert 'python scripts/sync_github_metadata.py --dry-run --repo "${TARGET_REPO}"' in wf_text
    assert "::error title=Metadata sync credentials missing::" in wf_text

    agents_text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for doc_text in (agents_text, readme_text):
        assert "sync-metadata.yml" in doc_text
        assert "python scripts/sync_github_metadata.py --dry-run" in doc_text
        assert "Administration: write" in doc_text
