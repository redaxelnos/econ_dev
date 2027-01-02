#!/usr/bin/env python3
"""Sync portfolio-metadata.json fields to GitHub repository settings via gh CLI or REST API."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

GITHUB_REMOTE_RE = re.compile(
    r"(?:github\.com[:/])(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+?)(?:\.git)?$"
)


def _load_validator_module() -> Any:
    validator_path = Path(__file__).resolve().parent / "validate_readme_and_metadata.py"
    spec = importlib.util.spec_from_file_location("validate_readme_and_metadata", validator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load validator module at {validator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def detect_github_repo(repo_root: Path) -> str:
    """Infer 'owner/repo' from the local git origin remote URL."""
    result = subprocess.run(
        ["git", "-C", str(repo_root), "remote", "get-url", "origin"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(
            "Unable to detect GitHub repository from git origin; pass --repo owner/repo."
        )
    remote_url = result.stdout.strip()
    match = GITHUB_REMOTE_RE.search(remote_url)
    if not match:
        raise RuntimeError(
            f"Origin remote '{remote_url}' is not a recognized GitHub URL; pass --repo owner/repo."
        )
    return f"{match.group('owner')}/{match.group('repo')}"


def load_validated_metadata(metadata_path: Path, repo_root: Path) -> dict[str, Any]:
    """Validate and return parsed portfolio-metadata.json data."""
    validator = _load_validator_module()
    errors = validator.validate_metadata(metadata_path, repo_root)
    if errors:
        joined = "\n  - ".join(errors)
        raise ValueError(f"Invalid metadata manifest:\n  - {joined}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def _sync_via_gh(repo: str, metadata: dict[str, Any]) -> None:
    edit_cmd = [
        "gh",
        "repo",
        "edit",
        repo,
        "--description",
        metadata["description"],
        "--homepage",
        metadata["homepage_url"],
    ]
    subprocess.run(edit_cmd, check=True)

    topics_payload = json.dumps({"names": metadata["topics"]})
    subprocess.run(
        [
            "gh",
            "api",
            "--method",
            "PUT",
            "-H",
            "Accept: application/vnd.github+json",
            f"repos/{repo}/topics",
            "--input",
            "-",
        ],
        input=topics_payload,
        text=True,
        check=True,
    )


def _github_api_request(method: str, url: str, token: str, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        if response.status >= 400:
            raise RuntimeError(f"GitHub API {method} {url} failed with status {response.status}")


def _sync_via_api(repo: str, metadata: dict[str, Any]) -> None:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token:
        raise RuntimeError(
            "GITHUB_TOKEN or GH_TOKEN environment variable is required for REST API sync."
        )

    _github_api_request(
        "PATCH",
        f"https://api.github.com/repos/{repo}",
        token,
        {
            "description": metadata["description"],
            "homepage": metadata["homepage_url"],
        },
    )
    _github_api_request(
        "PUT",
        f"https://api.github.com/repos/{repo}/topics",
        token,
        {"names": metadata["topics"]},
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevent automatic redirect following so 3xx responses can be inspected directly."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


def check_homepage_reachability(url: str, timeout: float = 15.0) -> int:
    """Verify that a live homepage_url responds with HTTP 2xx or 3xx."""
    opener = urllib.request.build_opener(_NoRedirectHandler())
    headers = {"User-Agent": "portfolio-metadata-sync/1.0"}

    for method in ("HEAD", "GET"):
        req = urllib.request.Request(url, method=method, headers=headers)
        try:
            with opener.open(req, timeout=timeout) as response:
                status = int(response.status)
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            exc.close()
            if method == "HEAD" and status in {405, 501}:
                continue
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(f"Homepage URL '{url}' is unreachable: {exc}") from exc

        if 200 <= status < 400:
            return status
        raise RuntimeError(
            f"Homepage URL '{url}' returned HTTP {status} (expected HTTP 2xx or 3xx)."
        )

    raise RuntimeError(f"Homepage URL '{url}' did not accept HEAD or GET requests.")


def resolve_sync_method(requested: str) -> str:
    """Resolve 'auto' sync method to 'gh' if installed, otherwise 'api'."""
    if requested != "auto":
        return requested
    return "gh" if shutil.which("gh") else "api"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sync description, topics, and homepage_url from portfolio-metadata.json."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the repository root directory.",
    )
    parser.add_argument(
        "--metadata",
        default="portfolio-metadata.json",
        help="Relative path to portfolio-metadata.json from repo root.",
    )
    parser.add_argument(
        "--repo",
        default=None,
        help="GitHub repository in 'owner/repo' format (inferred from git origin if omitted).",
    )
    parser.add_argument(
        "--method",
        choices=("auto", "gh", "api"),
        default="auto",
        help="Sync transport: 'gh' CLI, GitHub REST 'api', or 'auto' (default).",
    )
    parser.add_argument(
        "--check-homepage",
        action="store_true",
        help="Verify homepage_url returns HTTP 2xx or 3xx when live_demo_status is 'live'.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the metadata payload without modifying GitHub.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    metadata_path = repo_root / args.metadata

    try:
        metadata = load_validated_metadata(metadata_path, repo_root)
        if args.check_homepage and metadata.get("live_demo_status") == "live":
            check_homepage_reachability(metadata["homepage_url"])
        repo = args.repo or detect_github_repo(repo_root)
        method = resolve_sync_method(args.method)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    payload_summary = {
        "repo": repo,
        "method": method,
        "description": metadata["description"],
        "homepage": metadata["homepage_url"],
        "topics": metadata["topics"],
    }
    if args.dry_run:
        print(json.dumps(payload_summary, indent=2))
        return 0

    try:
        if method == "gh":
            _sync_via_gh(repo, metadata)
        else:
            _sync_via_api(repo, metadata)
    except (subprocess.CalledProcessError, urllib.error.URLError, RuntimeError) as exc:
        print(f"Error syncing metadata for {repo}: {exc}", file=sys.stderr)
        return 1

    print(f"Synced GitHub metadata for {repo} via {method}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
