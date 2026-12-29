#!/usr/bin/env python3
"""Validate README.md structure and portfolio-metadata.json schema using stdlib only."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

REQUIRED_METADATA_KEYS = (
    "description",
    "topics",
    "homepage_url",
    "entrypoint",
    "live_demo_status",
)
VALID_LIVE_DEMO_STATUSES = frozenset({"pending_deployment", "live", "local_only"})
TOPIC_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]{0,49}$")
MAX_DESCRIPTION_LENGTH = 350
MIN_TOPICS = 3
MAX_TOPICS = 20

INLINE_CODE_RE = re.compile(r"`[^`]*`")
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
PLACEHOLDER_RE = re.compile(r"\*\(\s*placeholder\s*\)\*", re.IGNORECASE)
EXTERNAL_PREFIXES = ("http://", "https://", "mailto:", "tel:")


def _normalize_heading(text: str) -> str:
    return " ".join(text.strip().lower().split())


def _is_fence_line(stripped: str) -> bool:
    return stripped.startswith("```")


def _extract_link_target(raw_target: str) -> str:
    target = raw_target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    else:
        target = target.split(maxsplit=1)[0]
    target = target.split("#", 1)[0].split("?", 1)[0]
    return unquote(target).strip()


def _check_relative_links(line: str, line_no: int, repo_root: Path, readme_dir: Path) -> list[str]:
    errors: list[str] = []
    scrubbed = INLINE_CODE_RE.sub("", line)
    for match in MARKDOWN_LINK_RE.finditer(scrubbed):
        raw_target = match.group(1).strip()
        if not raw_target or raw_target.startswith("#") or raw_target.startswith(EXTERNAL_PREFIXES):
            continue
        target = _extract_link_target(raw_target)
        if not target:
            continue
        candidate = (
            (repo_root / target.lstrip("/")) if target.startswith("/") else (readme_dir / target)
        )
        if not candidate.exists():
            errors.append(f"README.md:{line_no}: Broken relative link target '{raw_target}'")
    return errors


def _validate_readme_headings(
    h1_lines: list[tuple[int, str]], h2_lines: list[tuple[int, str]]
) -> list[str]:
    errors: list[str] = []
    if len(h1_lines) != 1:
        found = ", ".join(f"L{ln} ({title})" for ln, title in h1_lines) or "none"
        errors.append(f"README.md: Expected exactly 1 H1 heading, found {len(h1_lines)} ({found})")

    seen_h2: dict[str, int] = {}
    for line_no, title in h2_lines:
        normalized = _normalize_heading(title)
        if normalized in seen_h2:
            errors.append(
                f"README.md:{line_no}: Duplicate H2 heading '{title}' "
                f"(first seen at line {seen_h2[normalized]})"
            )
        else:
            seen_h2[normalized] = line_no
    return errors


def validate_readme(readme_path: Path, repo_root: Path) -> list[str]:
    """Validate README.md headings, code fences, relative links, and placeholder markers."""
    if not readme_path.is_file():
        return [f"Missing README file: {readme_path}"]

    lines = readme_path.read_text(encoding="utf-8").splitlines()
    errors: list[str] = []
    h1_lines: list[tuple[int, str]] = []
    h2_lines: list[tuple[int, str]] = []
    in_fence = False
    fence_start_line = 0

    for line_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if PLACEHOLDER_RE.search(line):
            errors.append(f"README.md:{line_no}: Contains forbidden placeholder marker")

        if _is_fence_line(stripped):
            in_fence = not in_fence
            fence_start_line = line_no if in_fence else 0
            continue

        if in_fence:
            continue

        if stripped.startswith("# ") and not stripped.startswith("## "):
            h1_lines.append((line_no, stripped[2:].strip()))
        elif stripped.startswith("## ") and not stripped.startswith("### "):
            h2_lines.append((line_no, stripped[3:].strip()))

        errors.extend(_check_relative_links(line, line_no, repo_root, readme_path.parent))

    if in_fence:
        errors.append(
            f"README.md:{fence_start_line}: Unbalanced triple-backtick code fence (never closed)"
        )

    errors.extend(_validate_readme_headings(h1_lines, h2_lines))
    return errors


def _validate_description(data: dict[str, Any]) -> list[str]:
    desc = data.get("description")
    if not isinstance(desc, str) or not desc.strip():
        return ["portfolio-metadata.json: 'description' must be a non-empty string"]
    if len(desc.strip()) > MAX_DESCRIPTION_LENGTH:
        return [
            f"portfolio-metadata.json: 'description' exceeds {MAX_DESCRIPTION_LENGTH} characters"
        ]
    return []


def _validate_topics(data: dict[str, Any]) -> list[str]:
    topics = data.get("topics")
    if not isinstance(topics, list):
        return ["portfolio-metadata.json: 'topics' must be a list of strings"]

    errors: list[str] = []
    if len(topics) < MIN_TOPICS or len(topics) > MAX_TOPICS:
        errors.append(
            f"portfolio-metadata.json: 'topics' must contain between {MIN_TOPICS} and "
            f"{MAX_TOPICS} items (found {len(topics)})"
        )

    seen: set[str] = set()
    for topic in topics:
        if not isinstance(topic, str) or not TOPIC_PATTERN.match(topic):
            errors.append(
                f"portfolio-metadata.json: Invalid GitHub topic '{topic}' "
                "(must be lowercase alphanumeric/hyphens)"
            )
            continue
        if topic in seen:
            errors.append(f"portfolio-metadata.json: Duplicate topic '{topic}'")
        seen.add(topic)
    return errors


def _validate_homepage_and_status(data: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    homepage = data.get("homepage_url")
    status = data.get("live_demo_status")

    if not isinstance(homepage, str):
        errors.append("portfolio-metadata.json: 'homepage_url' must be a string")
        homepage = ""

    if homepage:
        parsed = urlparse(homepage)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            errors.append(
                f"portfolio-metadata.json: 'homepage_url' must be a valid http(s) URL: '{homepage}'"
            )

    if not isinstance(status, str) or status not in VALID_LIVE_DEMO_STATUSES:
        valid = ", ".join(sorted(VALID_LIVE_DEMO_STATUSES))
        errors.append(f"portfolio-metadata.json: 'live_demo_status' must be one of: {valid}")
        return errors

    if status == "live" and not homepage:
        errors.append(
            "portfolio-metadata.json: 'homepage_url' must be non-empty when "
            "'live_demo_status' is 'live'"
        )
    elif status != "live" and homepage:
        errors.append(
            "portfolio-metadata.json: 'homepage_url' must be empty unless "
            "'live_demo_status' is 'live'"
        )
    return errors


def _validate_entrypoint(data: dict[str, Any], repo_root: Path) -> list[str]:
    entrypoint = data.get("entrypoint")
    if not isinstance(entrypoint, str) or not entrypoint.strip():
        return ["portfolio-metadata.json: 'entrypoint' must be a non-empty string"]
    if not (repo_root / entrypoint).is_file():
        return [f"portfolio-metadata.json: 'entrypoint' file does not exist: '{entrypoint}'"]
    return []


def validate_metadata(metadata_path: Path, repo_root: Path) -> list[str]:
    """Validate portfolio-metadata.json schema and field constraints."""
    if not metadata_path.is_file():
        return [f"Missing metadata manifest: {metadata_path}"]

    try:
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"portfolio-metadata.json: Invalid JSON ({exc})"]

    if not isinstance(data, dict):
        return ["portfolio-metadata.json: Root JSON value must be an object"]

    missing = [key for key in REQUIRED_METADATA_KEYS if key not in data]
    if missing:
        return [f"portfolio-metadata.json: Missing required key(s): {', '.join(missing)}"]

    errors: list[str] = []
    errors.extend(_validate_description(data))
    errors.extend(_validate_topics(data))
    errors.extend(_validate_homepage_and_status(data))
    errors.extend(_validate_entrypoint(data, repo_root))
    return errors


def validate_repository(
    repo_root: Path,
    readme_rel: str = "README.md",
    metadata_rel: str = "portfolio-metadata.json",
) -> list[str]:
    """Run all README and portfolio metadata validations for a repository root."""
    errors: list[str] = []
    errors.extend(validate_readme(repo_root / readme_rel, repo_root))
    errors.extend(validate_metadata(repo_root / metadata_rel, repo_root))
    return errors


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate README.md structure and portfolio-metadata.json schema."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to the repository root directory.",
    )
    parser.add_argument(
        "--readme",
        default="README.md",
        help="Relative path to README.md from repo root.",
    )
    parser.add_argument(
        "--metadata",
        default="portfolio-metadata.json",
        help="Relative path to portfolio-metadata.json from repo root.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    errors = validate_repository(repo_root, readme_rel=args.readme, metadata_rel=args.metadata)
    if errors:
        print("Documentation & metadata validation FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(
        f"Documentation & metadata validation PASSED for {repo_root.name} "
        f"({args.readme}, {args.metadata})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
