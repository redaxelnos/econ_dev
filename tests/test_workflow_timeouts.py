#!/usr/bin/env python3
"""Tests enforcing bounded job-level timeout-minutes in GitHub Actions workflows."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

MAX_WORKFLOW_TIMEOUT_MINUTES = 60

# Matches a YAML key whose value starts a block scalar (e.g., `run: |`, `body: >-`).
BLOCK_SCALAR_START_RE = re.compile(r"^(\s*)(?:-\s+)?[^#\s][^:]*:\s*[|>][0-9+-]*\s*(?:#.*)?$")
JOBS_SECTION_RE = re.compile(r"^jobs\s*:\s*(?:#.*)?$")
JOB_HEADER_RE = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(?:#.*)?$")
TIMEOUT_MINUTES_RE = re.compile(r"^timeout-minutes\s*:\s*(.*)$")
INTEGER_LITERAL_RE = re.compile(r"^[+-]?[0-9]+$")


def _strip_inline_comment(raw_value: str) -> str:
    """Strip an unquoted trailing YAML `# ...` comment while preserving quotes for type checks."""
    value = raw_value.strip()
    if not value or value.startswith("#"):
        return ""
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


def extract_job_timeouts(content: str) -> list[tuple[str, int, str | None]]:
    """Return `(job_name, line_number, raw_timeout)` for every job under top-level `jobs:`."""
    jobs: list[list[object]] = []
    in_jobs = False
    job_indent: int | None = None
    current_job_idx: int | None = None
    current_job_key_indent: int | None = None
    block_scalar_indent: int | None = None

    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        indent = len(line) - len(line.lstrip(" "))

        if block_scalar_indent is not None:
            if not stripped or indent > block_scalar_indent:
                continue
            block_scalar_indent = None

        if not stripped or stripped.startswith("#"):
            continue

        if not in_jobs:
            if indent == 0 and JOBS_SECTION_RE.match(stripped):
                in_jobs = True
                continue
            block_match = BLOCK_SCALAR_START_RE.match(line)
            if block_match:
                block_scalar_indent = len(block_match.group(1))
            continue

        if indent == 0:
            in_jobs = False
            current_job_idx = None
            block_match = BLOCK_SCALAR_START_RE.match(line)
            if block_match:
                block_scalar_indent = len(block_match.group(1))
            continue

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            job_match = JOB_HEADER_RE.match(stripped)
            if job_match:
                jobs.append([job_match.group(1), line_no, None])
                current_job_idx = len(jobs) - 1
                current_job_key_indent = None
            continue

        if current_job_idx is not None and indent > job_indent:
            if current_job_key_indent is None:
                current_job_key_indent = indent
            if indent == current_job_key_indent:
                timeout_match = TIMEOUT_MINUTES_RE.match(stripped)
                if timeout_match:
                    jobs[current_job_idx][2] = _strip_inline_comment(timeout_match.group(1))

        block_match = BLOCK_SCALAR_START_RE.match(line)
        if block_match:
            block_scalar_indent = len(block_match.group(1))

    return [(str(name), int(line_no), raw) for name, line_no, raw in jobs]


def find_timeout_violations(
    content: str,
    max_minutes: int = MAX_WORKFLOW_TIMEOUT_MINUTES,
) -> list[tuple[str, int, str]]:
    """Return `(job_name, line_number, reason)` for jobs missing a valid bounded `timeout-minutes`."""
    violations: list[tuple[str, int, str]] = []
    for job_name, line_no, raw_timeout in extract_job_timeouts(content):
        if raw_timeout is None or raw_timeout == "":
            violations.append((job_name, line_no, "missing job-level timeout-minutes"))
            continue
        if not INTEGER_LITERAL_RE.fullmatch(raw_timeout):
            violations.append(
                (job_name, line_no, f"invalid non-integer timeout-minutes: {raw_timeout!r}")
            )
            continue
        minutes = int(raw_timeout)
        if minutes <= 0:
            violations.append(
                (job_name, line_no, f"timeout-minutes must be positive (got {minutes})")
            )
        elif minutes > max_minutes:
            violations.append(
                (job_name, line_no, f"timeout-minutes exceeds {max_minutes} (got {minutes})")
            )
    return violations


class WorkflowTimeoutsTest(unittest.TestCase):
    def test_all_workflow_jobs_define_bounded_timeout_minutes(self) -> None:
        workflow_files = sorted(
            [*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")],
        )
        self.assertTrue(workflow_files, f"No workflow files found under {WORKFLOWS_DIR}")

        failures: list[str] = []
        total_jobs = 0

        for workflow_path in workflow_files:
            content = workflow_path.read_text(encoding="utf-8")
            rel_path = workflow_path.relative_to(ROOT)
            jobs = extract_job_timeouts(content)
            self.assertTrue(jobs, f"{rel_path} defines no jobs")
            total_jobs += len(jobs)
            for job_name, line_no, reason in find_timeout_violations(content):
                failures.append(f"{rel_path}:{line_no} (job '{job_name}'): {reason}")

        self.assertGreater(total_jobs, 0, "Expected at least one workflow job")
        self.assertEqual(
            failures,
            [],
            "Found GitHub Actions jobs with missing or invalid timeout-minutes:\n"
            + "\n".join(failures),
        )

    def test_timeout_validator_accepts_positive_bounded_integers(self) -> None:
        sample = """
jobs:
  fast-check:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - run: echo ok
  long-etl:
    runs-on: ubuntu-latest
    timeout-minutes: 60 # Tier 4 limit
    steps:
      - run: |
          echo "timeout-minutes: 999"
"""
        self.assertEqual(find_timeout_violations(sample), [])

    def test_timeout_validator_rejects_missing_non_positive_or_unbounded_values(self) -> None:
        sample = """
jobs:
  missing-timeout:
    runs-on: ubuntu-latest
    steps:
      - name: Step-only timeout should not satisfy job-level timeout
        timeout-minutes: 10
        run: echo ok
  zero-timeout:
    runs-on: ubuntu-latest
    timeout-minutes: 0
    steps:
      - run: echo ok
  negative-timeout:
    runs-on: ubuntu-latest
    timeout-minutes: -5
    steps:
      - run: echo ok
  excessive-timeout:
    runs-on: ubuntu-latest
    timeout-minutes: 61
    steps:
      - run: echo ok
  string-timeout:
    runs-on: ubuntu-latest
    timeout-minutes: "15"
    steps:
      - run: echo ok
"""
        violations = find_timeout_violations(sample)
        self.assertEqual(
            [job_name for job_name, _, _ in violations],
            [
                "missing-timeout",
                "zero-timeout",
                "negative-timeout",
                "excessive-timeout",
                "string-timeout",
            ],
        )


if __name__ == "__main__":
    unittest.main()
