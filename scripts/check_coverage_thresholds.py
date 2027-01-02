"""Fail closed when measured v2 coverage misses the production quality floors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

# Security, authorization, and state-integrity boundaries receive individual
# per-file (line, branch) coverage floors aligned to the v2 6-layer layout.
CRITICAL_COVERAGE_FLOORS: dict[str, tuple[float, float]] = {
    "src/agentic/domain/config.py": (88.0, 74.0),
    "src/agentic/domain/models.py": (90.0, 78.0),
    "src/agentic/infrastructure/a2a/identity.py": (88.0, 75.0),
    "src/agentic/infrastructure/persistence/audit.py": (90.0, 78.0),
    "src/agentic/infrastructure/persistence/checkpointer_redis.py": (90.0, 78.0),
    "src/agentic/infrastructure/persistence/threads.py": (85.0, 75.0),
    "src/agentic/infrastructure/redis/rate_limiter.py": (90.0, 80.0),
    "src/agentic/infrastructure/security/approvals.py": (88.0, 76.0),
    "src/agentic/infrastructure/security/guardrails.py": (88.0, 78.0),
    "src/agentic/infrastructure/security/jwt.py": (85.0, 75.0),
    "src/agentic/entrypoints/mcp/security.py": (85.0, 75.0),
    "src/agentic/orchestration/hitl_sm.py": (90.0, 80.0),
}


def _percentage(covered: int, total: int) -> float:
    return 100.0 if total == 0 else covered * 100.0 / total


def _line_counts(summary: dict[str, Any]) -> tuple[int, int]:
    return int(summary.get("covered_lines", 0)), int(summary.get("num_statements", 0))


def _branch_counts(summary: dict[str, Any]) -> tuple[int, int]:
    return int(summary.get("covered_branches", 0)), int(summary.get("num_branches", 0))


def measured_percentages(report: dict[str, Any]) -> tuple[float, float, float]:
    """Return overall line, overall branch, and domain-layer line percentages."""
    totals = report.get("totals")
    files = report.get("files")
    if not isinstance(totals, dict) or not isinstance(files, dict):
        raise ValueError("coverage JSON must contain object fields 'totals' and 'files'")

    covered_lines, total_lines = _line_counts(totals)
    covered_branches, total_branches = _branch_counts(totals)
    if total_lines == 0 or total_branches == 0:
        raise ValueError("coverage JSON has no measured lines or branches")

    domain_covered = 0
    domain_total = 0
    for filename, details in files.items():
        normalized = str(filename).replace("\\", "/")
        if not normalized.startswith("src/agentic/domain/"):
            continue
        summary = details.get("summary", {}) if isinstance(details, dict) else {}
        covered, total = _line_counts(summary)
        domain_covered += covered
        domain_total += total
    if domain_total == 0:
        raise ValueError("coverage JSON contains no src/agentic/domain files")

    return (
        _percentage(covered_lines, total_lines),
        _percentage(covered_branches, total_branches),
        _percentage(domain_covered, domain_total),
    )


def critical_percentages(report: dict[str, Any]) -> dict[str, tuple[float, float]]:
    """Return line and branch percentages for every critical v2 source file."""
    raw_files = report.get("files")
    if not isinstance(raw_files, dict):
        raise ValueError("coverage JSON must contain object field 'files'")
    files = {str(name).replace("\\", "/"): details for name, details in raw_files.items()}
    measured: dict[str, tuple[float, float]] = {}
    for filename in CRITICAL_COVERAGE_FLOORS:
        details = files.get(filename)
        if not isinstance(details, dict):
            raise ValueError(f"coverage JSON is missing critical file '{filename}'")
        summary = details.get("summary")
        if not isinstance(summary, dict):
            raise ValueError(f"coverage JSON has no summary for critical file '{filename}'")
        covered_lines, total_lines = _line_counts(summary)
        covered_branches, total_branches = _branch_counts(summary)
        if total_lines == 0 or total_branches == 0:
            raise ValueError(f"critical file '{filename}' has no measured lines or branches")
        measured[filename] = (
            _percentage(covered_lines, total_lines),
            _percentage(covered_branches, total_branches),
        )
    return measured


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("report", nargs="?", default="coverage.json")
    parser.add_argument("--line-min", type=float, default=90.0)
    parser.add_argument("--branch-min", type=float, default=80.0)
    parser.add_argument("--core-line-min", type=float, default=90.0)
    args = parser.parse_args()

    report_path = Path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    line, branch, core_line = measured_percentages(report)
    print(f"Measured coverage: line={line:.2f}% branch={branch:.2f}% domain-line={core_line:.2f}%")
    critical = critical_percentages(report)

    failures: list[str] = []
    for label, actual, minimum in (
        ("line", line, args.line_min),
        ("branch", branch, args.branch_min),
        ("domain-line", core_line, args.core_line_min),
    ):
        if actual < minimum:
            failures.append(f"{label} {actual:.2f}% < required {minimum:.2f}%")
    for filename, (actual_line, actual_branch) in critical.items():
        min_line, min_branch = CRITICAL_COVERAGE_FLOORS[filename]
        print(f"Critical coverage {filename}: line={actual_line:.2f}% branch={actual_branch:.2f}%")
        if actual_line < min_line:
            failures.append(f"{filename} line {actual_line:.2f}% < required {min_line:.2f}%")
        if actual_branch < min_branch:
            failures.append(f"{filename} branch {actual_branch:.2f}% < required {min_branch:.2f}%")
    if failures:
        for failure in failures:
            print(f"ERROR: {failure}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
