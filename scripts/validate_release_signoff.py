"""Fail-closed validation of the two-commit release attestation.

The release tag points at an attestation-only commit whose sole change is
``evidence/signoff/release-board.json``. The board signs the immutable parent
commit that contains the tested source. This script is the single validator
used by CI and by the local release runbook.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE = ROOT / "evidence" / "prr" / "latest.json"
DEFAULT_BOARD = ROOT / "evidence" / "signoff" / "release-board.json"

REQUIRED_SIGNERS: dict[str, str] = {
    "chief_ai_architect": "Chief AI Architect",
    "lead_backend_engineer": "Lead Backend Engineer",
    "qa_lead": "QA Lead",
    "secops_lead": "SecOps Lead",
    "legal_dpo": "Legal / DPO",
    "finops_lead": "FinOps Lead",
    "data_governance_lead": "Data Governance Lead",
    "principal_sre": "Principal SRE",
    "product_owner": "Product Owner",
}
REQUIRED_SIGNATURE_FIELDS = ("role", "representative", "decision", "signature", "date_utc")
ALLOWED_EVIDENCE_VERDICTS = {
    "APPROVED",
    "APPROVED_WITH_WAIVER",
    "AUTO-EVIDENCE PENDING REVIEW BOARD",
}
ALLOWED_BOARD_VERDICTS = {"APPROVED", "APPROVED_WITH_WAIVER"}


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], text=True, stderr=subprocess.PIPE
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        stderr = getattr(exc, "stderr", "") or str(exc)
        raise SystemExit(f"git {' '.join(args)} failed: {stderr.strip()}") from exc


def validate_evidence(evidence: Any, expected_sha: str) -> list[str]:
    """Validate the automated PRR evidence for the tested source commit."""
    if not isinstance(evidence, dict):
        return ["evidence must be a JSON object"]
    errors: list[str] = []
    if evidence.get("commit_sha") != expected_sha:
        errors.append(
            f"PRR commit_sha {evidence.get('commit_sha')!r} != {expected_sha!r}"
        )
    if evidence.get("verdict") not in ALLOWED_EVIDENCE_VERDICTS:
        errors.append(
            f"PRR verdict {evidence.get('verdict')!r} is not a recognised value"
        )
    checks = evidence.get("checks")
    if evidence.get("all_checks_passed") is not True:
        errors.append("PRR all_checks_passed is not true")
    if not isinstance(checks, list) or not checks:
        errors.append("PRR checks must be a non-empty list")
    else:
        failed = [
            check.get("name", "<unnamed>")
            for check in checks
            if not isinstance(check, dict) or check.get("passed") is not True
        ]
        if failed:
            errors.append(f"PRR contains failed checks: {failed!r}")
    return errors


def validate_signatures(board: dict[str, Any]) -> list[str]:
    """Require all nine board seats to carry a non-empty Go/Waiver signature."""
    errors: list[str] = []
    signatures = board.get("signatures")
    if not isinstance(signatures, dict):
        return ["board.signatures must be an object with 9 signers"]

    extra = set(signatures) - set(REQUIRED_SIGNERS)
    if extra:
        errors.append(f"board.signatures contains unknown signers: {sorted(extra)!r}")

    for signer, expected_role in REQUIRED_SIGNERS.items():
        entry = signatures.get(signer)
        if not isinstance(entry, dict):
            errors.append(f"missing signature: {signer}")
            continue
        for field in REQUIRED_SIGNATURE_FIELDS:
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{signer}.{field} is empty")
        role = entry.get("role")
        if isinstance(role, str) and role.strip() and role.strip() != expected_role:
            errors.append(f"{signer}.role {role!r} != {expected_role!r}")
        if entry.get("decision") not in {"Go", "Waiver"}:
            errors.append(f"{signer}.decision is not Go/Waiver")
    return errors


def validate_board(
    board: Any, expected_subject_sha: str, expected_tag: str
) -> list[str]:
    """Validate the human attestation bound to the immutable source commit."""
    if not isinstance(board, dict):
        return ["board must be a JSON object"]
    errors: list[str] = []
    if board.get("schema_version") != "1.0":
        errors.append("board.schema_version must be '1.0'")
    if board.get("artifact_type") != "release_board_signoff":
        errors.append("board.artifact_type must be 'release_board_signoff'")
    if board.get("commit_sha") != expected_subject_sha:
        errors.append(
            f"board commit_sha {board.get('commit_sha')!r} != {expected_subject_sha!r}"
        )
    if board.get("release_tag") != expected_tag:
        errors.append(
            f"board release_tag {board.get('release_tag')!r} != {expected_tag!r}"
        )
    if board.get("production_ready") is not True:
        errors.append("board production_ready is not True")
    if board.get("verdict") not in ALLOWED_BOARD_VERDICTS:
        errors.append(f"board verdict {board.get('verdict')!r} is not approved")
    if board.get("template") is True:
        errors.append("board is the unsigned template, not a real attestation")
    errors.extend(validate_signatures(board))
    return errors


def validate_attestation_commit(
    *,
    expected_sha: str,
    head_sha: str,
    subject_sha: str,
    commit_with_parents: list[str],
    changed_paths: set[str],
) -> list[str]:
    """Enforce the attestation-only commit shape used by the release tag."""
    errors: list[str] = []
    if head_sha != expected_sha:
        errors.append(f"checked-out HEAD {head_sha!r} != {expected_sha!r}")
    if len(commit_with_parents) != 2 or commit_with_parents[1] != subject_sha:
        errors.append("attestation commit must have exactly one parent")
    if changed_paths != {"evidence/signoff/release-board.json"}:
        errors.append(
            "attestation commit must change only release-board.json; "
            f"changed paths: {sorted(changed_paths)!r}"
        )
    return errors


def _load_json(path: Path) -> Any:
    if not path.exists():
        raise SystemExit(f"missing required artifact: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid JSON in {path}: {exc}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--board", type=Path, default=DEFAULT_BOARD)
    parser.add_argument(
        "--expected-sha",
        default=os.environ.get("EXPECTED_SHA", ""),
        help="Attestation commit SHA (defaults to $EXPECTED_SHA or git HEAD)",
    )
    parser.add_argument(
        "--expected-tag",
        default=os.environ.get("EXPECTED_TAG", ""),
        help="Release tag, for example v1.2.3 (defaults to $EXPECTED_TAG)",
    )
    parser.add_argument(
        "--skip-attestation-commit",
        action="store_true",
        help="Local preflight only: sign HEAD directly instead of the two-commit flow",
    )
    args = parser.parse_args(argv)

    errors: list[str] = []
    expected_sha = args.expected_sha or _git("rev-parse", "HEAD")
    expected_tag = args.expected_tag
    if not expected_tag:
        errors.append("EXPECTED_TAG is required (for example v1.2.3)")

    if args.skip_attestation_commit:
        subject_sha = expected_sha
    else:
        head_sha = _git("rev-parse", "HEAD")
        subject_sha = _git("rev-parse", "HEAD^")
        commit_with_parents = _git("rev-list", "--parents", "-n", "1", "HEAD").split()
        changed_paths = {
            path
            for path in _git(
                "diff-tree",
                "--no-commit-id",
                "--name-only",
                "-r",
                subject_sha,
                expected_sha,
            ).splitlines()
            if path
        }
        errors.extend(
            validate_attestation_commit(
                expected_sha=expected_sha,
                head_sha=head_sha,
                subject_sha=subject_sha,
                commit_with_parents=commit_with_parents,
                changed_paths=changed_paths,
            )
        )

    evidence = _load_json(args.evidence)
    board = _load_json(args.board)
    # PRR evidence certifies the tested source commit (subject_sha), matching the board.
    errors.extend(validate_evidence(evidence, subject_sha))
    errors.extend(validate_board(board, subject_sha, expected_tag))

    if errors:
        print("::error::Release sign-off validation FAILED (deploy blocked):")
        for error in errors:
            print(f"  - {error}")
        return 1

    print(f"::notice::Release sign-off verified for {expected_tag} {expected_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
