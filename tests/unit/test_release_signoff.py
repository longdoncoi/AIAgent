"""Tests for the fail-closed release sign-off validator and governance plan."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.setup_github_governance import (
    environment_payload,
    protection_payload,
    ruleset_payload,
    tag_ruleset_payload,
)
from scripts.validate_release_signoff import (
    REQUIRED_SIGNERS,
    main,
    validate_attestation_commit,
    validate_board,
    validate_evidence,
    validate_signatures,
)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "evidence" / "signoff" / "release-board.template.json"
SHA = "a" * 40
TAG = "v1.2.3"


def _valid_board() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "artifact_type": "release_board_signoff",
        "template": False,
        "release_tag": TAG,
        "commit_sha": SHA,
        "production_ready": True,
        "verdict": "APPROVED",
        "signed_at_utc": "2026-11-30T00:00:00Z",
        "signatures": {
            signer: {
                "role": role,
                "representative": f"{role} representative",
                "decision": "Go",
                "signature": f"sig-{signer}",
                "date_utc": "2026-11-30T00:00:00Z",
            }
            for signer, role in REQUIRED_SIGNERS.items()
        },
    }


def _valid_evidence() -> dict[str, Any]:
    return {
        "commit_sha": SHA,
        "verdict": "AUTO-EVIDENCE PENDING REVIEW BOARD",
        "all_checks_passed": True,
        "checks": [{"name": "ruff_check", "passed": True}],
    }


def test_template_is_rejected() -> None:
    template = json.loads(TEMPLATE.read_text(encoding="utf-8"))
    errors = validate_board(template, SHA, TAG)
    assert any("unsigned template" in error for error in errors)
    assert len(template["signatures"]) == 9


def test_complete_board_is_accepted() -> None:
    assert validate_board(_valid_board(), SHA, TAG) == []


def test_missing_or_empty_signature_is_rejected() -> None:
    board = _valid_board()
    del board["signatures"]["qa_lead"]
    errors = validate_board(board, SHA, TAG)
    assert any("qa_lead" in error for error in errors)

    board = _valid_board()
    board["signatures"]["qa_lead"]["signature"] = " "
    errors = validate_signatures(board)
    assert any("qa_lead.signature" in error for error in errors)


def test_wrong_role_and_decision_are_rejected() -> None:
    board = _valid_board()
    board["signatures"]["secops_lead"]["role"] = "Someone Else"
    board["signatures"]["secops_lead"]["decision"] = "Pending"
    errors = validate_board(board, SHA, TAG)
    assert any("secops_lead.role" in error for error in errors)
    assert any("secops_lead.decision" in error for error in errors)


def test_board_must_bind_to_the_source_commit_and_tag() -> None:
    board = _valid_board()
    board["commit_sha"] = "b" * 40
    board["release_tag"] = "v9.9.9"
    errors = validate_board(board, SHA, TAG)
    assert any("commit_sha" in error for error in errors)
    assert any("release_tag" in error for error in errors)


def test_evidence_rejects_stale_sha_and_failed_checks() -> None:
    evidence = _valid_evidence()
    evidence["commit_sha"] = "b" * 40
    evidence["checks"].append({"name": "ragas", "passed": False})
    errors = validate_evidence(evidence, SHA)
    assert any("commit_sha" in error for error in errors)
    assert any("failed checks" in error for error in errors)


def test_attestation_commit_must_only_add_the_board_file() -> None:
    errors = validate_attestation_commit(
        expected_sha=SHA,
        head_sha=SHA,
        subject_sha="b" * 40,
        commit_with_parents=[SHA, "b" * 40],
        changed_paths={"evidence/signoff/release-board.json", "src/agentic/api/main.py"},
    )
    assert any("only release-board.json" in error for error in errors)

    assert (
        validate_attestation_commit(
            expected_sha=SHA,
            head_sha=SHA,
            subject_sha="b" * 40,
            commit_with_parents=[SHA, "b" * 40],
            changed_paths={"evidence/signoff/release-board.json"},
        )
        == []
    )


def test_cli_local_preflight(tmp_path: Path) -> None:
    evidence_path = tmp_path / "latest.json"
    board_path = tmp_path / "release-board.json"
    evidence_path.write_text(json.dumps(_valid_evidence()), encoding="utf-8")
    board_path.write_text(json.dumps(_valid_board()), encoding="utf-8")

    args = [
        "--evidence",
        str(evidence_path),
        "--board",
        str(board_path),
        "--expected-sha",
        SHA,
        "--expected-tag",
        TAG,
        "--skip-attestation-commit",
    ]
    assert main(args) == 0

    board = _valid_board()
    board["production_ready"] = False
    board_path.write_text(json.dumps(board), encoding="utf-8")
    assert main(args) == 1


def test_governance_payloads_disable_bypass_and_enforce_reviews() -> None:
    checks = ["Lint", "Tests"]
    protection = protection_payload(checks)
    assert protection["enforce_admins"] is True
    assert protection["allow_force_pushes"] is False
    assert protection["allow_deletions"] is False
    assert protection["required_pull_request_reviews"]["required_approving_review_count"] == 1
    assert protection["required_status_checks"]["contexts"] == checks

    ruleset = ruleset_payload(checks)
    assert ruleset["enforcement"] == "active"
    assert ruleset["bypass_actors"] == []
    assert ruleset["conditions"]["ref_name"]["include"] == ["refs/heads/main"]
    rule_types = {rule["type"] for rule in ruleset["rules"]}
    assert {"deletion", "non_fast_forward", "pull_request", "required_status_checks"} <= (
        rule_types
    )

    tag_ruleset = tag_ruleset_payload()
    assert tag_ruleset["target"] == "tag"
    assert tag_ruleset["bypass_actors"] == []
    assert tag_ruleset["conditions"]["ref_name"]["include"] == ["refs/tags/v*"]

    environment = environment_payload([{"type": "User", "id": 1}])
    assert environment["can_admins_bypass"] is False
    assert environment["prevent_self_review"] is True
    assert environment["deployment_branch_policy"] == {
        "protected_branches": True,
        "custom_branch_policies": False,
    }
    assert environment["reviewers"] == [{"type": "User", "id": 1}]
