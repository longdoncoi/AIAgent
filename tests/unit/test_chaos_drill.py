"""Fail-closed tests for the Chaos Mesh drill harness."""

from __future__ import annotations

import pytest

from scripts.run_chaos_drill import _postgres_selector, main


def test_dry_run_prints_plans_and_mutates_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "DRY RUN" in output
    assert "PodChaos" in output
    assert "NetworkChaos" in output
    assert "pod-kill" in output
    assert "partition" in output


def test_refuses_to_mutate_without_confirmation() -> None:
    with pytest.raises(SystemExit, match="--confirm"):
        main([])


def test_confirmed_run_requires_api_credentials() -> None:
    with pytest.raises(SystemExit, match="--base-url and --token"):
        main(["--confirm"])


def test_postgres_selector_parses_operator_labels() -> None:
    assert _postgres_selector("cnpg.io/cluster=postgres") == {
        "cnpg.io/cluster": "postgres"
    }


def test_postgres_selector_rejects_malformed_input() -> None:
    with pytest.raises(SystemExit, match="key=value"):
        _postgres_selector("postgres")
