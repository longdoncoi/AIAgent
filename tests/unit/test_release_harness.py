"""Regression tests for the deployed-stack release harness.

The workflows only run on demand, so ordinary CI would never notice if the
load profile, live E2E suite, or chaos drill were accidentally weakened.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"


def _workflow(name: str) -> dict[str, object]:
    document = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def test_live_e2e_workflow_runs_the_deployed_suite_with_a_token() -> None:
    workflow = _workflow("live-e2e.yml")
    jobs = workflow["jobs"]
    assert isinstance(jobs, dict)
    e2e = jobs["live-e2e"]
    assert e2e["environment"] == "${{ inputs.environment }}"
    text = yaml.safe_dump(e2e)
    assert "tests/e2e/test_live_stack.py" in text
    assert "E2E_BASE_URL" in text
    assert "E2E_BEARER_TOKEN" in text
    assert "if: always()" in text


def test_load_soak_is_one_hundred_users_for_five_minutes() -> None:
    workflow = _workflow("live-e2e.yml")
    jobs = workflow["jobs"]
    assert isinstance(jobs, dict)
    soak = jobs["load-soak"]
    assert soak["needs"] == ["live-e2e"]
    text = yaml.safe_dump(soak)
    assert "--users 100" in text
    assert "--spawn-rate 10" in text
    assert "--run-time 5m" in text
    assert "tests/load/locustfile.py" in text
    assert "LOCUST_AUTH_TOKEN" in text


def test_chaos_workflow_requires_a_cluster_runner_and_confirmation() -> None:
    workflow = _workflow("live-e2e.yml")
    jobs = workflow["jobs"]
    assert isinstance(jobs, dict)
    chaos = jobs["chaos"]
    text = yaml.safe_dump(chaos)
    assert "self-hosted" in text
    assert "scripts/run_chaos_drill.py" in text
    assert "--confirm" in text
    assert "KUBE_NAMESPACE" in text


def test_chaos_manifests_cover_pod_kill_and_network_partition() -> None:
    pod_kill = yaml.safe_load(
        (ROOT / "deploy" / "chaos" / "pod-kill.yaml").read_text(encoding="utf-8")
    )
    assert pod_kill["kind"] == "PodChaos"
    assert pod_kill["spec"]["action"] == "pod-kill"

    partition = yaml.safe_load(
        (ROOT / "deploy" / "chaos" / "network-partition.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert partition["kind"] == "NetworkChaos"
    assert partition["spec"]["action"] == "partition"
    assert partition["spec"]["direction"] == "to"
    assert partition["spec"]["target"]["selector"]["labelSelectors"] == {
        "cnpg.io/cluster": "postgres"
    }
