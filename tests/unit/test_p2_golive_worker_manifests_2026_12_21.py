"""Kubernetes chat-worker manifest isolation tests split from go-live P2 suite."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
K8S = ROOT / "deploy" / "k8s"


def _yaml_docs(path: Path) -> list[dict[str, object]]:
    return [
        doc
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict)
    ]


def test_k8s_chat_worker_manifests_and_isolation() -> None:
    docs = _yaml_docs(K8S / "chat-worker.yaml")
    deployments = [doc for doc in docs if doc.get("kind") == "Deployment"]
    assert len(deployments) == 1
    deployment = deployments[0]
    assert deployment["metadata"]["name"] == "agentic-chat-worker"
    pod_spec = deployment["spec"]["template"]["spec"]
    assert pod_spec["serviceAccountName"] == "agentic-chat-worker-sa"
    assert pod_spec["automountServiceAccountToken"] is False
    container = pod_spec["containers"][0]
    assert container["command"] == [
        "python",
        "-m",
        "src.agentic.runtime_entrypoint",
        "worker",
    ]
    env = {item["name"]: item.get("value") for item in container["env"]}
    assert env["SERVICE_ROLE"] == "worker"
    assert env["CHAT_WORKER_HEALTH_PORT"] == "9106"
    assert env["CHAT_WORKER_MODULE"] == "src.agentic.api.worker_main"
    assert any(
        source.get("secretRef", {}).get("name") == "agentic-chat-worker-secrets"
        for source in container["envFrom"]
    )
    assert container["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["runAsNonRoot"] is True

    pdbs = [doc for doc in docs if doc.get("kind") == "PodDisruptionBudget"]
    assert len(pdbs) == 1
    assert pdbs[0]["metadata"]["name"] == "agentic-chat-worker-pdb"
    assert pdbs[0]["spec"]["minAvailable"] == 1

    kustom = yaml.safe_load(
        (K8S / "kustomization.yaml").read_text(encoding="utf-8")
    )
    assert "chat-worker.yaml" in kustom["resources"]

    secret_docs = _yaml_docs(K8S / "external-secret.yaml")
    worker_secret = next(
        doc
        for doc in secret_docs
        if doc.get("metadata", {}).get("name") == "agentic-chat-worker-secrets"
    )
    keys = {item["secretKey"] for item in worker_secret["spec"]["data"]}
    assert {
        "S2S_INTERNAL_TOKEN",
        "APPROVAL_PRIVATE_KEY",
        "LITELLM_API_KEY",
        "POSTGRES_URI",
        "REDIS_URL",
        "REDIS_STATE_URL",
        "CHECKPOINT_HMAC_SECRET",
        "QDRANT_API_KEY",
    } <= keys

    service_accounts = _yaml_docs(K8S / "service-accounts.yaml")
    assert any(
        doc.get("kind") == "ServiceAccount"
        and doc.get("metadata", {}).get("name") == "agentic-chat-worker-sa"
        for doc in service_accounts
    )

    network_policies = _yaml_docs(K8S / "network-policy.yaml")
    worker_policy = next(
        doc
        for doc in network_policies
        if doc.get("metadata", {}).get("name") == "allow-chat-worker"
    )
    assert (
        worker_policy["spec"]["podSelector"]["matchLabels"]["app"]
        == "agentic-chat-worker"
    )
    egress = worker_policy["spec"]["egress"]
    ports = {
        port["port"]
        for rule in egress
        for port in rule.get("ports", [])
    }
    assert {9100, 9101, 9102} <= ports
    assert worker_policy["spec"]["policyTypes"] == ["Egress"]

    istio_text = (K8S / "istio-security.yaml").read_text(encoding="utf-8")
    assert (
        "cluster.local/ns/agentic-platform/sa/agentic-chat-worker-sa"
        in istio_text
    )
