"""Regression tests for the production HA overlay invariants."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = ROOT / "deploy" / "overlays" / "production-ha"


def _render() -> list[dict[str, Any]]:
    if shutil.which("kubectl") is None:
        pytest.skip("kubectl is not available to render the Kustomize overlay")
    result = subprocess.run(
        ["kubectl", "kustomize", str(OVERLAY)],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return [doc for doc in yaml.safe_load_all(result.stdout) if doc]


def _one(docs: list[dict[str, Any]], kind: str, name: str) -> dict[str, Any]:
    matches = [
        doc
        for doc in docs
        if doc.get("kind") == kind and doc.get("metadata", {}).get("name") == name
    ]
    assert len(matches) == 1, f"expected exactly one {kind}/{name}, found {len(matches)}"
    return matches[0]


def test_production_argocd_application_uses_the_ha_overlay() -> None:
    application = yaml.safe_load(
        (ROOT / "deploy" / "k8s" / "argocd-application.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert application["spec"]["source"]["path"] == "deploy/overlays/production-ha"


def test_cnpg_replaces_single_node_postgres() -> None:
    docs = _render()
    assert not [
        doc
        for doc in docs
        if doc.get("kind") == "StatefulSet"
        and doc.get("metadata", {}).get("name") == "postgres"
    ]

    cluster = _one(docs, "Cluster", "postgres")
    spec = cluster["spec"]
    assert spec["instances"] == 3
    assert spec["enableSuperuserAccess"] is False
    assert spec["backup"]["barmanObjectStore"]["wal"]["compression"] == "gzip"
    assert spec["backup"]["retentionPolicy"] == "30d"

    service = _one(docs, "Service", "postgres-svc")
    assert service["spec"]["selector"] == {
        "cnpg.io/cluster": "postgres",
        "cnpg.io/instanceRole": "primary",
    }

    scheduled = _one(docs, "ScheduledBackup", "postgres-daily")
    assert scheduled["spec"]["cluster"] == {"name": "postgres"}


def test_qdrant_is_a_three_node_replicated_cluster() -> None:
    docs = _render()
    statefulset = _one(docs, "StatefulSet", "qdrant")
    assert statefulset["spec"]["replicas"] == 3
    assert statefulset["spec"]["serviceName"] == "qdrant-headless"
    assert statefulset["spec"]["podManagementPolicy"] == "Parallel"

    container = statefulset["spec"]["template"]["spec"]["containers"][0]
    env = {item["name"]: item.get("value") for item in container["env"]}
    assert env["QDRANT__CLUSTER__ENABLED"] == "true"
    assert env["QDRANT__CLUSTER__P2P__PORT"] == "6335"
    assert env["QDRANT__CLUSTER__P2P__ENABLE_TLS"] == "false"
    assert {port["name"] for port in container["ports"]} >= {"http", "grpc", "p2p"}

    # Every node needs an explicit --uri, and non-zero nodes need --bootstrap;
    # otherwise cluster mode starts three isolated single-node clusters.
    startup = container["args"][0]
    assert "--uri" in startup
    assert "--bootstrap" in startup
    assert "qdrant-0.qdrant-headless:6335" in startup

    affinity = statefulset["spec"]["template"]["spec"]["affinity"]
    assert affinity["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]

    volume = statefulset["spec"]["volumeClaimTemplates"][0]["spec"]
    assert volume["storageClassName"] == "gp3"
    assert volume["resources"]["requests"]["storage"] == "50Gi"

    headless = _one(docs, "Service", "qdrant-headless")
    assert headless["spec"]["clusterIP"] == "None"
    assert headless["spec"]["publishNotReadyAddresses"] is True

    pdb = _one(docs, "PodDisruptionBudget", "qdrant-pdb")
    assert pdb["spec"]["minAvailable"] == 2

    config = _one(docs, "ConfigMap", "agentic-config")["data"]
    assert config["QDRANT_SHARD_NUMBER"] == "3"
    assert config["QDRANT_REPLICATION_FACTOR"] == "3"
    assert config["QDRANT_WRITE_CONSISTENCY_FACTOR"] == "2"

    reconcile = _one(docs, "CronJob", "qdrant-ha-reconcile")
    script = reconcile["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0][
        "args"
    ][0]
    assert "replication_factor" in script
    assert "write_consistency_factor" in script


def test_qdrant_p2p_and_reconcile_network_paths_are_explicit() -> None:
    docs = _render()
    p2p = _one(docs, "NetworkPolicy", "allow-qdrant-cluster")
    assert p2p["spec"]["podSelector"]["matchLabels"] == {"app": "qdrant"}
    for direction in ("ingress", "egress"):
        ports = {
            port["port"]
            for rule in p2p["spec"][direction]
            for port in rule.get("ports", [])
        }
        assert 6335 in ports

    reconcile = _one(docs, "NetworkPolicy", "allow-qdrant-ha-reconcile")
    ports = {
        port["port"]
        for rule in reconcile["spec"]["egress"]
        for port in rule.get("ports", [])
    }
    assert 6333 in ports


def test_temporal_uses_dedicated_database_and_two_replicas() -> None:
    docs = _render()
    deployment = _one(docs, "Deployment", "temporal")
    assert deployment["spec"]["replicas"] == 2
    env = {
        item["name"]: item
        for item in deployment["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert env["DBNAME"]["value"] == "temporal"
    assert env["VISIBILITY_DBNAME"]["value"] == "temporal_visibility"
    assert env["POSTGRES_USER"]["valueFrom"]["secretKeyRef"]["name"] == (
        "agentic-temporal-db-secrets"
    )
    assert env["POSTGRES_PWD"]["valueFrom"]["secretKeyRef"]["name"] == (
        "agentic-temporal-db-secrets"
    )
    assert env["SKIP_SCHEMA_SETUP"]["value"] == "true"

    role = _one(docs, "DatabaseRole", "temporal")
    assert role["spec"]["passwordSecret"]["name"] == "agentic-temporal-db-secrets"
    assert _one(docs, "Database", "temporal")["spec"]["owner"] == "temporal"
    assert _one(docs, "Database", "temporal-visibility")["spec"]["name"] == (
        "temporal_visibility"
    )
    assert _one(docs, "Job", "temporal-schema-setup")["spec"]["backoffLimit"] >= 1
    assert _one(docs, "PodDisruptionBudget", "temporal-pdb")["spec"]["minAvailable"] == 1

    egress = _one(docs, "NetworkPolicy", "allow-temporal-postgres")
    selector = egress["spec"]["podSelector"]["matchExpressions"][0]
    assert selector["key"] == "app"
    assert set(selector["values"]) == {"temporal", "temporal-schema-setup"}
    assert egress["spec"]["egress"][0]["to"][0]["podSelector"]["matchLabels"] == {
        "cnpg.io/cluster": "postgres"
    }


def test_redis_is_externalized_to_a_managed_endpoint() -> None:
    docs = _render()
    for name in ("redis-cache", "redis-state"):
        assert not [
            doc
            for doc in docs
            if doc.get("kind") == "StatefulSet"
            and doc.get("metadata", {}).get("name") == name
        ], f"HA overlay still deploys the single-node {name} StatefulSet"
        assert not [
            doc
            for doc in docs
            if doc.get("kind") == "Service"
            and doc.get("metadata", {}).get("name") in {name, "redis-master"}
        ], f"HA overlay still exposes the single-node {name} Service"

    # Workloads still receive REDIS_URL/REDIS_STATE_URL from their ExternalSecret.
    external_secrets = {
        doc["metadata"]["name"]: doc
        for doc in docs
        if doc.get("kind") == "ExternalSecret"
    }
    for secret_name in (
        "agentic-api-secrets",
        "agentic-rag-secrets",
        "agentic-mcp-secrets",
        "agentic-temporal-secrets",
    ):
        keys = {
            item["secretKey"]
            for item in external_secrets[secret_name]["spec"]["data"]
        }
        assert {"REDIS_URL", "REDIS_STATE_URL"} <= keys


def test_overlay_added_workloads_use_the_release_image_pin() -> None:
    docs = _render()
    rendered = yaml.safe_dump_all(docs)
    assert "IMMUTABLE_SHA_REQUIRED" not in rendered, (
        "overlay-added workloads escaped the image transformer and would deploy "
        "an immutable-SHA placeholder"
    )
    assert "sha-REPLACE_WITH_COMMIT_SHA" in rendered

    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    publish_block = ci.split("publish-and-deploy:", 1)[1]
    assert "deploy/overlays/production-ha/kustomization.yaml" in publish_block
    assert (
        "git add deploy/k8s/kustomization.yaml "
        "deploy/overlays/production-ha/kustomization.yaml"
    ) in publish_block


def test_pitr_readiness_is_fail_closed() -> None:
    docs = _render()
    cronjob = _one(docs, "CronJob", "postgres-pitr-readiness")
    script = cronjob["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0][
        "args"
    ][0]
    assert "SHOW archive_mode" in script
    assert "pg_stat_archiver" in script
    assert "pg_stat_replication" in script
    assert "exit 1" in script
    assert "PITR_MAX_ARCHIVE_LAG_SECONDS" in script


def test_ha_network_policy_covers_cnpg_pods() -> None:
    docs = _render()
    policy = _one(docs, "NetworkPolicy", "allow-cnpg-postgres")
    assert policy["spec"]["podSelector"]["matchLabels"] == {
        "cnpg.io/cluster": "postgres"
    }
    assert policy["spec"]["policyTypes"] == ["Ingress", "Egress"]
    ports = {
        port["port"]
        for rule in policy["spec"]["egress"]
        for port in rule.get("ports", [])
    }
    assert {443, 5432, 8000}.issubset(ports)

    # Temporal (tier: datastore) and one-shot maintenance jobs must be able to
    # reach the CNPG primary; otherwise the operator labels isolate them.
    ingress_selectors = [
        source["podSelector"]["matchLabels"]
        for rule in policy["spec"]["ingress"]
        for source in rule.get("from", [])
        if "podSelector" in source
    ]
    assert {"app": "temporal"} in ingress_selectors
    assert {"app": "temporal-schema-setup"} in ingress_selectors
    assert {"app": "agentic-pitr-readiness"} in ingress_selectors

    pitr = _one(docs, "NetworkPolicy", "allow-pitr-readiness")
    assert pitr["spec"]["egress"][0]["to"][0]["podSelector"]["matchLabels"] == {
        "cnpg.io/cluster": "postgres"
    }
