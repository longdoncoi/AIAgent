"""Contract tests guaranteeing all audited K8s, Docker, Compose, and Alembic defects stay fixed."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_sandbox_rbac_uses_configmaps_not_secrets() -> None:
    docs = list(yaml.safe_load_all((ROOT / "deploy/k8s/sandbox-rbac.yaml").read_text(encoding="utf-8")))
    role = next(d for d in docs if d["kind"] == "Role")
    resources = {res for rule in role["rules"] for res in rule["resources"]}
    assert "pods" in resources
    assert "configmaps" in resources
    assert "secrets" not in resources


def test_k8s_network_policies_and_secrets_aligned() -> None:
    netpol = (ROOT / "deploy/k8s/network-policy.yaml").read_text(encoding="utf-8")
    assert "name: allow-rag-bootstrap" in netpol
    assert "port: 6379" in netpol.split("name: allow-rag-bootstrap", 1)[1]

    datastores = (ROOT / "deploy/k8s/datastores.yaml").read_text(encoding="utf-8")
    assert "app: agentic-chat-worker" in datastores

    cnpg = (ROOT / "deploy/overlays/production-ha/postgres-cnpg.yaml").read_text(encoding="utf-8")
    assert "app: agentic-chat-worker" in cnpg

    serving = (ROOT / "deploy/k8s/serving.yaml").read_text(encoding="utf-8")
    assert "app: agentic-temporal-worker" in serving

    ext_secret = (ROOT / "deploy/k8s/external-secret.yaml").read_text(encoding="utf-8")
    maint = ext_secret.split("name: agentic-maintenance-secrets", 1)[1].split("---", 1)[0]
    assert "REDIS_URL" in maint and "REDIS_STATE_URL" in maint

    ha_kust = (ROOT / "deploy/overlays/production-ha/kustomization.yaml").read_text(encoding="utf-8")
    assert 'QDRANT__CLUSTER__P2P__ENABLE_TLS\n                    value: "true"' in ha_kust


def test_dockerfiles_use_pinned_chainguard_and_v2_launcher() -> None:
    for name in ("Dockerfile.api", "Dockerfile.agent", "Dockerfile.mcp"):
        text = (ROOT / "deploy/docker" / name).read_text(encoding="utf-8")
        assert "cgr.dev/chainguard/python:latest-dev@sha256:" in text
        assert "cgr.dev/chainguard/python:latest@sha256:" in text
        assert "slim-bookworm" not in text
        assert "src.agentic.entrypoints.launcher" in text


def test_compose_dev_splits_redis_and_profiles_neo4j() -> None:
    data = yaml.safe_load((ROOT / "deploy/docker/docker-compose.dev.yml").read_text(encoding="utf-8"))
    svcs = data["services"]
    assert svcs["qdrant"]["image"] == "qdrant/qdrant:v1.13.4"
    assert "kg" in svcs["neo4j"]["profiles"]
    assert "redis-state" in svcs
    assert "noeviction" in " ".join(svcs["redis-state"]["command"])
    assert "allkeys-lru" in " ".join(svcs["redis"]["command"])


def test_alembic_migrations_have_zero_app_imports_and_single_thread_index() -> None:
    import ast

    for rel in ("migrations/env.py", "migrations/versions/001_baseline_schema.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith(("src.agentic", "agentic")) for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("src.agentic", "agentic"))

    base_text = (ROOT / "migrations/versions/001_baseline_schema.py").read_text(encoding="utf-8")
    assert "checkpoints_thread_id_idx" not in base_text
    assert "outbox_events" in base_text
    assert "threads" in base_text


def test_a2a_urls_modes_metrics_secret_and_redis_secrets_aligned() -> None:
    cm = yaml.safe_load((ROOT / "deploy/k8s/configmap-secrets.yaml").read_text(encoding="utf-8"))
    cm_data = cm["data"]
    assert cm_data["A2A_MODE"] == "remote"
    for key in ("A2A_CHAT_AGENT_URL", "A2A_RAG_AGENT_URL", "A2A_CODING_AGENT_URL"):
        assert not cm_data[key].endswith("/a2a"), f"{key} must not include legacy /a2a suffix"
    for dead_key in ("VLLM_BASE_URL", "LLAMA_CHAT_BASE_URL", "LLAMA_EMBED_BASE_URL"):
        assert dead_key not in cm_data

    compose = yaml.safe_load((ROOT / "deploy/docker/docker-compose.dev.yml").read_text(encoding="utf-8"))
    api_env = compose["services"]["api"]["environment"]
    assert api_env["A2A_MODE"] == "remote"
    for key in ("A2A_CHAT_AGENT_URL", "A2A_RAG_AGENT_URL", "A2A_CODING_AGENT_URL"):
        assert not api_env[key].endswith("/a2a"), f"compose {key} must not include legacy /a2a suffix"
    for svc in ("agent-chat", "agent-rag", "agent-coding"):
        assert compose["services"][svc]["environment"]["A2A_MODE"] == "inprocess"

    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("A2A_CHAT_AGENT_URL", "A2A_RAG_AGENT_URL", "A2A_CODING_AGENT_URL"):
        line = next(ln for ln in env_example.splitlines() if ln.startswith(f"{key}="))
        assert not line.strip().endswith("/a2a"), f".env.example {key} must not end with /a2a"

    deployments = list(yaml.safe_load_all((ROOT / "deploy/k8s/deployment.yaml").read_text(encoding="utf-8")))
    for name in ("agentic-api", "agentic-chat-agent", "agentic-rag-agent", "agentic-coding-agent"):
        dep = next(d for d in deployments if d and d["kind"] == "Deployment" and d["metadata"]["name"] == name)
        envs = {e["name"]: e for e in dep["spec"]["template"]["spec"]["containers"][0]["env"]}
        tok = envs["METRICS_AUTH_TOKEN"]["valueFrom"]["secretKeyRef"]
        assert tok["name"] == "agentic-metrics-token"
        assert tok["key"] == "token"
        assert tok.get("optional") is not True
        if name != "agentic-api":
            assert envs["A2A_MODE"]["value"] == "inprocess"

    ext_docs = list(yaml.safe_load_all((ROOT / "deploy/k8s/external-secret.yaml").read_text(encoding="utf-8")))
    for secret_name in ("agentic-chat-secrets", "agentic-coding-secrets", "agentic-rag-secrets"):
        doc = next(d for d in ext_docs if d and d["kind"] == "ExternalSecret" and d["metadata"]["name"] == secret_name)
        keys = {item["secretKey"] for item in doc["spec"]["data"]}
        assert {"REDIS_URL", "REDIS_STATE_URL"}.issubset(keys)

    qdrant_ha = (ROOT / "deploy/overlays/production-ha/qdrant-ha.yaml").read_text(encoding="utf-8")
    assert 'os.environ.get("QDRANT_COLLECTION"' in qdrant_ha
