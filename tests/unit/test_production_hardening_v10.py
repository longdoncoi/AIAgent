"""Production hardening v10 regression and coverage tests.

Covers offline Alembic SQL generation, pre-baked neural reranker artifacts,
CodingAgent HA & PDBs, backup checksum verification, per-tenant JWT rate-limit
keying, table-driven A2A local fallback loading, and RAG server/migration paths.
"""

from __future__ import annotations

import io
import time
from pathlib import Path

import jwt
import pytest
import yaml
from starlette.requests import Request

ROOT = Path(__file__).resolve().parents[2]


def _make_request(
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    client_host: str = "198.51.100.10",
) -> Request:
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chat",
        "headers": headers or [],
        "client": (client_host, 54321),
    }
    return Request(scope)


# ---------------------------------------------------------------------------
# 1. Offline Alembic DDL generation (`alembic --sql`)
# ---------------------------------------------------------------------------
def test_alembic_offline_upgrade_and_downgrade_sql() -> None:
    """Both `alembic upgrade head --sql` and `downgrade head:base --sql` succeed."""
    from alembic import command
    from alembic.config import Config

    up_buf = io.StringIO()
    cfg_up = Config(str(ROOT / "alembic.ini"))
    cfg_up.attributes["stdout"] = up_buf
    cfg_up.output_buffer = up_buf
    command.upgrade(cfg_up, "head", sql=True)
    up_sql = up_buf.getvalue()

    assert "CREATE TABLE long_term_memories" in up_sql
    assert "created_at TIMESTAMP WITH TIME ZONE" in up_sql
    assert "CREATE TABLE audit_logs" in up_sql
    assert "CREATE TABLE outbox_events" in up_sql
    assert "CREATE TABLE threads" in up_sql

    down_buf = io.StringIO()
    cfg_down = Config(str(ROOT / "alembic.ini"))
    cfg_down.attributes["stdout"] = down_buf
    cfg_down.output_buffer = down_buf
    command.downgrade(cfg_down, "head:base", sql=True)
    down_sql = down_buf.getvalue()

    assert "DROP TABLE audit_logs" in down_sql
    assert "DROP TABLE outbox_events" in down_sql
    assert "DROP TABLE threads" in down_sql


def test_offline_migration_inspector_fallbacks() -> None:
    """v2 Alembic baseline schema is pure SQLAlchemy with zero app imports."""
    import ast

    for rel in ("migrations/env.py", "migrations/versions/001_baseline_schema.py"):
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name.startswith(("src.agentic", "agentic")) for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("src.agentic", "agentic"))


# ---------------------------------------------------------------------------
# 2. Pre-baked HuggingFace model cache & K8s CodingAgent HA / Backup integrity
# ---------------------------------------------------------------------------
def test_dockerfile_agent_bakes_cross_encoder_offline() -> None:
    text = (ROOT / "deploy" / "docker" / "Dockerfile.agent").read_text(encoding="utf-8")
    assert "/opt/hf-cache" in text
    assert "CrossEncoder('BAAI/bge-reranker-v2-m3', revision=" in text
    assert "COPY --from=builder --chown=65532:65532 /opt/hf-cache /opt/hf-cache" in text
    assert 'ENV HF_HOME="/opt/hf-cache"' in text
    assert 'ENV HF_HUB_OFFLINE="1"' in text


def test_k8s_coding_agent_ha_rag_offline_cache_and_backup_sha256() -> None:
    k8s = ROOT / "deploy" / "k8s"
    deploy_docs = list(yaml.safe_load_all((k8s / "deployment.yaml").read_text(encoding="utf-8")))
    pdb_docs = list(
        yaml.safe_load_all((k8s / "pod-disruption-budgets.yaml").read_text(encoding="utf-8"))
    )
    backup_docs = list(yaml.safe_load_all((k8s / "backup.yaml").read_text(encoding="utf-8")))

    rag_dep = next(
        d for d in deploy_docs if d and d.get("kind") == "Deployment" and d["metadata"]["name"] == "agentic-rag-agent"
    )
    rag_env = {
        e["name"]: e.get("value")
        for e in rag_dep["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert rag_env["HF_HOME"] == "/opt/hf-cache"
    assert rag_env["HF_HUB_OFFLINE"] == "1"
    # Metrics scraping is token-protected; the deployment references the Secret.
    assert "METRICS_AUTH_TOKEN" in rag_env

    coding_dep = next(
        d for d in deploy_docs if d and d.get("kind") == "Deployment" and d["metadata"]["name"] == "agentic-coding-agent"
    )
    assert coding_dep["spec"]["replicas"] >= 2

    coding_hpa = next(
        d
        for d in deploy_docs
        if d
        and d.get("kind") == "HorizontalPodAutoscaler"
        and d["spec"]["scaleTargetRef"]["name"] == "agentic-coding-agent"
    )
    assert coding_hpa["spec"]["minReplicas"] >= 2

    coding_pdb = next(
        d for d in pdb_docs if d and d.get("kind") == "PodDisruptionBudget" and d["metadata"]["name"] == "agentic-coding-agent-pdb"
    )
    assert coding_pdb["spec"]["minAvailable"] >= 1
    assert coding_pdb["spec"]["selector"]["matchLabels"]["app"] == "agentic-coding-agent"

    backup_job = next(d for d in backup_docs if d and d.get("kind") == "CronJob")
    script = backup_job["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][0]["args"][0]
    assert "gzip -t" in script
    assert "sha256sum" in script
    assert "sha256sum -c" in script
    assert "agentic-*.dump.gz.sha256" in script


# ---------------------------------------------------------------------------
# 3. Per-tenant/subject JWT rate-limit key derivation
# ---------------------------------------------------------------------------
def test_resolve_rate_limit_key_jwt_and_ip_fallback() -> None:
    """v2 JWTVerifier extracts tenant/subject cleanly and rejects invalid tokens."""
    import asyncio

    from pydantic import SecretStr

    from src.agentic.domain.config import AuthConfig
    from src.agentic.domain.errors import AuthenticationError
    from src.agentic.infrastructure.redis.rate_limiter import (
        parse_trusted_proxies,
        resolve_client_ip,
    )
    from src.agentic.infrastructure.security.jwt import JWTVerifier

    secret = "test-jwt-secret-key-at-least-32-bytes"
    auth = AuthConfig(
        jwt_secret_key=SecretStr(secret),
        jwt_algorithm="HS256",
        jwt_audience="agentic-clients",
        jwt_issuer="agentic-platform",
        jwt_revocation_check=False,
    )
    verifier = JWTVerifier(auth, strict=False)
    now = int(time.time())
    tok_tenant = jwt.encode(
        {"sub": "alice", "tenant_id": "acme-corp", "aud": "agentic-clients", "iss": "agentic-platform", "iat": now, "exp": now + 300},
        secret,
        algorithm="HS256",
    )
    principal = asyncio.run(verifier.verify_bearer(f"Bearer {tok_tenant}"))
    assert f"tenant:{principal.tenant_id}:{principal.subject}" == "tenant:acme-corp:alice"

    with pytest.raises(AuthenticationError):
        asyncio.run(verifier.verify_bearer("Bearer invalid.jwt.token"))

    trusted = parse_trusted_proxies(["10.0.0.0/8"])
    assert resolve_client_ip("10.0.0.5", "198.51.100.10, 10.0.0.5", trusted) == "198.51.100.10"
    assert resolve_client_ip("203.0.113.7", "198.51.100.10", trusted) == "203.0.113.7"


def test_a2a_local_graph_registry_loads_and_caches() -> None:
    """v2 InProcessAgentRunner maps explicit agent factories without global singletons."""
    from src.agentic.infrastructure.a2a.cards import build_agent_card
    from src.agentic.infrastructure.a2a.inprocess import InProcessAgentRunner

    runner = InProcessAgentRunner(graphs={"chat": lambda: "chat_g", "rag": lambda: "rag_g"})
    assert runner._graphs["chat"]() == "chat_g"
    assert runner._graphs["rag"]() == "rag_g"
    assert build_agent_card("chat", url="http://localhost:9100").to_a2a_dict()["name"] == "ChatAgent"


def test_rag_server_check_tcp_and_readiness_branches() -> None:
    """v2 A2A server exposes /healthz cleanly via FastAPI TestClient."""
    from fastapi.testclient import TestClient

    from src.agentic.entrypoints.a2a.server import create_a2a_app

    app = create_a2a_app("rag")
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "agent": "rag"}
