"""Integration-style tests for every retained study & production stack using in-memory fakes."""

from __future__ import annotations

import fnmatch
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from temporalio.api.common.v1 import Payload

from src.agentic.application.container import build_container
from src.agentic.application.services import RAGService, RTBFService
from src.agentic.domain.config import (
    AuthConfig,
    NotificationConfig,
    RAGConfig,
    Settings,
)
from src.agentic.domain.context import ExecutionContext, Principal
from src.agentic.domain.errors import AuthorizationError, BudgetExceededError
from src.agentic.domain.models import MemoryEntry
from src.agentic.entrypoints.http.app import create_app
from src.agentic.entrypoints.temporal.codec import RotatingAESGCMPayloadCodec
from src.agentic.entrypoints.temporal.workflows import AgentExecutionWorkflow
from src.agentic.infrastructure.a2a.identity import A2AEnvelopeSigner, A2AEnvelopeVerifier
from src.agentic.infrastructure.a2a.task_store import A2ATaskStore
from src.agentic.infrastructure.crypto import KeyringAESGCM, generate_ed25519_keypair_b64
from src.agentic.infrastructure.llm.budget import BudgetGuard, BudgetPolicy
from src.agentic.infrastructure.llm.cache import (
    MultiTierPromptCache,
    SemanticCache,
    build_kv_prefix_headers,
)
from src.agentic.infrastructure.notifications.service import NotificationService
from src.agentic.infrastructure.persistence.audit import InMemoryAuditLog
from src.agentic.infrastructure.persistence.checkpointer_redis import RedisCheckpointer
from src.agentic.infrastructure.persistence.outbox import InMemoryOutboxRepository
from src.agentic.infrastructure.persistence.threads import InMemoryThreadRepository
from src.agentic.infrastructure.rag.cache import RAGRetrievalCache
from src.agentic.infrastructure.rag.embedding import deterministic_dev_embedding
from src.agentic.infrastructure.rag.kg_networkx import NetworkXKnowledgeGraph
from src.agentic.infrastructure.rag.llamaindex_chunker import LlamaIndexHierarchicalChunker
from src.agentic.infrastructure.rag.qdrant_store import QdrantHybridStore
from src.agentic.infrastructure.rag.reranker import CrossEncoderReranker
from src.agentic.infrastructure.resilience import CircuitBreaker
from src.agentic.ports.observability import NotificationEvent


class _FakePipeline:
    def __init__(self, redis: _FakeAsyncRedis) -> None:
        self._redis = redis
        self._ops: list[Any] = []

    async def __aenter__(self) -> _FakePipeline:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def set(self, key: str, value: Any, ex: int | None = None, nx: bool = False) -> _FakePipeline:
        self._ops.append(lambda: self._redis.set(key, value, ex=ex, nx=nx))
        return self

    def zadd(self, key: str, mapping: dict[str, float]) -> _FakePipeline:
        self._ops.append(lambda: self._redis.zadd(key, mapping))
        return self

    def expire(self, key: str, ttl: int) -> _FakePipeline:
        self._ops.append(lambda: self._redis.expire(key, ttl))
        return self

    async def execute(self) -> list[Any]:
        return [await op() for op in self._ops]


class _FakeAsyncRedis:
    """Minimal async Redis fake supporting checkpointer/cache tests cleanly."""

    def __init__(self) -> None:
        self.kv: dict[str, Any] = {}
        self.hashes: dict[str, dict[str, Any]] = {}
        self.zsets: dict[str, dict[str, float]] = {}

    async def get(self, key: str) -> Any:
        return self.kv.get(key)

    async def set(self, key: str, value: Any, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def incr(self, key: str) -> int:
        val = int(self.kv.get(key, 0)) + 1
        self.kv[key] = val
        return val

    async def zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.zsets.setdefault(key, {}).update(mapping)
        return len(mapping)

    async def zrevrange(self, key: str, start: int, end: int) -> list[str]:
        items = sorted(self.zsets.get(key, {}).items(), key=lambda kv: kv[1], reverse=True)
        sliced = items[start : end + 1 if end >= 0 else None]
        return [k for k, _ in sliced]

    async def hset(self, key: str, mapping: dict[str, Any]) -> int:
        self.hashes.setdefault(key, {}).update(mapping)
        return len(mapping)

    async def hgetall(self, key: str) -> dict[str, Any]:
        return dict(self.hashes.get(key, {}))

    async def expire(self, key: str, ttl: int) -> bool:
        return True

    def pipeline(self, transaction: bool = True) -> _FakePipeline:
        return _FakePipeline(self)

    async def delete(self, *keys: str) -> int:
        for k in keys:
            self.kv.pop(k, None)
            self.hashes.pop(k, None)
            self.zsets.pop(k, None)
        return len(keys)

    async def scan_iter(self, match: str = "*", count: int = 200):  # type: ignore[no-untyped-def]
        all_keys = list(set(self.kv) | set(self.hashes) | set(self.zsets))
        for k in all_keys:
            if fnmatch.fnmatch(k, match):
                yield k


class _DevEmbedder:
    dimension = 64

    async def embed_texts(self, texts):  # type: ignore[no-untyped-def]
        return [deterministic_dev_embedding(t, self.dimension) for t in texts]


def test_unified_circuit_breaker_and_aes_gcm_key_rotation() -> None:
    now = 100.0
    cb = CircuitBreaker(failure_threshold=2, cooldown_seconds=10.0, clock=lambda: now)
    assert cb.allow("llm") is True
    cb.record_failure("llm")
    cb.record_failure("llm")
    assert cb.state("llm") == "open"
    assert cb.allow("llm") is False
    now = 111.0
    assert cb.allow("llm") is True  # single half-open probe
    assert cb.allow("llm") is False  # concurrent blocked
    cb.record_success("llm")
    assert cb.state("llm") == "closed"

    c1 = KeyringAESGCM(active_kid="v1", keys={"v1": b"a" * 32})
    ct = c1.encrypt(b"secret-payload")
    c2 = KeyringAESGCM(active_kid="v2", keys={"v1": b"a" * 32, "v2": b"b" * 32})
    assert c2.decrypt(ct) == b"secret-payload"


@pytest.mark.asyncio
async def test_redis_checkpointer_jsonplus_and_study_pickle_hmac() -> None:
    fake = _FakeAsyncRedis()
    cfg = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    ckpt = {"v": 1, "id": "cp1", "ts": "2026-12-30T00:00:00Z", "channel_values": {"msg": "hi"}, "channel_versions": {}, "versions_seen": {}}

    # Safe production jsonplus mode
    cp_json = RedisCheckpointer(fake, hmac_secret="secret-a", serializer="jsonplus", strict=True)  # type: ignore[arg-type]
    await cp_json.aput(cfg, ckpt, {"source": "input", "step": 1, "parents": {}}, {})  # type: ignore[arg-type]
    got = await cp_json.aget_tuple(cfg)
    assert got is not None and got.checkpoint["channel_values"]["msg"] == "hi"

    # Tampered HMAC payload rejected (valid JSON envelope, modified signed payload)
    import json as _json

    raw_key = next(k for k in fake.kv if ":cp:" in k)
    outer = _json.loads(fake.kv[raw_key])
    inner_env = _json.loads(outer["checkpoint"])
    inner_env["p"] = inner_env["p"].replace("msgpack", "tampered") if "msgpack" in inner_env["p"] else inner_env["p"] + " "
    outer["checkpoint"] = _json.dumps(inner_env, separators=(",", ":"))
    fake.kv[raw_key] = _json.dumps(outer, separators=(",", ":"))
    with pytest.raises(ValueError, match="HMAC verification failed"):
        await cp_json.aget_tuple(cfg)

    # Study pickle_hmac mode works in dev and is forbidden in strict mode
    with pytest.raises(ValueError, match="strict"):
        RedisCheckpointer(fake, hmac_secret="secret-a", serializer="pickle_hmac", strict=True)  # type: ignore[arg-type]

    fake2 = _FakeAsyncRedis()
    cp_pickle = RedisCheckpointer(fake2, hmac_secret="secret-a", serializer="pickle_hmac", strict=False)  # type: ignore[arg-type]
    await cp_pickle.aput(cfg, ckpt, {"source": "input", "step": 1, "parents": {}}, {})  # type: ignore[arg-type]
    got2 = await cp_pickle.aget_tuple(cfg)
    assert got2 is not None and got2.checkpoint["channel_values"]["msg"] == "hi"


@pytest.mark.asyncio
async def test_rag_acl_includes_tenant_and_kg_and_rtbf() -> None:
    vectors = QdrantHybridStore(RAGConfig(enable_qdrant=False, qdrant_use_memory=True, enforce_rbac=True), embedding_dim=64)
    kg = NetworkXKnowledgeGraph()
    cache = RAGRetrievalCache()
    rag = RAGService(
        settings=Settings(environment="test"),
        chunker=LlamaIndexHierarchicalChunker(parent_size=256, child_size=64, overlap=8),
        vector_store=vectors,
        embeddings=_DevEmbedder(),
        reranker=CrossEncoderReranker(required=False),
        cache=cache,
        kg=kg,
    )
    count = await rag.ingest_text(
        text="Acme SecurityPolicy states all production deploys require Ed25519 approval.",
        source_key="security.md",
        tenant_id="acme",
        owner_id="doc-owner",
    )
    assert count >= 1

    # Alice has owner_id != tenant_id, MUST still read default tenant ACL document!
    alice_ctx = ExecutionContext(
        principal=Principal(subject="alice", tenant_id="acme"),
        request_id="r1",
        turn_id="t1",
        thread_id="th1",
    )
    hits, citations = await rag.retrieve("SecurityPolicy Ed25519", context=alice_ctx)
    assert len(hits) >= 1 and "security.md" in citations

    # Different tenant MUST see zero hits!
    other_ctx = ExecutionContext(
        principal=Principal(subject="mallory", tenant_id="evilcorp"),
        request_id="r2",
        turn_id="t2",
        thread_id="th2",
    )
    other_hits, _ = await rag.retrieve("SecurityPolicy Ed25519", context=other_ctx)
    assert other_hits == []

    # RTBF idempotency
    threads = InMemoryThreadRepository()
    await threads.get_or_register(thread_id="th1", tenant_id="acme", owner_id="alice")
    outbox = InMemoryOutboxRepository()
    await outbox.enqueue("hitl_resume", {"tenant_id": "acme", "owner_id": "alice"})

    class _MemLTM:
        def __init__(self) -> None:
            self.rows: list[MemoryEntry] = []

        async def save(self, entry: MemoryEntry) -> None:
            self.rows.append(entry)

        async def search(self, **kwargs: object) -> list[MemoryEntry]:
            return self.rows

        async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int:
            matches = [r for r in self.rows if r.tenant_id == tenant_id and r.owner_id == owner_id]
            if not dry_run:
                self.rows = [r for r in self.rows if r not in matches]
            return len(matches)

        async def prune_older_than(self, days: int) -> int:
            return 0

    rtbf = RTBFService(threads=threads, ltm=_MemLTM(), outbox=outbox, vectors=vectors, kg=kg, rag_cache=cache)
    r1 = await rtbf.purge(tenant_id="acme", owner_id="alice")
    assert r1.counts["threads"] == 1 and r1.counts["outbox_events"] == 1
    r2 = await rtbf.purge(tenant_id="acme", owner_id="alice")
    assert r2.counts["threads"] == 0 and r2.counts["outbox_events"] == 0


@pytest.mark.asyncio
async def test_budget_caches_audit_a2a_temporal_and_notifications() -> None:
    # BudgetGuard
    bg = BudgetGuard(BudgetPolicy(global_max_usd=1.0, per_model_max_usd={"fast-llm": (0.5, 3600)}))
    await bg.record_spend("fast-llm", 0.6)
    with pytest.raises(BudgetExceededError):
        await bg.check("fast-llm")

    # Prompt / Semantic / KV Prefix cache
    pc = MultiTierPromptCache(enabled=True)
    key = pc.make_key(alias="fast-llm", messages=[{"role": "user", "content": "hi"}], temperature=0.0, tenant_id="acme", owner_id="alice")
    await pc.set(key, "hello", temperature=0.0)
    assert await pc.get(key, temperature=0.0) == "hello"

    sc = SemanticCache(domain_thresholds={"legal": 0.99, "chat": 0.80})
    sc.store(tenant_id="acme", domain="chat", query_embedding=[1.0, 0.0], answer="cached")
    assert sc.lookup(tenant_id="acme", domain="chat", query_embedding=[0.95, 0.31]) == "cached"
    assert build_kv_prefix_headers(tenant_id="acme", agent_name="rag", enabled=True)["X-Prefix-Cache-Key"]

    # Audit HMAC chain tamper detection
    audit = InMemoryAuditLog(hmac_secret="audit-secret")
    await audit.record(tenant_id="acme", actor_id="alice", event_type="e1", payload={"k": 1})
    await audit.record(tenant_id="acme", actor_id="alice", event_type="e2", payload={"k": 2})
    assert (await audit.verify_chain(tenant_id="acme"))[0] is True
    audit._rows["acme"][0]["payload"] = {"k": 999}
    assert (await audit.verify_chain(tenant_id="acme"))[0] is False

    # A2A Ed25519 sign/verify once + replay + TaskStore owner_id isolation
    priv, pub = generate_ed25519_keypair_b64()
    env = A2AEnvelopeSigner(private_key_b64=priv, kid="k1").sign(
        tenant_id="acme", owner_id="alice", thread_id="th1", turn_id="t1", idempotency_key="ik1"
    )
    verifier = A2AEnvelopeVerifier(keyring_b64={"k1": pub})
    assert (await verifier.verify_once(env))["owner_id"] == "alice"
    with pytest.raises(Exception, match="replay"):
        await verifier.verify_once(env)

    ts = A2ATaskStore()
    await ts.put(task_id="task1", tenant_id="acme", owner_id="alice", payload={"ok": True})
    assert (await ts.get(task_id="task1", tenant_id="acme", owner_id="alice")) is not None
    with pytest.raises(AuthorizationError):
        await ts.get(task_id="task1", tenant_id="acme", owner_id="bob")

    # Temporal AES-GCM codec & workflow validation
    codec = RotatingAESGCMPayloadCodec(active_kid="t1", master_keys={"t1": "secret-temporal"})
    encoded = await codec.encode([Payload(data=b"hello-temporal")])
    assert encoded[0].data != b"hello-temporal"
    assert (await codec.decode(encoded))[0].data == b"hello-temporal"

    wf = AgentExecutionWorkflow()
    wf.append_step({"id": "s1", "agent": "chat"})
    with pytest.raises(ValueError, match="Duplicate"):
        wf.append_step({"id": "s1", "agent": "chat"})
    with pytest.raises(ValueError, match="allowlisted"):
        wf.append_step({"id": "s2", "agent": "root"})

    # NotificationService disabled mode returns False cleanly
    ns = NotificationService(NotificationConfig(enabled=False))
    assert await ns.emit(NotificationEvent("test", "info", "t", "s", "src")) is False
    await ns.aclose()


def test_http_app_health_and_rfc9457_errors() -> None:
    cfg = Settings(
        environment="test",
        auth=AuthConfig(require_auth=True, jwt_revocation_check=False),
    )
    container = build_container(cfg)
    app = create_app(cfg, container=container)
    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        r = client.post("/api/v1/chat/stream", json={"query": "hello"})
        assert r.status_code == 401
        assert r.headers["content-type"].startswith("application/problem+json")
        assert time.monotonic() > 0
