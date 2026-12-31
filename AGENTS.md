# AIAgent v2

- Check `git status --short`. Questions/reviews are read-only. Search with scoped `rg -n`.
- Strict Hexagonal DAG: `domain` ← `ports` ← `{orchestration, infrastructure}` ← `application` (`container.py` sole composition root) ← `entrypoints`. Verify with `uv run --no-sync python scripts/check_architecture.py --strict-v2`.
- Python 3.12, Pydantic v2 nested `BaseSettings`, async I/O (`asyncio.to_thread` for blocking work). No global service locator (`providers.py` removed).
- Keep all study & production stacks cleanly behind ports: `a2a-sdk`, FastMCP v2 + gVisor (`ConfigMap`, no etcd Secret), LlamaIndex + Qdrant hybrid + BGE-M3 + Neo4j/NetworkX KG, `AsyncPostgresSaver` + `RedisCheckpointer` (`jsonplus` default; `pickle_hmac` dev/study ONLY, blocked in strict envs), Redis Streams (`XREADGROUP`/`XAUTOCLAIM`/DLQ) + Temporal (`heartbeat_timeout`, `continue_as_new`, AES-256-GCM codec), `litellm==1.116.0` (no `1.82.7`/`1.82.8`/`1.107.0`, `LITELLM_LOCAL_MODEL_COST_MAP=True`, `telemetry=False`), Prompt/Semantic/KV Cache, BudgetGuard, Ed25519 HITL + Outbox, HMAC Audit Chain, OTel/Langfuse/LangSmith/Prometheus/Grafana/Loki/Tempo, Slack/Telegram/Zalo, RAGAS/DeepEval/Promptfoo, K8s/Istio/ArgoCD/ESO/CNPG/Chaos Mesh.
- Staging/production fail closed on auth/RBAC/rate limits, `auto_run_migrations=false`, `prepare_threshold=None`, `redis-state` (`noeviction`) separate from `redis-cache` (`allkeys-lru`), `OTEL_HIDE_LLM_IO=true`.
- Commands: `uv run --no-sync python scripts/check_architecture.py --strict-v2`, `uv run --no-sync ruff check src/ migrations/ scripts/check_architecture.py tests/v2/`, `uv run --no-sync mypy src/`, `uv run --no-sync pytest tests/v2/ -q --no-cov`.
- Never fake `eval-release` or `release-board.json`. Check `git diff --check` before handoff.
