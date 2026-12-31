# Study Guide — AIAgent v2 (Full-Stack Production Reference)

Dự án được tổ chức theo **Hexagonal Architecture (Ports & Adapters)** với **1 Composition Root duy nhất** (`src/agentic/application/container.py`). Mỗi công nghệ nằm gọn trong đúng 1 adapter để bạn học sâu từng lớp mà không bị rối.

## Bản đồ 6 chủ đề học tập

| Chủ đề | Adapter chính trong `src/agentic/` | Stack công nghệ |
| --- | --- | --- |
| **1. Orchestration & HITL** | `orchestration/supervisor.py`, `orchestration/hitl_sm.py`, `infrastructure/security/approvals.py`, `infrastructure/persistence/outbox.py` | LangGraph, HITLStateMachine, Ed25519 capabilities, four-eyes, Transactional Outbox |
| **2. A2A & MCP + Sandbox** | `infrastructure/a2a/*`, `entrypoints/a2a/server.py`, `infrastructure/tools/*`, `entrypoints/mcp/*` | A2A SDK JSON-RPC/SSE vs InProcess, FastMCP v2, K8s gVisor (`ConfigMap`), Docker dev |
| **3. RAG & Knowledge Graph** | `infrastructure/rag/*`, `application/services.py` (`RAGService`) | LlamaIndex `HierarchicalNodeParser`, Qdrant dense+sparse RRF, BGE-M3 Reranker, Neo4j & NetworkX KG, L1/L2 Cache |
| **4. Memory & Durable Exec** | `infrastructure/persistence/*`, `infrastructure/redis/*`, `entrypoints/temporal/*` | `AsyncPostgresSaver`, `RedisCheckpointer` (`jsonplus` vs study `pickle_hmac`), Redis Streams (`XREADGROUP`/`XAUTOCLAIM`/DLQ), Temporal (`heartbeat_timeout`, `continue_as_new`, AES-GCM codec) |
| **5. LLM Serving & FinOps** | `infrastructure/llm/*`, `configs/litellm_config.yaml`, `deploy/serving/*` | vLLM, llama.cpp, LiteLLM SDK Router (`1.116.0`), Prompt/Semantic/KV Cache, BudgetGuard, Billing Ledger |
| **6. Safety, Obs, Evals & K8s** | `infrastructure/security/*`, `infrastructure/observability/*`, `infrastructure/notifications/*`, `evals/*`, `deploy/*` | Guardrails + semantic judge, HMAC Audit Chain, OTel/Langfuse/LangSmith/Prometheus/Grafana/Loki/Tempo, Slack/Telegram/Zalo, RAGAS/DeepEval/Promptfoo, K8s/Istio/ArgoCD/ESO/CNPG/Chaos Mesh |

## Lộ trình thực hành gợi ý

1. Đọc `domain/models.py` → `domain/config.py` → `ports/*.py` (hiểu hợp đồng trước khi xem triển khai).
2. Chạy `uv run --no-sync python scripts/check_architecture.py --strict-v2` để thấy cách DAG được cưỡng chế tự động.
3. Chạy `docker compose -f deploy/docker/docker-compose.dev.yml up -d` (profile cơ bản) rồi bật `--profile kg` để thử Neo4j.
4. So sánh `DB__REDIS_CHECKPOINT_SERIALIZER=jsonplus` vs `pickle_hmac` (dev-only!) trong `infrastructure/persistence/checkpointer_redis.py` để hiểu rủi ro deserialization & vai trò của HMAC-SHA256 trước `pickle.loads`.
5. So sánh `PROTOCOLS__A2A_MODE=inprocess` vs `remote` để thấy đánh đổi latency vs microservice isolation.
6. Xem `entrypoints/temporal/workflows.py` vs `infrastructure/redis/streams_queue.py` để hiểu khi nào dùng queue nhẹ (Redis Streams) vs workflow durable (Temporal).
7. Xem `deploy/k8s/`, `deploy/overlays/production-ha/`, `deploy/chaos/` để học Istio mTLS, ArgoCD GitOps, External Secrets Operator, CloudNativePG, pgBouncer và Chaos Mesh.
