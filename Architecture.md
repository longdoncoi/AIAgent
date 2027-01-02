# Architecture.md — AIAgent v2 (Full-Stack Hexagonal Reference)

Chi tiết lộ trình học theo từng công nghệ nằm ở [docs/study/README.md](docs/study/README.md).
Kiểm tra phân tầng bắt buộc (gồm cả nested imports): `uv run --no-sync python scripts/check_architecture.py --strict-v2`.

## Sáu lớp kiến trúc (Strict DAG)

| Lớp | Vai trò | Quy tắc phụ thuộc |
| --- | --- | --- |
| `src/agentic/domain/` | Model Pydantic v2, `Settings` lồng nhau theo `ROLE_CAPABILITIES`, `ExecutionContext`, `DomainError` (RFC 9457), `citations`. | Chỉ stdlib + Pydantic (0 I/O, 0 framework). |
| `src/agentic/ports/` | Hợp đồng `typing.Protocol` cho Agents, LLM, RAG/KG, Storage, Queue/Workflows, Tools/Sandbox/Crypto, Observability. | Chỉ import `domain/`. |
| `src/agentic/orchestration/` | LangGraph Supervisor (`planner → hitl_gate → dispatch → reflector → finalize`), `HITLStateMachine` duy nhất, 3 thin ReAct agents. | Chỉ import `domain/`, `ports/`. |
| `src/agentic/infrastructure/` | Adapter cụ thể: `resilience`, `crypto`, `a2a`, `llm`, `persistence`, `redis`, `rag`, `security`, `tools`, `observability`, `notifications`. | Chỉ import `domain/`, `ports/`. |
| `src/agentic/application/` | `AppContainer` (`container.py` — Composition Root duy nhất), `runtime.py`, 5 services (`chat`, `approval`, `rag`, `admin`, `rtbf`). | Services chỉ import `domain/`, `ports/`, `orchestration/`. |
| `src/agentic/entrypoints/` | `http/` (FastAPI + SSE + RFC 9457), `worker/` (Redis Streams + Outbox relay), `temporal/`, `a2a/`, `mcp/`, `cli/`, `launcher.py`. | Giao diện runtime mỏng. |

## Luồng xử lý chính

1. **HTTP/SSE:** Request đi qua `CORS` → `request_context_and_rate_limit` (cached proxy CIDR, JWT verify 1 lần, async Redis Lua) → `guardrails.check_input()` (regex + semantic judge, không skip khi gặp crisis/Vietnamese) → lỗi trước stream trả **RFC 9457 HTTP 400/401/403/409/422/429/503**.
2. **Streaming thật:** `AdmissionBulkhead` lấy slot *trước* thread lease → `ChatService` gọi supervisor → `InProcessAgentRunner` hoặc `A2ARemoteAgentRunner` stream token live qua `StreamingOutputGuard` (luôn kiểm tra critical/crisis pattern, phát toàn bộ `safety_flag`).
3. **HITL & Outbox:** `ApprovalService` giữ thread lease trước khi đọc checkpoint → kiểm tra `four-eyes`, `step_fingerprint`, `args_digest`, ký **Ed25519** → ghi `outbox_events` + `Redis Streams` **trước** khi ghi **HMAC-SHA256 chained `audit_logs`** → worker chỉ `XACK` sau khi thực thi bền vững.
4. **RAG & KG:** `LlamaIndexHierarchicalChunker` (UUIDv5 + ACL non-widening) → `QdrantHybridStore` (dense + sparse BM25 RRF, luôn gồm `tenant_id` trong `acl_principals`) → `Neo4j` hoặc `NetworkX` KG → `CrossEncoderReranker` (`BAAI/bge-reranker-v2-m3`) → `RAGRetrievalCache` (generation counter trên `redis-state`).
5. **Memory & Durable Exec:** `AsyncPostgresSaver` (`prepare_threshold=None`) là mặc định prod; `RedisCheckpointer` hỗ trợ `jsonplus` (mặc định) và `pickle_hmac` (dev/study ONLY, bị chặn ở strict env); **Temporal** thực thi multi-step + CDC với `heartbeat_timeout`, `continue_as_new()`, `RotatingAESGCMPayloadCodec`.
6. **Observability & FinOps:** Mọi trace/log/metric đi qua OTel OTLP gRPC → Collector fan-out sang Tempo/Loki/Prometheus/Langfuse/LangSmith (`OTEL_HIDE_LLM_IO=true`). `BudgetGuard` thực thi `max_budget`/`budget_duration` từ `configs/litellm_config.yaml`. Prometheus gắn `bound_label()` cho `client_id`.
7. **Alerting & Evals:** `NotificationService` dùng Redis Streams gửi Slack/Telegram/Zalo (Bot & OA v3) với chung `CircuitBreaker`. Evals dùng RAGAS/DeepEval/Promptfoo.
8. **Database:** Schema sạch tại `migrations/versions/001_baseline_schema.py` (thuần SQLAlchemy, 0 import `src.agentic.*`, có `threads` & `outbox_events`, không trùng index).
