# protocols-networking.md — A2A, MCP, Ports & Caching

Root: [AGENTS.md](../../AGENTS.md) · Architecture: [Architecture.md](../../Architecture.md)

## 1. A2A Protocol (`src/agentic/a2a/`)
- Official `a2a-sdk` JSON-RPC 2.0 (`A2AAgentExecutor`, `DefaultRequestHandler`, `RedisTaskStore`/`InMemoryTaskStore`, `A2AStarletteApplication`, `A2ACardResolver`, `ClientFactory`).
- Endpoints: `POST /a2a` & `/` (`message/send`, `message/stream`, `tasks/get`, `tasks/cancel`); discovery `/.well-known/agent-card.json`, `/.well-known/agent.json`, `/a2a/card`; legacy `A2ATaskRequest` compat on `/a2a/tasks{,/stream}`.
- Wire metadata: `step_id`, `caller`, `target_agent`, `tenant_id`, `owner_id`, `thread_id`, `turn_id`, `idempotency_key` (`sha256(step_id:agent:tenant:owner:thread:turn:fp)` -> `agentic:a2a:idem:*` on `redis-state`), `_identity` (`issued_at`, `kid`, Ed25519 `signature`). Exact resumed `approved_tool_call` data is independently bound by `approved_tool_call_digest` in the signed HITL grant.
- Streaming retry (`call_agent_stream`): retries only before first SSE frame; honors `allow_local_agent_fallback`.
- S2S auth: validates primary + rotated `s2s_accepted_tokens`; propagates JWT `tenant_id` end-to-end.

## 2. MCP Protocol (`src/agentic/tools/`)
- Production mandates stateless Streamable-HTTP (`MCP_TRANSPORT=streamable-http`, `/mcp`, `stateless_http=True, json_response=True`, K8s `sessionAffinity: ClientIP` + `preStop`). Documented `sse` compat retained for `/sse` or explicit `MCP_TRANSPORT=sse`. Local tool fallback allowed only in dev/test.
- Every network MCP call carries `X-Internal-Service-Token` and `X-Internal-Service-Name`, is checked against the configured MCP caller allowlist, enforces `configs/policies.yaml` allowlists (default-deny for undeclared tools), `get_tool_timeout`, and invocation-boundary HITL grant (`X-Approval-Grant`). Kubernetes Istio `PeerAuthentication` supplies strict mTLS.
- Servers (`MCPServer` from `mcp>=2.0.0`, full `@mcp.tool/@mcp.resource/@mcp.prompt`):
  - `code_exec_server.py` (`:9001`): 32 KiB stdout/stderr cap; resources `sandbox://environment/capabilities`, `sandbox://policies/prohibited-patterns`; prompts `debug_execution_failure`, `write_unit_test`.
  - `repo_server.py` (`:9002`): blocks `data/index`, `data/raw`, `.context`, `.env*` (except `.env.example`), guards regex ReDoS; resources `repo://workspace/tree`, `repo://files/{+file_path}`, `repo://config/policies`; prompts `code_review`, `bug_triage`.
  - `web_search_server.py` (`:9003`): configurable `WEB_SEARCH_API_URL`; resource `websearch://provider/status`; prompts `research_synthesis`, `fact_check_claim`.
- `mcp_client.py`: `streamable_http_client` + `httpx2.AsyncClient` pool, preserves prior valid policy on YAML hot-reload errors.

## 3. Model Gateway & Kustomize Base
- **LLM Proxy**: `llm/gateway.py` (`ChatOpenAI` / `_PromptCachedChatOpenAI`), `rag/embedding.py` (`OpenAIEmbedding`), `evals/ragas_runner.py` (`AsyncOpenAI`) -> LiteLLM HTTP Proxy (`LITELLM_BASE_URL`, `:4000`, `configs/litellm_config.yaml`). Never install/import `litellm` SDK.
- **Self-sufficient K8s base** (`deploy/k8s/kustomization.yaml`): includes `serving.yaml` (`vllm`, `embedding`, `litellm`) and `datastores.yaml` (`postgres`, `redis-cache`, `redis-state`, `qdrant`, `temporal`).

## 4. Ports
| Service | Port | Protocol |
| :--- | :---: | :--- |
| API Server (L1) | `8000` | HTTP / SSE |
| MCP `code_exec` / `repo` / `web_search` | `9001` / `9002` / `9003` | MCP Streamable-HTTP (`/mcp`) |
| A2A `chat` / `rag` / `coding` | `9100` / `9101` / `9102` | A2A JSON-RPC 2.0 |
| LiteLLM Proxy / vLLM | `4000` / `8001` | OpenAI HTTP API |
| llama-server Chat / Embed | `8080` / `8081` | OpenAI HTTP API |
| Postgres / Qdrant / Temporal / Worker Health | `5432` / `6333` / `7233` / `9105` | TCP / HTTP+gRPC / gRPC / HTTP |

## 5. Multi-Tier Caching & Concurrency (`src/agentic/cache/`)
- **RAG Cache (`rag_cache.py`, `redaction.py`)**: L1 LRU + L2 Redis (`redis-cache`, invalidation gen on `redis-state`). Lazy `_active_embed_fn()`; blocks trigram fuzzy matching in `staging`/`production` or `require_embedding_service=True`; checks `_quantifier_tokens` (numbers/dates/versions); shares cache within `tenant_id`/`department`/`user_roles` (downgrades to `private_scope` on `owner_id`-only docs); redacts PII in L1 & L2 while preserving `[CITATIONS]...[/CITATIONS]`. Default TTL `3600s`, bounded by `cache_max_entries`.
- **Prompt Cache (`prompt_cache.py`)**: L1 + L2 Redis for `temperature <= 0.7` (`SHA256(alias + temp + messages)`). Used by full-response `invoke`/`ainvoke` calls only; tool/structured-output iterations pass invocation kwargs and bypass it, and token streaming bypasses completion caching.
- **KV / Prefix Cache (`kv_cache.py`)**: Keep static `SystemMessage` at index 0 (dynamic data in `HumanMessage`); sets `X-Cache-Control: ephemeral` & `anthropic-beta: prompt-caching`.
- **Networking**: Singleton `httpx.AsyncClient` pool (`max_keepalive_connections=50, max_connections=200, keepalive_expiry=30.0`, graceful `aclose()`); explicit `allowed_origins` (no `*` with `allow_credentials=true` in prod); offload CPU RAG via `asyncio.to_thread()`.

## 6. Related PRR Reviews
- [REVIEW_ARCHITECTURE & PROTOCOLS.md](../reviews/REVIEW_ARCHITECTURE%20&%20PROTOCOLS.md) · [REVIEW_MULTI-TIER CACHING SUBSYSTEM.md](../reviews/REVIEW_MULTI-TIER%20CACHING%20SUBSYSTEM.md) · [REVIEW_MODEL GATEWAY & INFERENCE.md](../reviews/REVIEW_MODEL%20GATEWAY%20&%20INFERENCE.md) · [REVIEW_KUBERNETES & SRE.md](../reviews/REVIEW_KUBERNETES%20&%20SRE.md)
