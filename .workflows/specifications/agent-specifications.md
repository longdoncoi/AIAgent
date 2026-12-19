# agent-specifications.md — L2 Supervisor & L3 Sub-Agents

Root: [AGENTS.md](../../AGENTS.md) · Architecture: [Architecture.md](../../Architecture.md)

## 1. L2 Supervisor (`src/agentic/orchestrator/`)
- **Prompts**: Runtime loads `configs/prompts/planner.md` (`planner.py`) and `{chat,rag,coding}_agent.md`; `supervisor.md` & `reflector.md` are reference templates.
- **State (`state.py`)**: `Plan(goal, steps: list[Step])`, `Step(id, description, agent: Literal["chat","rag","coding"], input_query, status, output, risk_level, depends_on)`; `AgentState` tracks `messages` (`add_messages`), `plan`, `current_step_index`, `reflection_notes`, `reflection_count` (`MAX_REFLECTION_ATTEMPTS=2`), `degraded`, `degraded_reason`, `requires_approval`, `pending_approval_step_id`, `approval_granted`, `approved_step_ids`, `approved_step_fingerprints`, `pending_tool_approval`, `approved_tool_call_digests`, `final_answer`, `last_turn_human_message_id`, `thread_id`, `metadata`.
- **Graph Flow (`graph.py`)**:
  1. `build_turn_input` + `planner`: Assigns unique `turn_id` and resets turn-scoped fields (`plan`, `reflection_notes`, `reflection_count`, `degraded`, `degraded_reason`, `approved_tool_call_digests`, `pending_tool_approval`, `last_turn_human_message_id`). `_apply_risk_policy` only escalates risk keywords on mutating/tool-gated agents (`coding`) to avoid approval fatigue on `chat`/`rag`.
  2. `hitl`: Checks plan risk / `requires_approval` / `pending_tool_approval`; calls `interrupt()` with exact `tool_name` + `tool_arguments`; tracks `HITL_PENDING_APPROVALS` via `_PENDING_APPROVAL_KEYS` (no double-count on node replay); resumes via `/api/v1/approvals` (matching `tenant_id` + four-eyes in `staging`/`production`).
  3. `dispatch`: Fans out ready `Step`s via `a2a-sdk` JSON-RPC 2.0 (`call_agent_stream` -> `POST /a2a` `message/stream`) or Temporal (`AgentExecutionWorkflow` when `use_temporal_dispatch`, ID includes `reflection_count` + nonce; signals `submit_approval`/`pause`/`resume`/`cancel_execution`, updates `approve_and_continue`/`append_step`, queries `get_status`/`get_results`/`get_pending_approval`). Propagates JWT `tenant_id`, tenant/owner/thread/turn/fp-scoped `idempotency_key`, and Ed25519 capability (`approved_args_digests`). `ToolCallApprovalRequired` (or Temporal non-retryable `ApplicationError`) deterministically aggregates by `step_id` back to `hitl`. Admin control plane: `/api/v1/admin/workflows/{id}/{status,signal,update}`.
  4. `fast_finalize` / `reflector`: If `enable_chat_fast_path=True` and plan is 1 low-risk `chat` step (`reflection_count==0`, not `degraded`), routes directly to `fast_finalize_node`. Otherwise `reflector` checks groundedness/quality (fail-closed if judge errors) -> `finalize` or increment `reflection_count` & retry/re-plan.
  5. `finalize`: Synthesizes answer with structured citations and streams SSE to L1 API.

## 2. L3 Sub-Agents (All use `a2a-sdk` JSON-RPC 2.0)
Common endpoints (`create_a2a_server` in `src/agentic/a2a/executor.py`, `RedisTaskStore`/`InMemoryTaskStore`): `POST /a2a` & `/` (`message/send`, `message/stream`, `tasks/get`, `tasks/cancel`), discovery `/.well-known/agent-card.json`, `/.well-known/agent.json`, `/a2a/card`, legacy `/a2a/tasks{,/stream}` compat.

- **ChatAgent** (`src/agentic/agents/chat/`, `:9100`, `fast-llm`): `name="chat_agent"`, skills `["general_chit_chat", "text_summarization", "query_disambiguation"]`, ReAct loop via `build_react_graph()`, read-only (`web_search` only).
- **RAGAgent** (`src/agentic/agents/rag/`, `:9101`, `reasoning-llm`): `name="rag_agent"`, skills `["enterprise_knowledge_search", "policy_lookup", "grounded_qa"]`. LlamaIndex (`src/agentic/rag/`):
  - `ingestion.py`: Hierarchical chunking (parent 1024, child 256). `data/raw/tenants/<tenant_id>/...` tags `tenant_id`, UUIDv5 node ID, dedup hash; root docs default `"public"` (`rag_include_public_corpus=False` default).
  - `retriever.py` + `reranker.py`: Hybrid BM25 + dense (Qdrant/FAISS) via RRF, Auto-merging parent retrieval, Cross-Encoder (`BAAI/bge-reranker-base`).
  - `tools.py`: `search_policy` pins `tenant_id` (from JWT, never `owner_id`), `user_roles`, `department` from verified execution context; RBAC fail-closed in `staging`/`production`.
  - Bootstrap/CDC: `agentic-rag-bootstrap` (`HF_HOME=/opt/hf-cache`, `HF_HUB_OFFLINE=1`); incremental `ingest_single_document` / `delete_source` (prunes stale leaves from `docstore.json`) + `POST /api/v1/admin/rag/cdc`.
- **CodingAgent** (`src/agentic/agents/coding/`, `:9102`, `coding-llm`): `name="coding_agent"`, skills `["code_generation", "code_review", "sandbox_execution", "git_repo_inspection"]`. Binds `code_exec_server` (`:9001`) + `repo_server` (`:9002`). `_ReactToolErrorMiddleware` preserves `ToolCallApprovalRequired`/`PermissionError`/`GuardrailViolation`/`GraphInterrupt` for 2-phase HITL on `repo_write_file`, `code_exec_python`, `code_exec_bash`.

## 3. Related PRR Reviews

## 4. Runtime ownership and resume contracts (2026-12)

- Pending HITL records are durable, tenant-scoped records. Production approval
  HTTP handlers authorize and enqueue a resume job; the queue worker owns the
  checkpoint lease and graph continuation. Thread reads are owner/tenant
  scoped, and approval grants bind the exact approved call digest.
- RAG ingestion uses the mounted `Settings.data_root`; shared Redis manifest and
  docstore state plus a distributed lock make CDC writes safe across worker
  replicas. Qdrant and knowledge-graph deletion preserve tenant/source
  provenance.
- A2A retries first consult the scoped shared idempotency result and lock;
  replaying only the key without a completed result never bypasses nonce
  consumption.
- [REVIEW_ARCHITECTURE & PROTOCOLS.md](../reviews/REVIEW_ARCHITECTURE%20&%20PROTOCOLS.md)
- [REVIEW_SECURITY, GUARDRAILS & HITL.md](../reviews/REVIEW_SECURITY,%20GUARDRAILS%20&%20HITL.md)
- [REVIEW_QUALITY GATES - DEEPEVAL & RAGAS.md](../reviews/REVIEW_QUALITY%20GATES%20-%20DEEPEVAL%20&%20RAGAS.md)
