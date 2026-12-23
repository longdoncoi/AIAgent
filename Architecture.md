# Architecture.md — Kiến Trúc Tham Chiếu Hệ Thống Agentic AI Doanh Nghiệp (Enterprise Reference Architecture)

> **Tài liệu đặc tả kiến trúc chính thức** của dự án `agentic-platform`.  
> Hệ thống Multi-Agent Doanh Nghiệp Phân Cấp: LangGraph Orchestrator · Sub-Agents A2A · MCP Tools · LlamaIndex RAG · LiteLLM / vLLM / llama.cpp · Caching đa tầng · Temporal · Kubernetes.  
> **Phiên bản**: `v2.0.0-PROD` · **Cập nhật**: 22/12/2026

---

## 0. Nguyên Tắc Thiết Kế Cốt Lõi (Architectural Invariants)

Hệ thống được xây dựng trên 8 nguyên tắc kỹ thuật bất biến:

1. **Phụ thuộc một chiều (Dependency Rule)**:
   Tầng trên chỉ gọi tầng dưới qua interface/protocol chuẩn hóa, tuyệt đối không import hay phụ thuộc ngược (`core/` là kernel độc lập, không import bất kỳ tầng nào khác).
2. **Local-First & Model Agnostic**:
   Ưu tiên triển khai tự chủ trên hạ tầng on-premise/self-hosted (vLLM cho GPU, llama.cpp cho CPU/edge, BGE embedding). Trừu tượng hóa hoàn toàn qua LiteLLM Gateway và `ModelCircuitBreaker`; việc thay đổi nhà cung cấp hoặc model backend được thực hiện qua cấu hình `configs/litellm_config.yaml`, tuyệt đối không sửa đổi mã nguồn nghiệp vụ của Agent.
3. **Dịch vụ phi trạng thái (Stateless Services & Externalized State)**:
   Mọi API pod và Sub-Agent pod đều hoàn toàn stateless để phục vụ việc scale ngang tự động. Toàn bộ trạng thái phiên làm việc (Active State, Execution DAG) do Supervisor quản lý và lưu trữ ngoại vi (Postgres Checkpointer, Redis, Qdrant Vector Store).
4. **Chuẩn hóa giao thức tại mọi ranh giới (Standard Protocols)**:
   - **Agent ↔ Agent**: Giao thức **Official A2A SDK (`a2a-sdk`) JSON-RPC 2.0** over HTTP/SSE (`DefaultRequestHandler`, `A2AStarletteApplication`, `AgentExecutor`, `RedisTaskStore`/`InMemoryTaskStore`, `A2ACardResolver`/`ClientFactory`) với `a2a.types.AgentCard` công bố tại `/.well-known/agent-card.json` & `/.well-known/agent.json` (kèm `/a2a/card`), chữ ký envelope Ed25519 và legacy `/a2a/tasks` compatibility.
   - **Agent ↔ Tool**: Giao thức **MCP (Model Context Protocol, `mcp>=2.0.0`)** với các `MCPServer` (`FastMCP`) chạy độc lập chế độ stateless Streamable-HTTP (`/mcp`, `stateless_http=True, json_response=True`, giữ compatibility fallback SSE có kiểm soát) trong sandbox cô lập.
   - **Agent ↔ Model**: Chuẩn **OpenAI-compatible HTTP API** qua **LiteLLM Proxy** (`configs/litellm_config.yaml`); mã nguồn Python dùng `langchain_openai.ChatOpenAI` (`src/agentic/llm/gateway.py`), `OpenAIEmbedding` và `AsyncOpenAI` trỏ tới `LITELLM_BASE_URL`, **không** dùng `litellm` Python SDK.
   - **Hệ thống ↔ Client**: Chuẩn **REST + Server-Sent Events (SSE)** hỗ trợ token streaming trực tiếp.
   - **Telemetry**: Chuẩn **OpenTelemetry (OTLP)** cho metrics/traces kết hợp LangSmith.
5. **Phòng vệ theo chiều sâu (Defense in Depth)**:
   Áp dụng kiểm soát an ninh đa tầng: Xác thực & Phân quyền ở Edge (JWT/RBAC) $\rightarrow$ Input Guard (PII, Prompt Injection, Obfuscation decoding) $\rightarrow$ Tool Guard (Allowlist, schema validation, HITL interrupt cho tác vụ rủi ro cao) $\rightarrow$ Output Guard (StreamGuard buffer lọc rò rỉ dữ liệu).
6. **Khả sát toàn diện theo mặc định (Observable by Default)**:
   Một `trace_id` duy nhất được lan truyền xuyên suốt từ API request $\rightarrow$ Orchestrator $\rightarrow$ Sub-Agent $\rightarrow$ Tool Call $\rightarrow$ RAG Ingestion $\rightarrow$ LLM generation, đồng bộ giữa OpenTelemetry, Jaeger và LangSmith.
7. **Đo lường & Kiểm định chất lượng định lượng (Evaluable & Quality Gates)**:
   Đánh giá tự động chất lượng sinh văn bản và điều phối trong CI/CD bằng **DeepEval** và **RAGAS framework** (Routing Accuracy, Groundedness, Faithfulness, Context Precision/Recall), chặn đứng mã nguồn nếu dưới ngưỡng cam kết.
8. **Khả năng chịu lỗi & Tự phục hồi (Fail-Safe & Circuit Breaking)**:
   Tích hợp timeout, retry lũy thừa, fallback tự động từ GPU (vLLM) sang CPU (llama.cpp) khi quá tải hoặc sự cố, Human-in-the-Loop (HITL) cho các thao tác rủi ro cao và durable execution qua Temporal workflows.

---

## 1. Kiến Trúc Phân Tầng (Layered Architecture)

```
 CLIENTS      Web UI · Mobile App · CLI · Slack · External Systems
    │
    ▼ HTTPS + Bearer JWT / OIDC
┌─ L1 INTERFACE & EDGE ───────────────────────────────────────────────────────────┐
│  FastAPI · SSE Streaming · AuthN (JWT) · AuthZ (RBAC) · Rate Limiting · CORS    │
│  Request-ID tracking · Prometheus Endpoint · Health & Readiness Probes          │
├─ L2 ORCHESTRATION (LangGraph Supervisor) ───────────────────────────────────────┤
│  Supervisor · Planner (DAG) · Dispatch (Fan-out) · ReAct · Reflection (Critique)│
│  State Checkpointing · HITL Interrupt & Resume · Retry Policy                   │
├─ L3 SUB-AGENTS (A2A Protocol) ──────────────────────────────────────────────────┤
│  ChatAgent (Port 9100)  ·  RAGAgent (Port 9101)  ·  CodingAgent (Port 9102)     │
├────────────────────┬─────────────────────────┬──────────────────────────────────┤
│ L4 TOOLS (MCP)     │ L5 KNOWLEDGE (RAG)      │ L6 MEMORY & PERSISTENCE          │
│ FastMCP Servers:   │ LlamaIndex Engine:      │ Short-Term (STM):                │
│ - code_exec (9001) │ - Hierarchical chunking │ - PostgresSaver (Connection      │
│ - repo_server(9002)│ - Hybrid (Dense + BM25) │   Pool tương thích PgBouncer)    │
│ - web_search (9003)│ - Neo4j Knowledge Graph │ - Distributed RedisSaver         │
│ Isolated Sandbox   │ - Cross-Encoder Rerank  │ Long-Term (LTM):                 │
│ Tool Allowlist     │ - Auto-merging Context  │ - Semantic / Episodic / Proc     │
├────────────────────┴─────────────────────────┴──────────────────────────────────┤
│ L7 MODEL GATEWAY & SERVING ─────────────────────────────────────────────────────┤
│ LiteLLM Gateway (Port 4000: Router, Quota, Budget, Failover)                    │
│ ├─ Primary GPU: vLLM Engine (8001 Qwen2.5-72B / Qwen3; 8002 Qwen2.5-Coder-32B)  │
│ └─ Fallback / CPU: llama.cpp (Port 8080: Chat / Port 8081: BGE Embeddings)      │
├─────────────────────────────────────────────────────────────────────────────────┤
│ L10 DURABLE PLATFORM & INFRASTRUCTURE ──────────────────────────────────────────┤
│ Kubernetes · ArgoCD · Temporal (Port 7233) · PostgreSQL · Qdrant · Redis        │
╞═════════════════════════════════════════════════════════════════════════════════╡
│ CROSS-CUTTING:                                                                  │
│ L8 SAFETY: Guardrails · PII Redaction · Tool Policy · StreamGuard Buffer        │
│ L9 OBSERVABILITY & QUALITY: OpenTelemetry · LangSmith · Prometheus · RAGAS      │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### Bảng Phân Nhiệm Các Tầng & Công Nghệ Cốt Lõi

| Tầng | Vai Trò & Trách Nhiệm | Công Nghệ Chủ Chốt | Thư Mục Mã Nguồn |
| :--- | :--- | :--- | :--- |
| **L1 Interface** | Cổng tiếp nhận duy nhất: AuthN/Z, Rate Limit, SSE Streaming, HITL Approvals | FastAPI, PyJWT, SlidingWindowRateLimiter, Pydantic v2 | `src/agentic/api/` |
| **L2 Orchestration** | Tổng chỉ huy: Phân rã bài toán, lập kế hoạch, ReAct loop, tự phản tỉnh, dừng chờ duyệt | LangGraph, Pydantic State | `src/agentic/orchestrator/` |
| **L3 Sub-Agents** | Các chuyên gia tác tử độc lập, giao tiếp qua **Official `a2a-sdk` JSON-RPC 2.0** (`A2AStarletteApplication`, `DefaultRequestHandler`, `A2AAgentExecutor`, `RedisTaskStore`/`InMemoryTaskStore`, `A2ACardResolver`/`ClientFactory`, kèm legacy `/a2a/tasks` compatibility) | Official `a2a-sdk` (Starlette JSON-RPC 2.0/SSE), LangGraph ReAct | `src/agentic/agents/`, `src/agentic/a2a/` |
| **L4 Tools (MCP)** | Thực thi công cụ chuyên biệt trong sandbox cách ly an toàn qua `MCPServer` (`mcp>=2.0.0`, Streamable-HTTP `/mcp` stateless; giữ compatibility SSE) | Official `mcp` v2 (`MCPServer` / `FastMCP`, `streamable_http_client` + `httpx2`), Docker/gVisor | `src/agentic/tools/` |
| **L5 Knowledge** | Truy xuất tri thức hybrid, Knowledge Graph triples và reranking; Neo4j là backend tùy chọn và mặc định tắt trong production hiện tại | LlamaIndex, Qdrant, NetworkX/BM25; Neo4j optional | `src/agentic/rag/` |
| **L6 Memory** | Quản lý bộ nhớ ngắn hạn (phiên) và bộ nhớ dài hạn (tri thức tích lũy) | PostgresSaver, RedisSaver, Alembic | `src/agentic/memory/` |
| **L7 Model Gateway** | Định tuyến mô hình nền tảng qua LiteLLM Proxy (OpenAI-compatible HTTP Gateway), quản lý quota và circuit breaker dự phòng (`ChatOpenAI`, không dùng LiteLLM SDK) | LiteLLM Proxy, `langchain-openai` (`ChatOpenAI`), vLLM (GPU), llama.cpp (CPU) | `src/agentic/llm/`, `deploy/serving/` |
| **L8 Safety** | Kiểm soát an toàn đầu vào, phân quyền tool và chống rò rỉ dữ liệu đầu ra | Regex PII, Policy Engine, StreamGuard | `src/agentic/safety/` |
| **L9 Observability** | Giám sát phân tán, theo dõi token, đo lường độ trễ và chấm điểm chất lượng | OpenTelemetry, LangSmith, Prometheus, RAGAS | `src/agentic/observability/`, `evals/` |
| **L10 Platform** | Điều phối workflow bền bỉ (durable), hạ tầng chứa và triển khai tự động | Temporal Server, K8s, Kustomize, ArgoCD | `src/agentic/workflows/`, `deploy/` |

---

## 2. Bản Đồ Yêu Cầu Kỹ Thuật → Giải Pháp & Vị Trí Mã Nguồn

| Yêu Cầu Kỹ Thuật | Giải Pháp Kiến Trúc | Tệp Mã Nguồn / Cấu Hình Chịu Trách Nhiệm |
| :--- | :--- | :--- |
| **Tự Chủ Mô Hình (Local-First)** | Cụm vLLM (GPU) kết hợp llama.cpp (CPU) chuẩn OpenAI-compatible; `ChatOpenAI` trỏ tới LiteLLM Proxy (không dùng LiteLLM SDK) | `configs/litellm_config.yaml`<br>`src/agentic/llm/gateway.py` |
| **Token Streaming Thời Gian Thực** | LLM Streaming $\rightarrow$ LangGraph state stream $\rightarrow$ FastAPI SSE (`/api/v1/chat/stream`) | `src/agentic/api/routes/chat.py`<br>`src/agentic/orchestrator/nodes/finalize.py` |
| **RAG: Phân Cấp & Auto-Merging** | `HierarchicalNodeParser` (parent 1024, child 256) + `AutoMergingRetriever` | `src/agentic/rag/ingestion.py`<br>`src/agentic/rag/retriever.py` |
| **RAG: Hybrid Search & KG Fusion** | Dense Vector (Qdrant) + BM25 Lexical + NetworkX Graph RRF + Cross-Encoder; Neo4j chỉ bật khi được cấu hình và kiểm định riêng | `src/agentic/rag/retriever.py`<br>`src/agentic/rag/kg.py`, `fusion.py`, `reranker.py` |
| **State Checkpointing & STM** | LangGraph `PostgresSaver` (Connection Pool PgBouncer) & `RedisSaver` bất đồng bộ | `src/agentic/memory/short_term.py`<br>`src/agentic/memory/redis_saver.py` |
| **Long-Term Memory (LTM)** | Lưu trữ phân tầng Semantic (Fact), Episodic (Lịch sử), Procedural (Kinh nghiệm) | `src/agentic/memory/long_term.py`<br>`src/agentic/memory/consolidation.py` |
| **Multi-Tier Caching** | Two-Tier L1 Memory + L2 Redis cho RAG Query và Prompt Completion; Prefix Cache GPU | `src/agentic/cache/rag_cache.py`<br>`src/agentic/cache/prompt_cache.py`, `kv_cache.py` |
| **Giám Sát Phân Tán (Tracing)** | OpenTelemetry SDK xuất OTLP kết hợp native LangSmith Tracing & feedback metrics | `src/agentic/observability/tracing.py`<br>`src/agentic/observability/langsmith_tracer.py` |
| **Kiểm Thử Chất Lượng (Eval Gate)** | DeepEval & RAGAS Framework đo lường Faithfulness, Relevance, Precision, Recall | `evals/deepeval_runner.py`<br>`evals/ragas_runner.py`, `evals/run_eval.py` |
| **Human-In-The-Loop (HITL)** | Tự động phát hiện tác vụ rủi ro cao, ngắt graph (`interrupt`), chờ duyệt qua `/approvals` | `src/agentic/orchestrator/nodes/hitl.py`<br>`src/agentic/api/routes/approvals.py` |
| **Phòng Vệ An Ninh (Guardrails)** | Lọc PII (CCCD, SĐT, Email), giải mã Obfuscation, chặn Prompt Injection, StreamGuard | `src/agentic/safety/guardrails.py`<br>`src/agentic/safety/policy.py` |

---

## 3. Cấu Trúc Thư Mục Toàn Repo (TreeView Toàn Diện)

```
agentic-platform/
├── pyproject.toml                 # Dependency lock, công cụ linting & testing
├── Makefile                       # make dev | test | eval | ingest | serve-*
├── .env.example                   # Biến môi trường mẫu cho hạ tầng và credentials
├── README.md                      # Hướng dẫn khởi động nhanh dự án
├── AGENTS.md                      # Đặc tả hệ thống Multi-Agent của nền tảng (Product Specs)
├── Architecture.md                # Tài liệu kiến trúc tham chiếu chuẩn của toàn hệ sinh thái
│
├── .context/                      # Ngữ cảnh & chỉ dẫn cốt lõi cho AI Coding Agent (agent-instructions.md)
├── .skills/                       # Kho kịch bản thực thi tác vụ (Procedural Runbooks)
├── .memory/                       # Hệ thống bộ nhớ ngữ cảnh bền vững (Agent Persistent Memory)
├── .workflows/                    # Quy trình thao tác chuẩn (SOPs), Đặc tả & Đánh giá PRR
│   ├── specifications/            # 6 đặc tả domain (Spec, Protocols, Memory, Safety, Evals...)
│   └── reviews/                   # PRR Dashboard (REVIEW.md) & 18 tệp kiểm định chuyên biệt
│
├── configs/                       # Cấu hình độc lập ngoài mã nguồn
│   ├── litellm_config.yaml        # Danh mục model, routing, alias, fallbacks, budget
│   ├── policies.yaml              # Phân loại mức độ rủi ro công cụ, HITL policy, timeout
│   ├── eval_thresholds.yaml       # Ngưỡng chặn CI/CD (Faithfulness, Relevance, Precision)
│   └── prompts/                   # Hệ thống prompt được quản lý phiên bản
│       ├── supervisor.md          # Prompt chỉ huy điều phối
│       ├── planner.md             # Prompt phân rã bài toán
│       ├── reflector.md           # Prompt phản tỉnh & tự sửa sai
│       ├── chat_agent.md          # Prompt giao tiếp ngữ cảnh
│       ├── rag_agent.md           # Prompt trả lời căn cứ tài liệu
│       └── coding_agent.md        # Prompt lập trình & gỡ lỗi
│
├── src/agentic/
│   ├── runtime_entrypoint.py      # Entrypoint runtime chung cho API/worker/agent/MCP
│   │
│   ├── core/                      # Kernel dùng chung, KHÔNG phụ thuộc tầng khác
│   │   ├── architecture_contract.py # Ràng buộc phụ thuộc phân tầng kiến trúc
│   │   ├── citations.py           # Chuẩn hóa & bảo toàn khối [CITATIONS]
│   │   ├── config.py              # Pydantic Settings quản lý biến môi trường
│   │   ├── context.py             # Request-ID & correlation ContextVar
│   │   ├── crypto.py              # Tiện ích ký/băm mật mã dùng chung
│   │   ├── deadline.py            # Run deadline & lease-lost cancellation helper
│   │   ├── errors.py              # Hệ thống mã lỗi: AgentError, GuardrailViolation...
│   │   ├── execution_context.py   # ToolExecutionContext & ContextVar phân quyền
│   │   ├── lexical.py             # Tokenizer/chuẩn hóa từ vựng dùng chung
│   │   ├── providers.py           # Hook đăng ký provider xuyên tầng tránh cycle
│   │   ├── qdrant.py              # Quản lý sync/async Qdrant client pool
│   │   ├── redaction.py           # Tiện ích redact PII & credentials dùng chung
│   │   ├── redis.py               # Client pool & key scan helper cho Redis
│   │   ├── retry_budget.py        # Ngân sách retry theo request
│   │   ├── schemas.py             # DTO chuẩn: ChatRequest, Decision, Step...
│   │   └── tool_approval.py       # Digest & helper kiểm định tool-call approval
│   │
│   ├── api/                       # L1 Interface
│   │   ├── chat_runner.py         # Điều phối chạy chat/SSE tách biệt route HTTP
│   │   ├── deps.py                # Dependency injection: Auth JWT/JWKS, graph state
│   │   ├── main.py                # FastAPI lifecycle, middleware, CORS, routers
│   │   ├── middleware.py          # Prometheus metrics, Request-ID, rate limit, IP tracking
│   │   ├── queue.py               # ChatExecutionQueue điều phối tải & slot Redis
│   │   ├── queue_jobs.py          # Vòng đời claim/renew/pop/ack job bất đồng bộ
│   │   ├── queue_scripts.py       # Lua scripts nguyên tử cho hàng đợi Redis
│   │   ├── queue_types.py         # Kiểu dữ liệu & ngoại lệ dùng chung cho queue
│   │   ├── queue_worker.py        # ChatAsyncWorkerPool xử lý job & HITL resume
│   │   ├── worker_main.py         # Entrypoint pod worker độc lập (SERVICE_ROLE=worker)
│   │   └── routes/
│   │       ├── admin.py           # Endpoint quản trị, RTBF purge & retention
│   │       ├── approvals.py       # Endpoint tiếp nhận quyết định duyệt HITL
│   │       ├── chat.py            # Endpoint chat non-streaming & SSE token streaming
│   │       ├── chat_jobs.py       # Endpoint truy vấn trạng thái job & queue stats
│   │       └── health.py          # Liveness, readiness, health check endpoints
│   │
│   ├── orchestrator/              # L2 Supervisor (LangGraph Engine)
│   │   ├── state.py               # AgentState, Plan, Step schema và reducer
│   │   ├── graph.py               # Lắp ráp StateGraph điều phối tổng & fast-path
│   │   ├── hitl_state_machine.py  # Máy trạng thái HITL & chuyển pha duyệt
│   │   └── nodes/
│   │       ├── planner.py         # Lập DAG kế hoạch bước thực thi
│   │       ├── dispatch.py        # Điều phối song song (Fan-out) và tuần tự
│   │       ├── hitl.py            # Ngắt đồ thị (interrupt) khi rủi ro cao
│   │       ├── reflector.py       # Kiểm định chất lượng phản hồi, tự sửa lỗi
│   │       └── finalize.py        # Tổng hợp kết quả và chuẩn bị stream đầu ra
│   │
│   ├── agents/                    # L3 Chuyên gia Sub-agents
│   │   ├── base.py                # Vòng lặp ReAct chuẩn (`build_react_graph`)
│   │   ├── chat/                  # ChatAgent: graph.py & server.py (Port 9100)
│   │   ├── rag/                   # RAGAgent: graph.py & server.py (Port 9101)
│   │   └── coding/                # CodingAgent: graph.py & server.py (Port 9102)
│   │
│   ├── a2a/                       # Giao thức Official A2A SDK (`a2a-sdk` JSON-RPC 2.0)
│   │   ├── _idempotency.py        # Scope & gia hạn khóa idempotency Redis
│   │   ├── cards.py               # `a2a.types.AgentCard` / `AgentSkill` & discovery routes
│   │   ├── client.py              # A2A JSON-RPC 2.0 client (HTTP pooling) + SDK interop
│   │   ├── executor.py            # `A2AAgentExecutor` & luồng thực thi JSON-RPC/SSE
│   │   ├── executor_helpers.py    # DTO, S2S auth middleware & builder ngữ cảnh an toàn
│   │   ├── identity.py            # Ký & xác thực envelope Ed25519 (`_identity`)
│   │   ├── messages.py            # Tiện ích nhận diện/chuẩn hóa tool-call message
│   │   ├── server.py              # Wiring HTTP `A2AStarletteApplication` & legacy compat
│   │   ├── sse.py                 # Helper truyền phát SSE cho tác tử A2A
│   │   ├── task_store.py          # `RedisTaskStore` cô lập theo tenant
│   │   └── tenant.py              # Helper kiểm soát ranh giới tenant A2A
│   │
│   ├── tools/                     # L4 Official `mcp` v2 (`MCPServer` / `FastMCP`) Tools
│   │   ├── mcp_client.py          # Client Streamable-HTTP (`httpx2`) + compatibility SSE fallback, Allowlist
│   │   └── servers/
│   │       ├── code_exec_server.py # MCP Port 9001: Chạy Python/Bash trong sandbox
│   │       ├── repo_server.py      # MCP Port 9002: Thao tác tệp, symbol, git diff
│   │       ├── security.py         # Auth S2S, tenant binding & host allowlist MCP
│   │       └── web_search_server.py# MCP Port 9003: Tìm kiếm thông tin ngoài web
│   │
│   ├── rag/                       # L5 LlamaIndex + Knowledge Graph
│   │   ├── docstore.py            # Docstore rebuildable mirror & RTBF purge helper
│   │   ├── embedding.py           # Cấu hình embedding provider & cache kiểm tra
│   │   ├── fusion.py              # Thuật toán Reciprocal Rank Fusion (RRF)
│   │   ├── ingest_persist.py      # Ghi nhận manifest & persist index cục bộ/Qdrant
│   │   ├── ingestion.py           # Ingest tài liệu, Hierarchical Node Parsing
│   │   ├── kg.py                  # Quản lý Knowledge Graph Neo4j / NetworkX
│   │   ├── local_store.py         # Đọc/ghi storage context local an toàn
│   │   ├── metrics.py             # Prometheus metrics cho truy xuất RAG
│   │   ├── reranker.py            # Cross-Encoder (BAAI/bge-reranker-v2-m3, đa ngữ)
│   │   ├── retriever.py           # Hybrid search: Qdrant Dense + BM25 Lexical
│   │   ├── security_metadata.py   # Gắn & kiểm định metadata ACL/tenant cho node
│   │   └── tools.py               # search_policy() bất đồng bộ cho RAGAgent
│   │
│   ├── memory/                    # L6 Quản lý Trạng Thái & Bộ Nhớ
│   │   ├── approval_store.py      # Lưu trữ bền vững yêu cầu duyệt HITL pending
│   │   ├── checkpoint_codec.py    # Mã hóa & xác thực HMAC cho checkpoint
│   │   ├── checkpoint_maintenance.py # Dọn dẹp retention & kiểm tra bảng checkpoint
│   │   ├── consolidation.py       # Đúc kết kinh nghiệm sau mỗi phiên làm việc
│   │   ├── data_lifecycle.py      # Quy trình xóa RTBF xuyên suốt các store
│   │   ├── long_term.py           # Bộ nhớ Semantic, Episodic, Procedural
│   │   ├── migrations.py          # Khởi tạo và kiểm tra schema database (Alembic)
│   │   ├── redis_blob_mixin.py    # Lưu/hydrate/prune hash blob của `RedisSaver`
│   │   ├── redis_clients.py       # Kết nối sync/async Redis cho checkpointer
│   │   ├── redis_keys.py          # Chuẩn hóa khóa Redis & escape glob
│   │   ├── redis_saver.py         # Distributed Redis Checkpointer với HMAC-SHA256
│   │   ├── rtbf_keys.py           # Enumerate khóa checkpoint phục vụ RTBF
│   │   ├── short_term.py          # PostgresSaver (PgBouncer pool), context trimming
│   │   └── thread_registry.py     # Quản lý sở hữu thread & lease chống xung đột
│   │
│   ├── cache/                     # Hệ Thống Bộ Đệm Đa Tầng (Multi-Tier Caching)
│   │   ├── kv_cache.py            # Tối ưu hóa GPU KV-Cache & Prefix Caching
│   │   ├── locking.py             # Khóa phân tán/cục bộ tránh thundering herd
│   │   ├── prompt_cache.py        # Two-Tier L1 Memory + L2 Redis Exact Completion Cache
│   │   ├── rag_cache.py           # Two-Tier L1 Memory + L2 Redis Semantic Query Cache
│   │   ├── rag_cache_support.py   # Kiểm định quantifier, scope & redaction cho RAG cache
│   │   ├── rag_cache_utils.py     # Hàm băm, chuẩn hóa khóa & tính toán vector cache
│   │   ├── rag_invalidation.py    # Poller/event log invalidation liên pod
│   │   ├── rag_redis_backend.py   # Backend Redis L2 cho RAG cache
│   │   └── semantic_index.py      # Chỉ mục tương đồng ngữ nghĩa L1 cho cache
│   │
│   ├── llm/                       # L7 Model Gateway Client (OpenAI-compatible HTTP API, không dùng LiteLLM SDK)
│   │   ├── cost_metering.py       # Tính toán cost/allocation tag cho telemetry & FinOps
│   │   └── gateway.py             # get_llm(): ChatOpenAI cache + LiteLLM Proxy + Circuit Breaker
│   │
│   ├── safety/                    # L8 An Ninh & Phòng Vệ
│   │   ├── approvals.py           # Ký/kiểm định Ed25519 grant duyệt tool-call 2 pha
│   │   ├── audit.py               # Nhật ký audit hash-chained bất biến
│   │   ├── guardrails.py          # Quét PII, Obfuscation, Prompt Injection, Crisis Support, StreamGuard
│   │   └── policy.py              # Thẩm định quyền gọi tool và đánh giá risk level
│   │
│   ├── observability/             # L9 Giám Sát Phân Tán
│   │   ├── billing_ledger.py      # Ledger chi phí batch ghi Postgres (Alembic-managed)
│   │   ├── langsmith_tracer.py    # LangSmith tracing, dataset sync, runtime feedback
│   │   ├── logging.py             # Structured JSON logging & correlation fields
│   │   ├── metrics.py             # Prometheus metrics: token, latency, hitl count
│   │   ├── metrics_auth.py        # Xác thực scrape endpoint `/metrics`
│   │   └── tracing.py             # OpenTelemetry TracerProvider & OTLP exporter
│   │
│   └── workflows/                 # L10 Durable Workflows (Temporal)
│       ├── agent_workflow.py      # Workflow điều phối các tác vụ kéo dài
│       ├── client.py              # Helper khởi tạo Temporal client
│       ├── payload_codec.py       # Mã hóa/giải mã payload Temporal an toàn
│       ├── rag_workflow.py        # Workflow Ingestion đồng bộ dữ liệu nền
│       └── worker.py              # Background worker lắng nghe hàng đợi Temporal
│
├── evals/                         # L9 Đánh Giá Định Lượng & Quality Gate
│   ├── datasets/                  # golden_v1.jsonl (100), rag_qa.jsonl (50), red_teaming.jsonl (60)
│   ├── evaluators.py              # LLM-as-a-judge: Routing, Groundedness, Faithfulness
│   ├── deepeval_runner.py         # Suite đo lường chất lượng DeepEval
│   ├── ragas_runner.py            # Bộ kiểm thử 4 chỉ số chuyên sâu RAGAS framework
│   ├── red_teaming_runner.py      # Đánh giá phòng vệ Jailbreak/Injection/Toxicity (60 ca)
│   ├── release_gate.py            # Cổng chất lượng release nghiêm ngặt (cấm proxy/heuristic)
│   └── run_eval.py                # Script chạy `--mode smoke` hoặc `--mode release` trong CI/CD
│
├── migrations/                    # Quản lý tiến hóa cơ sở dữ liệu (Alembic)
│   ├── versions/                  # Các file migration phiên bản (001..005_rag_audit_query_indexes.py)
│   ├── env.py                     # Cấu hình môi trường kết nối Alembic (ưu tiên POSTGRES_MIGRATION_URI)
│   └── script.py.mako             # Template sinh mã migration tự động
├── alembic.ini                    # Cấu hình kết nối cơ sở dữ liệu cho Alembic
│
├── data/                          # Dữ liệu phục vụ kiểm thử và RAG
│   ├── raw/                       # Tài liệu gốc (và `tenants/<id>/` cho tài liệu cô lập từng tenant)
│   └── index/                     # Index lưu trữ cục bộ (Qdrant local / docstore cache)
│
├── docs/                          # Tài liệu vận hành & SLO
│   ├── slos.md                    # Mục tiêu SLO, TTFT và tải benchmark staging
│   └── runbooks/                  # gpu_failure.md, rollback.md
│
├── tests/                         # Hệ thống kiểm thử tự động
│   ├── unit/                      # Kiểm thử đơn vị: guardrails, caching, core, state
│   ├── integration/               # Kiểm thử tích hợp: A2A agents, orchestrator, MCP tools
│   ├── e2e/                       # Kiểm thử luồng toàn vẹn: REST chat, SSE, luồng duyệt HITL
│   └── load/locustfile.py         # Kiểm thử tải đồng thời cao (Stress & Concurrency)
│
├── scripts/                       # ingest.py, load_test_1000_sessions.py, run_chaos_drill.py, seed_eval.py, migrate_db.py, verify_audit_chain.py
├── deploy/                        # Triển khai hạ tầng Production
│   ├── docker/                    # Dockerfile.api, Dockerfile.agent, Dockerfile.mcp, compose
│   ├── serving/                   # vllm.sh, llamacpp-chat.sh (--jinja), llamacpp-embed.sh (--embedding)
│   ├── k8s/                       # Kustomize base (API/Agents/MCP, serving, datastores, Ingress, NetworkPolicy, Sync Waves)
│   ├── overlays/production/       # Production patches + KEDA vLLM schedule 1..4 replicas
│   ├── monitoring/alerts.yaml     # Canonical Prometheus rules, gồm GPUOOMAlert
│   └── otel/otel-collector.yaml   # Cấu hình pipeline OTLP Collector
└── .github/workflows/ci.yml       # CI/CD: lint/test/eval → secret/CVE scan → SBOM/provenance → signed images
```

---

## 4. Luồng Xử Lý Yêu Cầu End-to-End & Token Streaming SSE

Quy trình xử lý một yêu cầu hội thoại hoàn chỉnh qua 12 bước có kiểm soát chặt chẽ:

```
[Client] ──► (1. POST /api/v1/chat/stream) ──► [L1 FastAPI Edge]
                                                    │
                                     (2. JWT / RBAC / Rate Limit)
                                                    │
                                                    ▼
                                            [L8 Input Guard]
                                       (3. PII, Injection check)
                                                    │ (Hợp lệ)
                                                    ▼
                                           [L2 LangGraph State]
                                      (4. Load Checkpoint & STM)
                                                    │
                                                    ▼
                                            [L2 Planner Node]
                                       (5. Phân rã DAG các bước)
                                                    │
                                                    ▼
                                           [L2 Dispatch Node]
                                  (6. Gửi lệnh qua A2A Protocol)
                                                    │
                                                    ▼
                                           [L3 Sub-Agent ReAct]
                                  (7. Suy luận & Chọn MCP Tools)
                                                    │
                          ┌─────────────────────────┴─────────────────────────┐
                          ▼                                                   ▼
                [Thao tác rủi ro cao]                               [Thao tác rủi ro thấp]
             (8a. Kích hoạt L2 HITL)                             (8b. Gọi MCP Server / RAG)
                 `interrupt()`                                                │
             Chờ duyệt tại /api/v1/approvals                                  ▼
                          │                                           [L2 Reflector Node]
                          └─────────────────► (Tiếp tục) ─────────► (9. Phản tỉnh & Critique)
                                                                              │ (Đạt chuẩn)
                                                                              ▼
                                                                     [L8 Output Guard]
                                                                (10. StreamGuard Buffer)
                                                                              │
                                                                              ▼
                                                                     [L1 SSE Streaming]
                                                               (11. Đẩy Token về Client)
                                                                              │
                                                                              ▼
                                                                    [L6 Memory & L9 OTel]
                                                               (12. Ghi Checkpoint & LTM)
```

### Chi Tiết 12 Bước Vận Hành

1. **Tiếp nhận yêu cầu (Client Request)**:
   Client gửi request tới `POST /api/v1/chat/stream` kèm header `Authorization: Bearer <JWT>` (mang `sub`, `tenant_id`, `roles`), body `{thread_id, message}`.
2. **Kiểm soát tại Edge (L1 Edge & Security)**:
   FastAPI middleware gán `X-Request-ID`, kiểm tra IP allowlist/rate limit, xác thực chữ ký JWT, kiểm tra phạm vi quyền (scope `chat:invoke`). Thread ID được namespace bằng HMAC-SHA256 dạng `thread:<digest>` gắn với `(tenant_id, user_id, thread_id)` chống truy cập chéo và tránh rò PII trong khóa Redis/Postgres.
3. **Phòng vệ đầu vào (L8 Input Guard)**:
   Quét phát hiện PII (số CCCD, số thẻ, số điện thoại), giải mã chuỗi mã hóa che giấu (Base64/Hex/Unicode homoglyphs), phát hiện dấu hiệu Prompt Injection / Jailbreak. Vi phạm lập tức trả mã lỗi 400 kèm câu từ chối chuẩn, không chuyển vào Graph.
4. **Khôi phục trạng thái & Reset theo lượt (L2 State Restoration)**:
   Supervisor nạp checkpoint từ PostgresSaver / RedisSaver dựa trên `thread_id`. Khi sang lượt hội thoại mới (`last_turn_human_message_id` thay đổi hoặc qua `build_turn_input()`), Planner và API tự động reset toàn bộ trạng thái riêng của lượt trước (`reflection_count`, `reflection_notes`, `degraded`, `approved_tool_call_digests`, `pending_tool_approval`), tránh lặp phản tỉnh hoặc bỏ qua Reflector từ lượt 3. Đồng thời đọc LTM (Semantic Profile) để đưa ngữ cảnh người dùng vào prompt.
5. **Lập kế hoạch phân rã (L2 Planner)**:
   Planner node phân tích yêu cầu thành danh sách bước (`Plan` gồm các `Step`). `_apply_risk_policy` chỉ leo thang `risk_level: high` theo từ khóa trên các agent có khả năng đột biến (`coding` hoặc tool gated) nhằm tránh approval fatigue ở các câu hỏi `chat`/`rag`. Các step độc lập được cấu hình để thực thi song song (`fan-out`).
6. **Điều phối qua chuẩn A2A (L2 Dispatch)**:
   Supervisor gửi thông điệp qua **Official `a2a-sdk` JSON-RPC 2.0** (`A2AClient` / `ClientFactory` gọi `POST http://localhost:910x/a2a` với `SendStreamingMessageRequest` `message/stream` hoặc `SendMessageRequest` `message/send`, discovery `A2ACardResolver` tại `/.well-known/agent-card.json` & `/.well-known/agent.json`, kèm header `X-Internal-Service-Token`, `X-Idempotency-Key`, W3C `traceparent` và envelope Ed25519 `_identity`; server giữ thêm legacy `/a2a/tasks` compatibility). Khóa `idempotency_key` băm theo `(step.id, step.agent, tenant_id, owner_id, thread_id, turn_id, step_fingerprint)` và được scope phía server qua `RedisTaskStore`/Redis idempotency để không bao giờ chia sẻ kết quả A2A chéo tenant hoặc chéo user.
7. **Vòng lặp ReAct tại Sub-Agent (L3 Sub-Agent)**:
   Sub-Agent thực hiện vòng lặp Suy luận - Hành động (ReAct) qua `build_react_graph()` (`ToolNode` giữ nguyên `ToolCallApprovalRequired`, `PermissionError`, `GuardrailViolation`, `GraphInterrupt` không bị nuốt thành `ToolMessage`), gọi tool qua MCP Client (`mcp_client.py` sử dụng `mcp>=2.0.0` `streamable_http_client` + `httpx2` trên `/mcp`, giữ compatibility `sse_client` khi cấu hình `/sse` hoặc `MCP_TRANSPORT=sse`).
8. **Thẩm định an toàn công cụ & HITL (L8 Tool Guard & L2 HITL)**:
   - *Công cụ rủi ro thấp* (tra cứu tri thức, đọc file tạm): Thực thi tức thì trên MCP Server hoặc RAG pipeline (Hybrid Dense + BM25 + KG Auto-merge + Cross-encoder rerank).
   - *Công cụ rủi ro cao* (sửa file nguồn `repo_write_file`, thực thi Python `code_exec_python`, thực thi lệnh bash hệ thống `code_exec_bash`, xóa dữ liệu, hay tool chưa khai báo theo cơ chế default-deny): Gán `risk_level: high` theo từng tool cụ thể, kích hoạt node `hitl.py` hoặc phê duyệt 2 pha ở mức tool-call (`pending_tool_approval` với `tool_name` và `tool_arguments` cụ thể) rồi gọi `interrupt()` (chống rò gauge `HITL_PENDING_APPROVALS` khi node replay). Graph tạm dừng, lưu checkpoint vào Postgres (`AsyncConnectionPool` + `AsyncPostgresSaver`), phát sự kiện `hitl_required` qua SSE và chờ phê duyệt qua endpoint `/api/v1/approvals` (kiểm tra khớp `tenant_id` và four-eyes ở `staging`/`production`, hỗ trợ xoay vòng khóa `kid`).
9. **Nhánh nhanh hội thoại & Tự phản tỉnh (L2 Fast-Path / Reflector)**:
   - Nếu chỉ có 1 bước `chat` `risk_level: low` và bật `enable_chat_fast_path=True`, graph đi thẳng tới `fast_finalize` (bỏ qua Reflector và LLM synthesis dư thừa để đạt SLO độ trễ tại `docs/slos.md`).
   - Các trường hợp khác đi qua Node Reflector đối chiếu câu trả lời từ Sub-Agent với yêu cầu gốc và tài liệu ngữ cảnh:
     - *Nếu đạt*: Chuyển sang bước tổng hợp (`finalize.py`).
     - *Nếu chưa đạt/ảo giác*: Tăng `reflection_count`, ghi chú phản tỉnh (`reflection_notes`) và yêu cầu Sub-Agent chạy lại với chỉ dẫn khắc phục.
10. **Lọc dữ liệu đầu ra (L8 Output Guard - StreamGuard Buffer)**:
    Sử dụng kỹ thuật cửa sổ trượt (Sliding Window Hold Buffer) với kích thước `stream_hold_chars` (mặc định 48 ký tự). Giữ lại đoạn đệm cuối để các chuỗi PII (kể cả số điện thoại VN có khoảng trắng, API key chạy trước phone) không bị chia tách giữa các chunk token trước khi đẩy ra ngoài.
11. **Truyền luồng sự kiện (L1 SSE Streaming)**:
    FastAPI đẩy trực tiếp các Server-Sent Events về Client theo chuẩn: `start` (bắt đầu lượt), `queued` (vị trí chờ khi bật hàng đợi), `plan` (kế hoạch phân rã), `step_progress` (node đang xử lý), `step_complete` (bước hoàn tất), `token` (văn bản sinh), `safety_flag` (cảnh báo an toàn đầu ra), `hitl_required` (yêu cầu phê duyệt), `final` (câu trả lời cuối) và `error` (lỗi luồng).
12. **Ghi nhận trạng thái, Audit Chain & Đo lường (Post-Execution)**:
    Sau khi chuỗi streaming hoàn tất:
    - Trạng thái được ghi vào PostgreSQL Checkpointer (`checkpoint_hmac_secret` hỗ trợ xoay vòng via `checkpoint_hmac_previous_secrets`).
    - Nhật ký audit hash-chained có thể kiểm chứng tính toàn vẹn qua `scripts/verify_audit_chain.py`.
    - Consolidation node trích xuất sự kiện quan trọng ghi vào Long-Term Memory; spans phân tán và metrics (`agent_model_proxy_fallback_total`, `HITL_PENDING_APPROVALS`) được đẩy về Jaeger, LangSmith và Prometheus.

---

## 5. Phục Vụ Mô Hình (Model Serving), Circuit Breaker & Runbook Sự Cố GPU

### 5.1. Kiến Trúc Model Gateway

Hệ thống sử dụng kiến trúc định tuyến hai lớp:

1. **Lớp Gateway Ngoài (LiteLLM Proxy - Port 4000, OpenAI-compatible HTTP Gateway)**:
   Client (`src/agentic/llm/gateway.py`) khởi tạo `langchain_openai.ChatOpenAI` (`_PromptCachedChatOpenAI`) trỏ `base_url` tới endpoint OpenAI-compatible của LiteLLM Proxy (`/v1`) — **không** import hay dùng `litellm` Python SDK. Proxy phân giải alias (`reasoning-llm`, `fast-llm`, `coding-llm`, `guardrail-llm`) sang endpoint cụ thể với thuật toán cân bằng tải `least-busy` và cấu hình retry tự động. `guardrail-llm` có ngân sách riêng để semantic judge không tranh quota với chat ở đỉnh tải. Khi LiteLLM Proxy tự fallback phía server sang model dự phòng (`llama-chat-backup` / `llama-server`), `TokenMetricsCallbackHandler` tự phát hiện tên model trả về để tăng `agent_model_proxy_fallback_total`, kích hoạt alert `ModelCircuitBreakerTripped` và cập nhật bộ ngắt mạch cục bộ.
2. **Lớp Bảo Vệ Cục Bộ (ModelCircuitBreaker tại `src/agentic/llm/gateway.py`)**:
   Theo dõi tỷ lệ lỗi kết nối. Nếu cụm GPU gặp sự cố liên tiếp 3 lần (`failure_threshold = 3`), Circuit Breaker tự động chuyển trạng thái `OPEN` và bẻ hướng toàn bộ traffic sang cụm CPU qua LiteLLM alias dự phòng (`llama-chat-backup` trỏ tới `llama.cpp` port 8080) trong thời gian chờ phục hồi (recovery window).

### 5.2. Runbook Xử Lý Sự Cố Cụm Phục Vụ Mô Hình (GPU Failure Runbook)

> **Mục tiêu**: Khôi phục năng lực phục vụ của cụm GPU trong thời gian dưới 5 phút, bảo đảm hệ thống luôn duy trì khả năng phản hồi tối thiểu trên CPU mà không gây gián đoạn phiên người dùng.

```
                  ┌──────────────────────────────┐
                  │ Sự cố: vLLM GPU sập / OOM    │
                  └──────────────┬───────────────┘
                                 │
                                 ▼
           ┌────────────────────────────────────────────┐
           │ Bước 1: Circuit Breaker Tự Động Failover   │
           │ - LiteLLM / ModelCircuitBreaker chuyển OPEN│
           │ - Toàn bộ traffic chuyển sang llama.cpp    │
           │ - Hệ thống tiếp tục chạy ở chế độ dự phòng│
           └─────────────────────┬──────────────────────┘
                                 │
                                 ▼
           ┌────────────────────────────────────────────┐
           │ Bước 2: Kiểm Tra Trạng Thái & Logs Cụm GPU │
           │ - Kiểm tra NVIDIA driver & VRAM            │
           │ - Đọc log tiến trình vLLM container        │
           └─────────────────────┬──────────────────────┘
                                 │
                                 ▼
           ┌────────────────────────────────────────────┐
           │ Bước 3: Khởi Động Lại vLLM Service         │
           │ - Dọn dẹp Zombie processes / GPU memory    │
           │ - Restart container / pod vLLM             │
           └─────────────────────┬──────────────────────┘
                                 │
                                 ▼
           ┌────────────────────────────────────────────┐
           │ Bước 4: Kiểm Chứng Health Check & Phục Hồi │
           │ - curl -f http://localhost:8001/health     │
           │ - Circuit Breaker tự reset về CLOSED       │
           └────────────────────────────────────────────┘
```

#### Quy Trình Thao Tác Chi Tiết Khi Có Báo Động (Alert P1)

##### Bước 1: Xác Nhận Cơ Chế Failover Hoạt Động Bình Thường

Kiểm tra log của API Server để xác nhận `ModelCircuitBreaker` đã kích hoạt chế độ dự phòng:

```bash
# Xem log phát hiện lỗi model
docker logs agentic-api --tail 100 | grep -E "Circuit breaker active|Falling back"
# Hoặc kiểm tra trạng thái HTTP trả về từ llama.cpp (Port 8080)
curl -s http://localhost:8080/v1/models | grep "llama-server"
```

*Kết quả kỳ vọng*: Request của người dùng vẫn được đáp ứng bình thường qua CPU model (tốc độ có thể chậm hơn nhưng không sinh mã lỗi 500).

##### Bước 2: Kiểm Tra Tình Trạng GPU & Nguyên Nhân Sập

Truy cập GPU Worker Node để kiểm tra lỗi phần cứng hoặc Out-Of-Memory (OOM):

```bash
# Kiểm tra tình trạng GPU và tiến trình chiếm dụng VRAM
nvidia-smi
# Kiểm tra log sự cố của container vLLM
docker logs agentic-vllm --tail 200 | grep -E "CUDA out of memory|Error|Exception"
```

##### Bước 3: Khởi Động Lại Dịch Vụ vLLM

Thực hiện dọn dẹp bộ nhớ và restart container vLLM:

```bash
# Trong môi trường Docker Compose
docker compose -f deploy/infra/docker-compose.stack.yml restart vllm

# Hoặc trong môi trường Kubernetes
kubectl rollout restart deployment/vllm -n agentic-platform
```

##### Bước 4: Kiểm Chứng & Phục Hồi Traffic

Thực hiện kiểm tra cổng sẵn sàng (Readiness Probe) trước khi tiếp nhận lưu lượng chính thức:

```bash
# Kiểm tra endpoint vLLM trả về mã HTTP 200
curl -i http://localhost:8001/v1/models

# Kiểm tra probe định tuyến qua LiteLLM
curl -i http://localhost:4000/health
```

Khi vLLM phản hồi thành công, `ModelCircuitBreaker` sẽ tự động chuyển từ trạng thái `HALF_OPEN` về `CLOSED`, đưa lưu lượng suy luận chính thức quay trở lại cụm GPU.

---

## 6. Kiến Trúc Bộ Đệm Toàn Diện (Multi-Tier Caching)

Hệ thống triển khai 3 tầng cache đồng bộ nhằm giảm tải truy vấn và tối ưu thời gian phản hồi:

1. **RAG Semantic & Query Cache (`src/agentic/cache/rag_cache.py`, `src/agentic/core/redaction.py`)**:
   - Kiến trúc Two-Tier: Tier 1 (L1) In-Memory LRU cục bộ trong từng pod và Tier 2 (L2) Distributed Redis Cache dùng chung toàn cluster (`redis-cache` + `redis-state` invalidation counter).
   - Tự động lazy-resolve embedding neural qua `_active_embed_fn()` khi `configure_embedding_model()` chạy sau import; chặn khớp mờ bằng vector trigram ở `staging`/`production` hoặc khi `require_embedding_service=True`; đối chiếu `_quantifier_tokens` (số, ngày, phiên bản) chống cache hit nhầm ngữ cảnh số liệu; hỗ trợ chia sẻ cache an toàn theo `tenant_id`/`department`/`user_roles` (hạ về `private_scope` nếu node chỉ cấp quyền theo `owner_id`) và redact PII đồng nhất L1/L2 mà vẫn bảo toàn nguyên vẹn khối `[CITATIONS]...[/CITATIONS]`.
   - TTL mặc định 3600 giây; tự động giải phóng vùng nhớ theo chính sách LRU khi đạt ngưỡng giới hạn.
2. **Prompt & Completion Cache (`src/agentic/cache/prompt_cache.py`)**:
   - Kiến trúc Two-Tier: Tier 1 Memory kết hợp Tier 2 Distributed Redis.
   - Lưu trữ kết quả hoàn thành của các câu hỏi tất định (temperature $\le$ 0.7) dựa trên chuỗi tuần tự hóa (`SHA256(alias + temp + messages)`).
   - Áp dụng cho các call `invoke`/`ainvoke` trả về trọn vẹn một câu trả lời (ví dụ bước tổng hợp finalize). Các vòng ReAct có tool/structured output (planner, reflector, guardrail) truyền thêm invocation kwargs và **bỏ qua** cache để không replay tool-call hoặc JSON schema; streaming đi qua `_stream`/`_astream` nên cũng không dùng cache completion.
3. **KV-Cache & Prefix Caching Optimizer (`src/agentic/cache/kv_cache.py`)**:
   - Tối ưu hóa bộ nhớ Key-Value của GPU trên vLLM / llama.cpp (Automatic Prefix Caching - APC).
   - **Quy tắc bất biến**: Ghim `SystemMessage` tĩnh lên đầu index 0 (không chứa tham số động như timestamp, UUID).
   - Tự động gắn header `X-Cache-Control: ephemeral` và `anthropic-beta: prompt-caching` (khi dùng backend Anthropic qua LiteLLM proxy).

---

## 7. Danh Mục Tiến Trình & Bản Đồ Cổng Mạng (Port Allocation Map)

Hệ thống phân định ranh giới mạng nghiêm ngặt theo bảng cổng sau:

| Tiến Trình / Dịch Vụ | Cổng (Port) | Giao Thức | Vai Trò & Chức Năng |
| :--- | :---: | :---: | :--- |
| **API Server (L1 Interface)** | `8000` | HTTP / SSE | Cổng giao tiếp chính cho Web Client, mobile app, SSE streaming |
| **A2A ChatAgent** | `9100` | A2A JSON-RPC 2.0 (HTTP/SSE) | Service tác tử đàm thoại ngữ cảnh thông thường (`A2AStarletteApplication`) |
| **A2A RAGAgent** | `9101` | A2A JSON-RPC 2.0 (HTTP/SSE) | Service tác tử tra cứu cơ sở tri thức nội bộ (`A2AStarletteApplication`) |
| **A2A CodingAgent** | `9102` | A2A JSON-RPC 2.0 (HTTP/SSE) | Service tác tử lập trình, sinh mã và kiểm thử (`A2AStarletteApplication`) |
| **MCP Code Exec Server** | `9001` | FastMCP / Streamable-HTTP (`/mcp`, stateless) | Sandbox cách ly thực thi mã nguồn Python/Bash (cắt stdout/stderr $\le 32\text{ KiB}$) |
| **MCP Repo Server** | `9002` | FastMCP / Streamable-HTTP (`/mcp`, stateless) | Thao tác git, duyệt cây thư mục, đọc symbol (chặn `data/index`, `data/raw`) |
| **MCP Web Search Server** | `9003` | FastMCP / Streamable-HTTP (`/mcp`, stateless) | Tìm kiếm thông tin mở rộng ngoài Internet (`WEB_SEARCH_API_URL`) |
| **LiteLLM Gateway** | `4000` | OpenAI-compatible HTTP Proxy | Bộ định tuyến model, quản lý hạn ngạch, circuit breaker (client dùng `ChatOpenAI`, không dùng LiteLLM SDK) |
| **vLLM Inference Engine** | `8001` / `8002` | OpenAI API | Cụm GPU phục vụ Qwen2.5-72B-Instruct / Qwen3 và Qwen2.5-Coder-32B-Instruct qua LiteLLM Proxy |
| **llama-server (Chat)** | `8080` | OpenAI API | Cụm CPU phục vụ chat dự phòng và tác vụ edge |
| **llama-server (Embed)** | `8081` | OpenAI API | Cụm CPU sinh vector embedding (`BAAI/bge-m3`) |
| **PostgreSQL Database** | `5432` | TCP | `AsyncConnectionPool` checkpoint store, LTM (`pg_advisory_xact_lock` + hash-chained `audit_logs` với `chain_seq` bất biến) |
| **Qdrant Vector DB** | `6333` | HTTP / gRPC | Vector database lưu trữ dense index cho RAG (cô lập theo `tenant_id` từ JWT, backup qua `agentic-qdrant-backup` trên PVC `agentic-qdrant-backups`) |
| **Redis Cache (`REDIS_URL`) & State (`REDIS_STATE_URL`)** | `6379` | TCP | Tách `redis-cache` (`allkeys-lru`: L2 cache, rate limit, RAG docstore mirror, invalidation event log) và `redis-state` (`noeviction`: `RedisSaver`, pending approvals, nonces, thread ownership, JTI revocation) |
| **Neo4j Graph Database (optional, production default: disabled)** | `7474` / `7687` | HTTP / Bolt | Backend KG tùy chọn; production hiện dùng đường NetworkX/Qdrant đã kiểm định |
| **Temporal Server & Worker Probes** | `7233` / `9105` | gRPC / HTTP | Engine điều phối workflow dài hạn (Worker expose `/healthz` & `/readyz` trên `:9105`) |

## Runtime contract updates (2026-12)

- Strict RAG startup warms the neural reranker before readiness; the durable
  ingestion manifest and lock use `redis-state`, while the rebuildable
  docstore mirror uses the evictable `redis-cache` instance. Ingestion applies
  tenant/file-path Qdrant deletion filters and provenance-aware KG source
  removal.
- A2A execution uses tenant/owner/thread/turn-scoped idempotency with a shared
  lock; approval call grants bind the approved argument digest and consume a
  deterministic one-shot execution tuple. HITL approvals are persisted and
  production resumes are queued to workers rather than executed by HTTP.
  The main dispatch path uses the SDK message types over pooled HTTP JSON-RPC;
  `A2AClient.fetch_agent_card()` / `create_sdk_client()` remain the explicit
  SDK discovery/interop helpers for integrations and conformance tests.
- `RedisSaver` stores each `(channel, version)` blob once in a per-thread hash
  and only inlines versions changed by the current checkpoint, so durable
  checkpoint payloads no longer grow ~O(n²) with thread length. Production
  deployments set `USE_POSTGRES_CHECKPOINT=true` as the primary checkpointer.
- All mutable runtime data resolves through `Settings.data_root`; prompt and
  RAG cache invalidation is tenant/owner scoped, prior step output is fenced as
  untrusted evidence, and Temporal visibility attributes are typed and
  registered per namespace as documented in the Temporal runbook.
- `agent_cost_allocation_total` remains cardinality-bounded for dashboards;
  `agent_cost_billing_total` carries the verified client/department identity
  for chargeback, because hashed buckets cannot attribute cost to a client.
- Migration `005_rag_audit_query_indexes.py` adds the LTM trigram/tsvector/JSONB
  indexes, checkpoint owner expression indexes, and the audit scope/chain
  expression index used by hot-path queries.
- The semantic guardrail judge uses the dedicated `guardrail-llm` alias with
  its own LiteLLM budget, an optional fallback alias, and a bounded circuit
  breaker. `ENABLE_GUARDRAILS=false` skips both the regex and semantic judges
  without constructing an LLM client.
- Sample RAG data is controlled by `ALLOW_SAMPLE_RAG_DATA`; the Settings
  validator defaults it to true only for non-strict profiles, so staging and
  production never seed a synthetic corpus based on the environment name.
- The distributed queue's Lua scripts live in `api/queue_scripts.py` and its
  claim/renew/pop/ack lifecycle in `api/queue_jobs.py`; the rebuildable
  docstore mirror helpers live in `rag/docstore.py`, and the checkpointer's
  blob-hash/hydration helpers in `memory/redis_blob_mixin.py`. Original modules
  re-export the public names so callers and tests keep one import path.
- Load evidence is produced by `scripts/load_test_1000_sessions.py`
  (`local-concurrency` in-process or `deployed-slo` over HTTP). Chaos coverage
  includes Redis loss (fail-closed rate limiter / local cache degradation),
  slow-LLM timeout + circuit failover, and worker-crash visibility reclaim, in
  addition to the Chaos Mesh pod-kill/partition drill.
