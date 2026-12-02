# techStack.md — Stack & Port Map

## Stack
- **Runtime**: Python 3.12+, `uv`, FastAPI + Uvicorn (L1), LangGraph >= 1.0 (L2), `a2a-sdk` JSON-RPC 2.0 (L3), `mcp>=2.0.0` `MCPServer` (L4), LlamaIndex + Qdrant + `BAAI/bge-reranker-base` (L5), `AsyncPostgresSaver` + HMAC `RedisSaver` + Alembic (L6), LiteLLM HTTP Proxy via `langchain_openai` (L7), vLLM / llama.cpp, Temporal >= 1.7.1 (L10), OTel / Prometheus / LangSmith (L9), Pytest / Ruff / Mypy / DeepEval / RAGAS.

## Ports
| Service | Port | Protocol |
| :--- | :---: | :--- |
| L1 FastAPI | `8000` | HTTP / SSE |
| MCP `code_exec` / `repo` / `web_search` | `9001` / `9002` / `9003` | MCP Streamable-HTTP (`/mcp`) |
| A2A `chat` / `rag` / `coding` | `9100` / `9101` / `9102` | A2A JSON-RPC 2.0 (`/a2a`, `/`) |
| Temporal Server / Worker Probes | `7233` / `9105` | gRPC / HTTP (`/healthz`, `/readyz`) |
| LiteLLM Proxy / vLLM | `4000` / `8001` | OpenAI HTTP API |
| llama-server (Chat / Embed) | `8080` / `8081` | OpenAI HTTP API |
| PostgreSQL / Qdrant | `5432` / `6333` | TCP / HTTP+gRPC |
