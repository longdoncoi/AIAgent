# agent-instructions.md — Cross-Agent Summary

Canonical rules live in [AGENTS.md](../AGENTS.md) and native skills in [.agents/skills/](../.agents/skills/).

## Core Invariants
- **Layering**: `L1 api -> L2 orchestrator -> L3 agents -> L4 tools / L5 rag -> L6 memory / L7 llm / L10 workflows`; `src/agentic/core/` has zero upward imports.
- **Python 3.12+ (`uv run --no-sync`)**: Strict type hints (`mypy --strict`), `ruff`, Pydantic v2, `async`/`await` for all I/O, `asyncio.to_thread()` for CPU/sync I/O.
- **Token-Frugal Loop**: Search/read targeted lines only (no upfront `.memory/` or `.workflows/` dumps). Iterate with `pytest <target>.py -q --no-cov` + `make lint`; reserve full `make test` for final/PR verification. Update `.memory/activeContext.md` only on milestone/architecture changes.
