---
name: test-and-preflight
description: Use when writing tests, debugging pytest/coverage failures, or running pre-commit/pre-PR quality gates and PRR evidence checks.
---

# Testing & Pre-Flight Workflow

1. **Fast Inner Loop (Save Time & Tokens)**:
   - Write/update targeted tests first (`tests/unit/` or `tests/integration/`).
   - Iterate fast without coverage: `uv run --no-sync pytest tests/<target>.py -q --no-cov`
   - Static checks: `make lint` (`ruff check .` + `mypy src/ evals/ scripts/`)
2. **Full Verification (Before Final Handoff / PR / Cross-Cutting Changes)**:
   - `make test` runs `scripts/ingest.py` + full pytest with branch coverage (~17–25 min on Windows due to RAGAS + `--cov-branch`).
   - Coverage floors enforced by `pyproject.toml` (`fail_under=90`) and `scripts/check_coverage_thresholds.py`: line >= 92.0%, branch >= 81.5%, `src/agentic/core/` line >= 98.0%, plus per-file `CRITICAL_COVERAGE_FLOORS`.
   - Security & lock checks: `make audit`, `uv lock --check`, `git diff --check`, and if CI/K8s/docs changed: verify `kubectl kustomize deploy/overlays/production` & `production-ha`.
3. **Repo Test Gotchas**:
   - Mock LLM/A2A/DB (`tests/conftest.py`, `respx`, `AsyncMock`); never call live models in unit tests.
   - **SQLite isolation**: Always pass `storage_dir=tmp_path` to `LongTermStore(force_sqlite=True)` (AST test rejects untracked writes to `data/memory/`).
   - **MCP errors**: Catch `ExceptionGroup` / `BaseExceptionGroup` recursively and assert leaf `MCPError`.
   - **Circuit breaker tests**: Use 60s recovery window and shift `last_failure_time` instead of `sleep()`.
4. **Handoff Check**: Update `.memory/activeContext.md` only for significant state/blocker/architecture changes; update `.memory/troubleshooting.md` only for genuinely new non-obvious gotchas.
