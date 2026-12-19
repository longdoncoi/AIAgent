---
name: test-and-preflight
description: Use when writing tests, debugging pytest/coverage failures, or running pre-commit/pre-PR quality gates and PRR evidence checks.
---

# Testing & Pre-Flight Workflow

1. **Fast Inner Loop (Save Time & Tokens)**:
   - Write/update targeted tests first (`tests/unit/` or `tests/integration/`).
   - Iterate fast without coverage: `uv run --no-sync pytest tests/<target>.py -q --no-cov`
   - Static checks: `make lint` (`ruff check .` + `mypy src/ evals/ scripts/`)
2. **GitHub CI Pre-Push Parity (`.github/workflows/ci.yml`)**:
   - **Lint & Audit (`lint-and-audit`)**:
     - `uv lock --check`
     - `uv run --no-sync ruff check src/ evals/ scripts/`
     - `uv run --no-sync mypy src/ evals/ scripts/`
     - `uv run --no-sync python -m src.agentic.core.architecture_contract`
     - `uv run --no-sync bandit -r src/ -lll -q`
   - **Tests, Coverage & Eval (`test-and-eval`)**:
     - `uv run --no-sync pytest tests/ -n auto -q --cov=src --cov-branch --cov-fail-under=85` (or `make test` for full ingest + coverage)
     - `uv run --no-sync python scripts/check_coverage_thresholds.py coverage.json` (remove temporary `coverage.json` afterward)
     - `uv run --no-sync python evals/run_eval.py --mode smoke`
   - **Deploy (`validate-deploy`, when `deploy/` or CI changed)**:
     - Parse YAML manifests and run deploy overlay tests (`test_deploy_hardening_v3.py`, `test_production_hardening_v10.py`, `test_production_hardening_v11.py`, `test_production_ha_overlay.py`; plus `kubectl kustomize` if available).
3. **Repo Test Gotchas**:
   - Mock LLM/A2A/DB (`tests/conftest.py`, `respx`, `AsyncMock`); never call live models in unit tests.
   - **Architecture contract**: Never add forbidden cross-layer imports (e.g., `api -> rag`, `memory -> rag`); place shared types/constants in `src/agentic/core/` or register hooks in `src/agentic/core/providers.py`.
   - **Quality budget ratchets (`tests/unit/test_quality_budgets.py`)**: Keep files <= 985 lines, classes <= 835 lines, and avoid adding `Any` or broad `except Exception` handlers; extract cohesive helpers/mixins into sibling modules and catch specific exceptions.
   - **Test-double sync**: When changing Redis/DB/client methods (e.g., `scan_iter` vs `keys`) or removing fallbacks, update hand-rolled fakes in unit tests too.
   - **SQLite isolation**: Always pass `storage_dir=tmp_path` to `LongTermStore(force_sqlite=True)` (AST test rejects untracked writes to `data/memory/`).
   - **MCP errors**: Catch `ExceptionGroup` / `BaseExceptionGroup` recursively and assert leaf `MCPError`.
   - **Circuit breaker tests**: Use 60s recovery window and shift `last_failure_time` instead of `sleep()`.
4. **Handoff Check**: Update `.memory/activeContext.md` only for significant state/blocker/architecture changes; update `.memory/troubleshooting.md` only for genuinely new non-obvious gotchas.
