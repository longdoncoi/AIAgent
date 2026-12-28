---
name: test-and-preflight
description: Run focused pytest, diagnose coverage or verify code before handoff.
---

# Test scope

- Select one relevant node using `uv run --no-sync pytest <file>::<test> -q --no-cov`. Repeat after the patch. Report counts, skips and failing IDs. Mock live dependencies.
- Changed interface? Check its fakes and consumers. Refactor? Run `tests/unit/test_quality_budgets.py` for source, function, class, test, Any and exception limits. Search [known failures](../../../.memory/troubleshooting.md) by symptom.
- `make lint` includes architecture, Ruff and mypy. For code handoff, run `make test` once with time for ingestion and parallel coverage. Check the generated coverage.json against [the checker](../../../scripts/check_coverage_thresholds.py), including exact per-file floors. Preserve unrelated artifacts.
- For PR checks use [preflight](../../../.workflows/pr-preflight.md). Report partial or blocked checks explicitly.
