# bugfix-workflow.md

1. **Reproduce**: Write an isolated failing test in `tests/unit/` or `tests/integration/` (`pytest tests/<target>.py -q --no-cov`).
2. **Root Cause**: Trace logs/OTel/LangSmith; check common culprits (sync I/O on event loop, Pydantic schema drift, PgBouncer `prepare_threshold=None`, HMAC/tenant scoping). Check [troubleshooting.md](../.memory/troubleshooting.md) if recurring.
3. **Minimal Fix**: Patch root cause with backward compatibility; avoid unrelated edits.
4. **Verify**: `pytest tests/<target>.py -q --no-cov` -> `make lint` -> full `make test` before handoff/PR.
5. **Memory**: Add non-obvious gotchas to `.memory/troubleshooting.md`.
