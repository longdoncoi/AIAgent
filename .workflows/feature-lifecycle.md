# feature-lifecycle.md

1. **Scope**: Locate target module/tests (`rg`); check [systemPatterns.md](../.memory/systemPatterns.md) or [.workflows/specifications/](specifications/) only if crossing layers (L1–L10). Record ADR in `.memory/architectureDecisions.md` only for architectural changes.
2. **Contract First**: Define Pydantic v2 schemas, `AgentCard` (`.agents/skills/add-subagent/SKILL.md`), or `configs/policies.yaml` risk entries (`.agents/skills/add-mcp-tool/SKILL.md`).
3. **TDD**: Write unit/integration tests with mocks in `tests/` and confirm failure (`pytest tests/<target>.py -q --no-cov`).
4. **Implement & Verify**: Implement async/type-safe code -> targeted `pytest --no-cov` -> `make lint` -> full `make test` (plus `make eval-deep` / `make eval-ragas` if prompt/RAG/routing changed).
5. **Close**: Run [pr-preflight.md](pr-preflight.md); update `.memory/activeContext.md` only if milestone/blockers changed.
