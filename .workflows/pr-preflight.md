# pr-preflight.md

See [.agents/skills/test-and-preflight/SKILL.md](../.agents/skills/test-and-preflight/SKILL.md) and [REVIEW_PRE-FLIGHT STAGE GATES.md](reviews/REVIEW_PRE-FLIGHT%20STAGE%20GATES.md).

## Checklist
- [ ] `make lint` clean (`ruff` + `mypy --strict`)
- [ ] `make test` PASS (line >= 92.0%, branch >= 81.5%, core >= 98.0%, critical per-file floors)
- [ ] `make audit`, `uv lock --check`, `git diff --check`, Gitleaks clean
- [ ] Async I/O only (`asyncio.to_thread()` for CPU/sync); unidirectional layer deps (`core/` independent)
- [ ] If prompt/RAG/orchestrator changed: `make eval-deep` & `make eval-ragas` meet `configs/eval_thresholds.yaml`
- [ ] If schema/K8s changed: Alembic revision <= 32 chars; `kubectl kustomize deploy/overlays/production` & `production-ha` render clean
- [ ] Clean git status; `.memory/activeContext.md` synced if milestones/blockers changed
