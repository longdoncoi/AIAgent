# activeContext.md — Current State & Blockers

> Keep `< 50 lines`. Archive resolved items to `.memory/archive/`. Read only when checking project status or blockers.

## Snapshot (2026-12-05)
- **Local Gates (last measured)**: `make lint` PASS (`ruff`, `mypy` 112 files); `make test` PASS `672 passed, 5 skipped` (live E2E skipped without `E2E_BASE_URL`); coverage: total `91.04%`, line `93.23%`, branch `84.08%`, core line `98.42%`; mọi critical floor PASS (`thread_registry` 100/98.57, `approvals` 89.52/78.95, ...).
- **Roadmap 10/10 (2026-12-05)**: Fixed C1/H1/H2/M1–M7/L1–L4; working tree uncommitted at base `0ebb0b3` (38 modified + 8 new files, gồm `a2a/tenant.py`, `observability/metrics_auth.py` và 6 regression suites). Local gates PASS; live/strict release evidence vẫn là external blocker.
- **Release Evidence**: `evidence/prr/latest.json` (`AUTO-EVIDENCE PENDING REVIEW BOARD`, commit `614d230`); `evidence/prr/release-gate.json` (`verdict: NO-GO`, `production_ready: false`). Re-run `make prr-evidence` before commit/release.
- **Instruction Optimization (2026-12-02)**: Migrated skills to `.agents/skills/` (progressive disclosure), compressed `AGENTS.md` (<1.5 KB), `.memory/`, `.context/`, and `.workflows/` (>10x instruction token reduction).

## Go-Live Blockers (External Infra / Governance)
1. Provision live `staging`/`production` stack (LiteLLM + `reasoning-llm` 72B+ + `BAAI/bge-m3`, Qdrant, Redis, Postgres/PgBouncer, OTel/Tempo) and pass `make eval-release` (`ragas` + `deepeval`).
2. Execute live E2E, soak (100 users >= 5m), chaos drills, cross-tenant/pod probing, and RTBF cross-backend verification (`evidence/{e2e,load,chaos}/`).
3. Execute live CNPG WAL/PITR restore drill (`RPO=0`).
4. Validate ExternalSecrets/Vault, managed multi-AZ Redis, Alertmanager/Slack, and LiteLLM budget enforcement.
5. Run `scripts/setup_github_governance.py --apply` with admin token (`--verify-only` PASS) and collect 9 Release Board signatures (`C -> A -> tag`; never forge `release-board.json`).

History: [history-2026-12.md](archive/history-2026-12.md)
