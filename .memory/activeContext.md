# Project handoff

Use only for milestone or release questions. Keep under 50 lines and move resolved items to [history](archive/history-2026-12.md).

## Guidance milestone

[AGENTS.md](../AGENTS.md) owns scope and evidence. For each source change compare the same probe before and after.
The [workflow index](../.workflows/README.md) routes by task. Past gate results are historical, not current approval.

## Release blockers last recorded 2026-12-13

Recheck the target SHA and environment before relying on this list.

- Live generation, embeddings, judge and retrieval must pass `make eval-release`.
- Verify live E2E, soak, deployed 1000-session load, chaos, tenant isolation, erasure and PITR (RPO=0).
- Check secret isolation, multi-AZ Redis, alert delivery, gateway budgets and GitHub governance.
- Collect the [live evidence bundle](../docs/runbooks/live-release-verification.md) and [nine signatures](../.workflows/reviews/REVIEW.md) before release.
