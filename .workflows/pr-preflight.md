# Handoff and PR

- [ ] Map each changed behavior to [before/after evidence](coding-workflow.md). Review staged, unstaged and new paths. Run `git diff --check`. Preserve unrelated work.
- [ ] Guidance only → validate line counts, links, skill metadata and affected doc tests. Stop here unless release checks were requested.
- [ ] Code → [test and lint](../.agents/skills/test-and-preflight/SKILL.md). Reuse valid results on the same revision. Run the full suite once at handoff.
- [ ] PR → check `uv lock --check`, `make audit`, Gitleaks and Bandit as in [.github/workflows/ci.yml](../.github/workflows/ci.yml).
- [ ] Prompt, RAG or routing → [eval gates](../.agents/skills/eval-quality-gates/SKILL.md). Schema → [migration checks](../.agents/skills/db-migration/SKILL.md). Deploy → render affected overlays and run manifest tests.
- [ ] Report failures, skips, unavailable services and remaining risk. For release only, use [PRR](reviews/REVIEW.md).
