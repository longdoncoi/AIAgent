---
name: eval-quality-gates
description: Compare prompt, routing, RAG or safety scores and verify AI release evidence.
---

# Evaluation evidence

- Freeze dataset revision, model IDs, mode and settings for both runs. Use `evals/datasets/` and `configs/eval_thresholds.yaml`. Keep generator and judge separate. Preserve datasets unless explicitly reseeding.
- `make eval-smoke` checks routing and retrieval. `make eval-deep` and `make eval-ragas` also use smoke mode. For safety include `uv run --no-sync python evals/red_teaming_runner.py` and separate attack blocks from benign passes.
- Report each changed metric, sample count, baseline, result, threshold, mode and failing case IDs. Disclose proxy answers and missing dependencies.
- Release only — `make eval-release` needs live generation, embeddings, retrieval and judge. A failed prerequisite blocks the verdict. Smoke scores and `make prr-evidence` cannot authorize release. See [sign-off](../../../.workflows/reviews/REVIEW.md).
