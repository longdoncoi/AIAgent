---
name: eval-quality-gates
description: Use when running AI quality benchmarks, DeepEval, RAGAS, red-teaming, seeding eval datasets, or checking release gate criteria.
---

# AI Evaluation & Release Gates

Config & datasets: `configs/eval_thresholds.yaml`, `evals/datasets/{golden_v1,rag_qa,red_teaming}.jsonl`.

1. **Commands**:
   - Local smoke (uses heuristic proxy if gateway offline; **never** claim production readiness): `make eval-smoke` (or `make eval`), `make eval-deep`, `make eval-ragas`
   - Strict live release gate (requires live LLM, embedding, Qdrant, judge): `make eval-release` (`evals/release_gate.py`)
   - Re-seed datasets (explicit overwrite guard): `uv run --no-sync python scripts/seed_eval.py --force`
2. **Thresholds (`configs/eval_thresholds.yaml`)**:
   - RAGAS: `Faithfulness >= 0.90`, `Answer Relevance >= 0.85`, `Context Precision >= 0.80`, `Context Recall >= 0.80`
   - DeepEval: `Routing Accuracy >= 0.95`, `Groundedness >= 0.90`
3. **Rules**:
   - Keep `eval_generator_model` separate from `eval_judge_model`.
   - `evals/__init__.py` uses lazy `__getattr__` exports; keep preflight probes in `evals/prerequisites.py` so offline checks stay fast.
   - Never fabricate `evidence/prr/release-gate.json` or `evidence/signoff/release-board.json`.
