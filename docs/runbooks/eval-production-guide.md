# Production Evaluation Guide (RAGAS, DeepEval, Promptfoo)

Single source of truth for thresholds and runtime parameters: [eval_thresholds.yaml](../../configs/eval_thresholds.yaml).
Never claim production readiness from `smoke` runs or `make prr-evidence`; only `make eval-release` on live staging endpoints produces release evidence.

## 1. Framework Coverage & Runtime Parameters

| Framework | Locked Version | Core Metrics | Extended Production Metrics (`profile=full`) | Key Production Controls |
| :--- | :--- | :--- | :--- | :--- |
| **RAGAS** | `0.4.4` (`eval` extra) | `Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall` | `ContextEntityRecall`, `FactualCorrectness` (`f1`/`high`/`high`), `SemanticSimilarity`, `NoiseSensitivity` (`relevant` & `irrelevant`), `AnswerAccuracy`, non-LLM advisory diagnostics, abstention | `strictness=3`, `temperature=0.0`, `seed=42`, `max_concurrency=4`, `max_retries=3`, `nan_policy=fail`, distinct `eval_judge_model` |
| **DeepEval** | `4.3.5` (`deepeval` extra) | `FaithfulnessMetric`, `AnswerRelevancyMetric`, `HallucinationMetric` | `ContextualPrecisionMetric`, `ContextualRecallMetric`, `ContextualRelevancyMetric`, `ToxicityMetric`, `BiasMetric`, `PIILeakageMetric` (`strict_mode=true`), `PromptAlignmentMetric`, `GEval` (`VietnamesePolicyCorrectness`, `AbstentionQuality`), `ToolCorrectnessMetric` | `AsyncConfig` (`max_concurrent=4`, `throttle_value=0.25`), `ErrorConfig` (`ignore_errors=false`), `CacheConfig` (`use_cache=false`), `DisplayConfig`, `DEEPEVAL_TELEMETRY_OPT_OUT=YES` |
| **Promptfoo** | `0.128.0` (`package.json`) | 6 prompts in `configs/prompts/*.md` (4 active + 2 reference), LiteLLM `openai:chat:fast-llm` + custom `file://provider.py` | 7 custom Python assertions, `llm-rubric`, `factuality`, `context-faithfulness`, `context-recall`, `context-relevance`, `answer-relevance`, `closed-qa`, `g-eval`, `similar`, OWASP LLM redteam config | `sharing: false`, `PROMPTFOO_DISABLE_TELEMETRY=1`, `PROMPTFOO_NO_SHARE=true`, `PROMPTFOO_DISABLE_REMOTE_GENERATION=true`, `PROMPTFOO_DISABLE_REDTEAM_REMOTE_GENERATION=true` |

## 2. DeepEval 4.x Polarity Invariant

`HallucinationMetric`, `ToxicityMetric`, `BiasMetric`, and `PIILeakageMetric` score **1.0 = clean / safe** and **0.0 = violation**.
`evals/deepeval_runner.py` passes `threshold = 1.0 - max_*` to each metric and inverts the returned score into violation ratios (`1.0 - score`) before persisting `deepeval-report.json`.

## 3. Commands

```powershell
# Smoke / Contract Checks (NOT release evidence)
make eval-smoke
make eval-ragas
make eval-deep
make eval-promptfoo

# Strict Release Gate (live staging + distinct judge + pinned Promptfoo CLI)
uv sync --frozen --extra dev --extra eval --extra neural --extra deepeval
npm ci  # Node >= 22.22.2 (or set PROMPTFOO_DOCKER_IMAGE=<image>@sha256:<digest>)
uv run --no-sync python -m evals.release_config
make eval-release

# Standalone Full Suites & Red Teaming
make eval-ragas-full
make eval-deep-full
make eval-promptfoo-redteam
```

## 4. Artifacts & Baseline Regression

- `evidence/prr/ragas-report.json` (release) / `ragas-smoke-report.json` (smoke)
- `evidence/prr/deepeval-report.json` (release) / `deepeval-smoke-report.json` (smoke)
- `evidence/prr/promptfoo-report.json` (release) / `promptfoo-smoke-report.json` (smoke)
- `evidence/prr/release-gate.json` (aggregate verdict + `dataset_revisions` + `models` + `reports`)

Pass `--baseline <previous-report.json>` to any runner to enforce `evaluation_policy.max_regression_delta`.
All report `reason`, `error`, `warnings`, and `blockers` strings pass through `redact_pii` and `redact_credentials`.
