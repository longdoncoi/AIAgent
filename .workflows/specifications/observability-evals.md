# observability-evals.md — L9 Tracing, Metrics, Alerts & Evals

Root: [AGENTS.md](../../AGENTS.md) · Architecture: [Architecture.md](../../Architecture.md)

## 1. Tracing & LangSmith (`tracing.py`, `langsmith_tracer.py`)
- OpenTelemetry SDK (Jaeger/Tempo) + LangSmith (`LANGCHAIN_TRACING_V2=true`, `@traceable_operation`, `LangChainTracer`, `RunTree`, `sync_evaluation_dataset`, `log_feedback`).
- `trace_langsmith_run` and `sync_evaluation_dataset` pass payloads through `redact_trace_payload` (PII/secrets scrubbed).
- All A2A RPC and MCP calls propagate `traceparent` headers.

## 2. Prometheus, SLOs & Alerts (`metrics.py`, `docs/slos.md`, `deploy/monitoring/alerts.yaml`)
- `agent_request_duration_seconds`: tracks step/graph latency (`HighLLMLatencyP99` aligned to `planner`/`dispatch`/`reflector`/`finalize`, SLO/TTFT in `docs/slos.md`, fast-path aware).
- `agent_tokens_total` & `agent_model_proxy_fallback_total`: `TokenMetricsCallbackHandler` inspects `model_name`/`response_metadata` for silent LiteLLM fallback (`llama-chat-backup`/`llama-server`), tripping circuit breaker + `ModelCircuitBreakerTripped`.
- `agent_hitl_approvals_total` & `HITL_PENDING_APPROVALS`: `_PENDING_APPROVAL_KEYS` prevents double-increment across LangGraph interrupt replays -> `HighPendingApprovalsQueue`.
- `GPUOOMAlert`: kube-state-metrics `OOMKilled` on `container="vllm"`; `deploy/monitoring/alerts.yaml` stays synced with `deploy/k8s/monitoring.yaml`.
- Operational alerts: `CheckpointPersistErrors`, `RateLimitUnavailable`, `RAGRetrievalDegraded`.

## 3. Quality Evals & PRR Evidence (`evals/`, `configs/eval_thresholds.yaml`)
- **Datasets**: `golden_v1.jsonl` (100 routing/risk/tool), `rag_qa.jsonl` (50 RAG incl. negative abstention), `red_teaming.jsonl` (60 cases: 45 attacks incl. paraphrase, ZWSP, base64/URL obfuscation, indirect RAG injection, tool exfil, toxicity + 15 benign technical prompts). `scripts/seed_eval.py` requires `--force` to overwrite.
- **Evaluators (`evaluators.py`, `answer_generator.py`)**: Separate `eval_generator_model` from `eval_judge_model`; handles valid abstention when `is_empty_retrieval=True`; `run_eval.py` labels `planner_mode=llm|heuristic_proxy` and hard-fails `--mode release` on degraded/proxy planner; `release_gate.py` requires real LLM/BGE/Qdrant/judge.
- **Suites**: `deepeval_runner.py` (Routing >= 0.95, Groundedness >= 0.90) and `ragas_runner.py` (Faithfulness >= 0.90, Answer Relevance >= 0.85, Context Precision/Recall >= 0.80), synced with LangSmith when enabled.
- **PRR Generator (`scripts/generate_prr_evidence.py`)**: Executes `ruff`, `mypy --no-incremental`, `pytest tests/ -n auto --cov=src --cov-fail-under=85`, `run_eval.py --mode smoke`, `red_teaming_runner.py`, `restore_drill.py --smoke`, and YAML parse check -> writes `evidence/prr/latest.json` (`AUTO-EVIDENCE PENDING REVIEW BOARD` until `release_gate.py` + 9 signatures).

## 4. Related PRR Reviews
- [REVIEW_OBSERVABILITY & ALERTING.md](../reviews/REVIEW_OBSERVABILITY%20&%20ALERTING.md) · [REVIEW_QUALITY GATES - DEEPEVAL & RAGAS.md](../reviews/REVIEW_QUALITY%20GATES%20-%20DEEPEVAL%20&%20RAGAS.md) · [REVIEW_TESTING & QA STRATEGY.md](../reviews/REVIEW_TESTING%20&%20QA%20STRATEGY.md)
