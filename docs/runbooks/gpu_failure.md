# GPU Inference & vLLM Failover Runbook

> **Scope:** Handling vLLM GPU node failures, CUDA OOM, or `ModelCircuitBreakerTripped` alerts when primary `reasoning-llm` / `coding-llm` endpoints become unavailable.

---

## 1. Automated Failover Behavior (Verified Architecture)

1. The in-process **LiteLLM SDK Router** (`src/agentic/llm/router.py`, configured from `configs/litellm_config.yaml`) and `src/agentic/llm/gateway.py` route primary `reasoning-llm` / `coding-llm` traffic to vLLM (`deploy/serving/vllm.sh`).
2. When primary vLLM errors exceed threshold (`allowed_fails: 3`, `cooldown_time: 30`) or time out (`timeout: 30.0`), `litellm.Router` and `ModelCircuitBreaker` fail over automatically to CPU `llama.cpp` (`llama-chat-backup`, served via `deploy/serving/llamacpp-chat.sh` with `--alias llama-server --ctx-size 8192 --jinja`).
3. Prometheus rule `ModelCircuitBreakerTripped` (`deploy/monitoring/alerts.yaml`) fires (`severity: critical`) when either:
   - `increase(agent_model_proxy_fallback_total[5m]) > 0` (Router fallback served by `llama-chat-backup` / `llama-server` / backup `api_base`), OR
   - `increase(agent_tokens_total{model_alias="llama-chat-backup"}[5m]) > 0` AND `rate(agent_tokens_total{model_alias="reasoning-llm"}[5m]) == 0` (client-side circuit-breaker failover).

---

## 2. Step 1 — Triage & Confirm Degraded Mode

```bash
# Check vLLM GPU & llama.cpp backup pods + node conditions
kubectl -n agentic-platform get pods -l tier=l7-serving
kubectl -n agentic-platform describe pod -l app=vllm | tail -n 50
kubectl get nodes -l nvidia.com/gpu.present=true

# Verify API readiness (reports model_gateway_primary / model_gateway_backup / degraded)
kubectl -n agentic-platform exec deploy/agentic-api -- \
  python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/readyz', timeout=5).read())"
```

Confirm CPU fallback (`llama-chat-backup`) is serving degraded responses cleanly without cascading `5xx` errors on `agentic-api`.

---

## 3. Step 2 — Protect Degraded Capacity

While running on CPU `llama.cpp` (`CTX_SIZE=8192`, lower tokens/sec):

1. Monitor `HighLLMLatencyP99` and `agent_request_duration_seconds_bucket`.
2. Temporarily lower ingress rate limits or pause batch ingestion / background evaluation jobs so interactive user sessions retain priority.
3. Verify HITL queue (`agent_hitl_pending_approvals`) does not silently drop waiting approvals.

---

## 4. Step 3 — Remediate GPU Node / vLLM Service

Common causes and remediation:
- **CUDA OOM:** Reduce `--gpu-memory-utilization` slightly (e.g. `0.90` -> `0.85`) or check `--max-model-len` (`32768`) vs KV cache headroom before restarting vLLM.
- **NVML / GPU Hardware Fault / Xid Error:** Cordon and drain the unhealthy GPU node (`kubectl cordon <node> && kubectl drain <node> --ignore-daemonsets --delete-emptydir-data`) so vLLM reschedules onto a healthy GPU node.
- **vLLM Pod CrashLoop:** Inspect startup model download / HF token secrets and restart rollout (`kubectl -n agentic-platform rollout restart deployment/vllm`).

---

## 5. Step 4 — Verify Full Recovery

1. Wait for vLLM `GET /health` to return `200` and cooldown (`30s`) to elapse.
2. Confirm `agent_tokens_total{model_alias="reasoning-llm"}` resumes > 0, `agent_model_proxy_fallback_total` stops increasing, `/readyz` shows `model_gateway: ok`, and `ModelCircuitBreakerTripped` resolves.
3. Re-enable deferred batch jobs and record GPU incident metrics in the reliability log.
