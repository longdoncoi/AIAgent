# Live release verification runbook

This runbook is the operational counterpart to the automated strict release
gate. The gate proves model quality with the real evaluator stack; this runbook
proves that the **deployed** stack serves those capabilities under release load
and survives dependency failure.

Nothing in this runbook may be replaced by a local render or a unit test. If a
step is skipped, record it as a blocker on the release board; do not mark the
release production-ready.

## 1. When to run

Run the full sequence **before the nine Release Board seats sign** the source
commit:

1. on every release candidate (`v*.*.*` tag candidate), and
2. after any change to networking, Redis/Postgres/Qdrant topology, HPA,
   rate limits, guardrails, or the model gateway.

Run against `staging` first. Repeat against `production` only after the staging
evidence is green. The `production` GitHub environment must require reviewers.

## 2. Prerequisites

| Requirement | Why |
| :--- | :--- |
| `E2E_BASE_URL` reachable from GitHub-hosted runners | Live E2E and load soak cannot reach a private in-cluster endpoint |
| `E2E_BEARER_TOKEN` in the selected GitHub environment | All `/api/v1/chat*` routes are authenticated |
| A tenant with indexed RAG content | Grounded-answer assertions need real citations |
| `E2E_ALLOW_INSECURE_HTTP=true` **only** for a temporary staging endpoint without TLS | Production must use HTTPS |
| A self-hosted runner labelled `agentic-chaos` with `kubectl` access to the cluster | Chaos Mesh resources run inside the cluster network |
| Chaos Mesh CRDs installed (`PodChaos`, `NetworkChaos`) | The chaos manifests are applied by the drill script |
| CloudNativePG operator and the HA overlay prerequisites from `deploy/overlays/production-ha/README.md` | PITR/standby checks and Temporal/Qdrant clustering |

Never put the bearer token in the workflow file, an issue, or a commit. It is
read from the environment secret only.

## 3. Live API E2E

Trigger `.github/workflows/live-e2e.yml`:

```text
environment: staging
base_url: https://api.staging.example.com
run_load: false
run_load_1000: false
run_chaos: false
```

The job runs `tests/e2e/test_live_stack.py` against the deployed API and fails
on any of these conditions:

- `/healthz` or `/readyz` is not healthy;
- `/api/v1/chat` does not return a non-empty AI-generated answer and step trace;
- the SSE stream emits a terminal `final` event or a `hitl_required` event;
- `agent_request_duration_seconds` is absent from `/metrics` (staging and
  production scrapes require `METRICS_AUTH_TOKEN`; the suite skips this check
  unless `E2E_METRICS_TOKEN` is supplied);
- an `http://` base URL is used without `E2E_ALLOW_INSECURE_HTTP=true`.

Evidence is uploaded as `live-e2e-evidence-<sha>` and written locally to
`evidence/e2e/live-stack.json`. Download the artifact and attach it to the
release evidence bundle.

To run the same suite from an approved operator workstation:

```bash
export E2E_BASE_URL=https://api.staging.example.com
export E2E_BEARER_TOKEN=...
export E2E_METRICS_TOKEN=...   # required when METRICS_AUTH_TOKEN is enforced
python -m pytest tests/e2e/test_live_stack.py -v
```

A skipped suite (because `E2E_BASE_URL` is unset) is **not** evidence.

## 4. 100-user / 5-minute soak

Set `run_load: true` on the same workflow dispatch. The `load-soak` job runs:

```bash
locust -f tests/load/locustfile.py --headless \
  --users 100 --spawn-rate 10 --run-time 5m \
  --host "$E2E_BASE_URL" --csv evidence/load/soak --only-summary
```

The release gate is enforced by `tests/load/quality_gate.py` when Locust quits:

| Metric | Release threshold |
| :--- | :--- |
| Error ratio | `< 0.100%` |
| P95 latency | `< 2500 ms` |
| P99 latency | `< 4500 ms` |

A `429` during this nominal profile is a failure, not an accepted throttle.
Upload `load-soak-evidence-<sha>` (CSV/HTML output). The summary HTML/CSV is the
evidence; a screenshot of a dashboard is not a substitute.

If the soak fails, do not retry until green without recording the cause. Fix
the bottleneck or file a waiver with the measured numbers and the remediation
owner.

## 4.1. 1000-session load profile

Set `run_load_1000: true` to run the scale profile after E2E:

```bash
python scripts/load_test_1000_sessions.py \
  --mode http --sessions 1000 --concurrency 1000 \
  --base-url "$E2E_BASE_URL" --token "$E2E_BEARER_TOKEN" \
  --evidence evidence/load/load-1000.json
```

The `load-1000` job fails closed on the same `0.1%` error, `2500 ms` P95 and
`4500 ms` P99 thresholds and uploads `load-1000-evidence-<sha>`. The same script
can be reproduced without infrastructure:

```bash
python scripts/load_test_1000_sessions.py --sessions 1000 --concurrency 1000
```

That local profile drives the real FastAPI app, admission queue, JWT validation
and response path with a fake graph; it records `slo_profile=local-concurrency`
and enforces 100% completion plus a 30 s P99 deadlock guard. Local latency is
not evidence for the deployed SLO because one process cannot match the
multi-pod capacity.

## 5. Chaos drill

Set `run_chaos: true` **after** the E2E and soak pass. The job requires the
self-hosted cluster runner and runs:

```bash
python scripts/run_chaos_drill.py \
  --namespace agentic-platform \
  --base-url "$E2E_BASE_URL" \
  --token "$E2E_BEARER_TOKEN" \
  --confirm
```

The drill applies `deploy/chaos/pod-kill.yaml` (kill one API pod) and
`deploy/chaos/network-partition.yaml` (partition API pods from the CNPG
primary), then verifies recovery. It fails closed if:

- the API does not become ready again within the recovery deadline;
- `/readyz` does not recover;
- the script cannot read the cluster state or the manifests are missing;
- `--confirm` is absent (safety interlock).

Evidence is written to `evidence/chaos/chaos-drill.json` and uploaded as
`chaos-evidence-<sha>`. Record the observed recovery time and any 5xx burst in
the release notes. A drill that only proves the pod restarted, without checking
readiness and request success after recovery, is not acceptable.

For a network partition, confirm that PgBouncer/API retry behavior did not
corrupt checkpoints and that the CNPG primary did not fail over unexpectedly.
If a failover did occur, record the new primary and verify `pg_stat_replication`
returns to two streaming standbys before signing.

## 6. HA overlay and PITR verification

After ArgoCD syncs `deploy/overlays/production-ha`:

```bash
kubectl -n agentic-platform get cluster postgres -o wide
kubectl -n agentic-platform exec postgres-1 -- \
  psql -U postgres -d agentic_db -c \
  "select client_addr, state, sync_state from pg_stat_replication;"

kubectl -n agentic-platform create job --from=cronjob/postgres-pitr-readiness \
  pitr-check-manual
kubectl -n agentic-platform logs job/pitr-check-manual

kubectl -n agentic-platform create job --from=cronjob/qdrant-ha-reconcile \
  qdrant-ha-check-manual
kubectl -n agentic-platform logs job/qdrant-ha-check-manual
```

The PITR readiness CronJob fails if WAL archiving lags beyond
`PITR_MAX_ARCHIVE_LAG_SECONDS` or fewer than two standbys are streaming. The
Qdrant reconcile CronJob fails unless the cluster has three peers, an elected
Raft leader, and `replication_factor=3` / `write_consistency_factor=2` on the
knowledge collection.

WAL archiving is not a restore drill. Before go-live, restore a disposable CNPG
cluster to a point in time, run `scripts/verify_audit_chain.py`, and record RPO
and RTO. The existing logical PVC backup does not provide `RPO=0`; do not claim
it does.

## 7. Evidence bundle and sign-off

Retain all of the following for the source commit being signed:

- tag-build URL and `evidence/prr/release-gate.json`;
- `evidence/prr/latest.json` from the same workflow run;
- `evidence/e2e/live-stack.json`;
- `evidence/load/soak_stats.csv` (and the Locust HTML report if produced);
- `evidence/load/load-1000.json` from the 1000-session profile;
- `evidence/chaos/chaos-drill.json`;
- PITR restore drill output with RPO/RTO;
- `setup_github_governance.py --verify-only` output.

Then follow the two-commit flow in
[github-governance.md](github-governance.md#5-release-tag-flow): the board signs
the parent source commit, the attestation commit changes only
`evidence/signoff/release-board.json`, and the release tag points at that
attestation commit. `scripts/validate_release_signoff.py` is the only accepted
validator.

If any step above is skipped or fails, the release remains **NO-GO**. Do not
edit the gate, fabricate a CSV, or sign a template board to unblock a release.
