# Production HA overlay

This overlay extends `deploy/overlays/production` with operator-managed,
multi-replica stateful dependencies. The production ArgoCD Application
(`deploy/k8s/argocd-application.yaml`) points here; the plain production
overlay remains renderable for CI and for clusters that have not installed the
CloudNativePG operator yet.

## What changes

| Component | Base | This overlay |
| :--- | :--- | :--- |
| PostgreSQL | 1 `postgres:16-alpine` pod | CloudNativePG `Cluster` with 3 instances, anti-affinity across zones, WAL archiving, daily `ScheduledBackup`, 30-day PITR retention |
| Qdrant | 1 pod, replication factor 1 | 3 pods, distributed mode, replication factor 3, write quorum 2, PDB, reconcile CronJob |
| Temporal | 1 `auto-setup` pod, shared DB credentials | 2 pods, dedicated `temporal`/`temporal_visibility` databases and role, schema Job, PDB |
| Redis | 2 single-node StatefulSets/Services | Deleted; managed multi-AZ endpoint required via `REDIS_URL`/`REDIS_STATE_URL` |
| PostgreSQL network path | `app: postgres` selectors | CNPG labels, explicit ingress/egress policy, `postgres-svc` repointed at the CNPG primary |

The single-node `postgres` StatefulSet is deleted by the overlay. The
`postgres-svc` Service name is preserved and re-pointed at the CNPG primary so
PgBouncer, migrations, backups and retention jobs keep working unchanged.

## Prerequisites

1. CloudNativePG operator installed in `cnpg-system`.
2. The `postgresql.cnpg.io` CRDs available.
3. Vault properties provisioned for:
   - `postgres_user`, `postgres_password`
   - `temporal_db_user`, `temporal_db_password`
   - `backup_s3_access_key`, `backup_s3_secret_key`
4. A block storage class named `gp3` (or patch both storage classes).
5. An S3-compatible bucket reachable over TLS, and the template values in
   `postgres-cnpg.yaml` replaced through the approved GitOps promotion:
   - `destinationPath`
   - `endpointURL`
6. Qdrant and Temporal images remain pinned by the base image transformer.

## Migration from the single-node base

Kubernetes treats `StatefulSet.spec.serviceName`, `podManagementPolicy` and
`volumeClaimTemplates` as immutable. Applying this overlay over an existing
single-node deployment will be rejected. During an approved maintenance
window, either:

- snapshot Qdrant and restore into a fresh HA StatefulSet, or
- scale the old StatefulSet to zero, delete it **with orphaned PVCs**, apply
  the HA overlay, and let Qdrant re-replicate from a snapshot.

Do not delete the old PVCs until the new cluster reports three peers and the
collection reports `replication_factor=3`. PostgreSQL data is migrated by
CloudNativePG bootstrap/restore; do not point the new Cluster at the old
`pg-data` PVC.

## Redis

This overlay **deletes** the base single-node Redis StatefulSets and Services.
The application has no Sentinel/Cluster client support, so production **must**
supply managed Redis endpoints with multi-AZ automatic failover through the
existing workload-scoped ExternalSecrets:

- `agentic-api-secrets`: `REDIS_URL`, `REDIS_STATE_URL`
- `agentic-rag-secrets`: `REDIS_URL`, `REDIS_STATE_URL`
- `agentic-mcp-secrets`: `REDIS_URL`, `REDIS_STATE_URL`
- `agentic-temporal-secrets`: `REDIS_URL`, `REDIS_STATE_URL`

The application already consumes arbitrary `redis://`/`rediss://` URLs, so no
code change is needed. Keep the managed endpoint inside the cluster VPC CIDR
(the base NetworkPolicy allows Redis egress to `10.0.0.0/8` on 6379) or add a
site-specific egress rule. Do not promote this overlay with the base
single-node Redis in a production namespace.

## Metrics scraping

Staging/production `/metrics` endpoints fail closed unless `METRICS_AUTH_TOKEN`
is set. The token is shared by the API/agent pods (optional Secret reference in
`deployment.yaml`) and the Prometheus `ServiceMonitor` bearer credentials:

```bash
kubectl -n agentic-platform create secret generic agentic-metrics-token \
  --from-literal=token="$(openssl rand -hex 32)"
```

Restart the workloads after creating the Secret so the environment variable is
projected. Without it, scrapes receive `403` and the Istio AuthorizationPolicy
remains the only control on the metrics port.

## Render and validate

```bash
kubectl kustomize deploy/overlays/production-ha > /tmp/agentic-production-ha.yaml
kubectl apply --dry-run=server -f /tmp/agentic-production-ha.yaml
```

`tests/unit/test_production_ha_overlay.py` renders the overlay and asserts the
HA invariants, so a regression fails CI before merge.

## Post-sync verification

```bash
# CloudNativePG: 3 instances, one primary and two streaming standbys.
kubectl -n agentic-platform get cluster postgres -o wide
kubectl -n agentic-platform exec postgres-1 -- \
  psql -U postgres -d agentic_db -c \
  "select client_addr, state, sync_state from pg_stat_replication;"

# WAL archiving is current (the CronJob fails closed otherwise).
kubectl -n agentic-platform create job --from=cronjob/postgres-pitr-readiness \
  pitr-check-manual
kubectl -n agentic-platform logs job/pitr-check-manual

# Qdrant sees three peers and the collection is replicated.
kubectl -n agentic-platform create job --from=cronjob/qdrant-ha-reconcile \
  qdrant-ha-check-manual
kubectl -n agentic-platform logs job/qdrant-ha-check-manual

# Temporal schema and dedicated database.
kubectl -n agentic-platform logs job/temporal-schema-setup
kubectl -n agentic-platform get pods -l app=temporal
```

## Restore drill

WAL archiving alone is not proof of recoverability. Run a restore drill against
a disposable CNPG cluster before go-live and record the evidence:

```bash
python scripts/restore_drill.py --help
```

The drill must restore to a point in time, verify the audit hash chain with
`scripts/verify_audit_chain.py`, and record RPO/RTO. Do not mark the release
board artifact as signed until this evidence exists. See
[`docs/runbooks/live-release-verification.md`](../../../docs/runbooks/live-release-verification.md)
for the complete evidence bundle and sign-off sequence.
