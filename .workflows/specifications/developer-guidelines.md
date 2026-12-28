# Operations by intent

Use [skills](../../.agents/skills/) for implementation and [preflight](../pr-preflight.md) for PRs. Inspect only the target in [Makefile](../../Makefile) or its CI job.

| Need | Check |
| --- | --- |
| Local services | `make infra-up`, `serve-mcp`, `serve-agents` or `dev` only for the required dependencies |
| Index | `make ingest` writes data/index from data/raw. Isolate fixtures. |
| Supply chain | `make audit`, Gitleaks with redaction, CI image scan, SBOM and digest attestations |
| Audit chain | `uv run --no-sync python scripts/verify_audit_chain.py` |
| Recovery | `uv run --no-sync python scripts/restore_drill.py --smoke` for local checks. See [live verification](../../docs/runbooks/live-release-verification.md) for PITR. |
| Deployment diff | `kubectl kustomize deploy/overlays/production` and `production-ha`. Compare affected resources without applying them. |

Keep deployment, signing and data replacement separate from inspection. Record the revision, environment and result of each requested operation.
