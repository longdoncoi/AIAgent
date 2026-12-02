# developer-guidelines.md

Canonical rules: [AGENTS.md](../../AGENTS.md) · Native runbooks: [.agents/skills/](../../.agents/skills/).

## 1. Extension Guides
- **Sub-Agent (L3)**: [.agents/skills/add-subagent/SKILL.md](../../.agents/skills/add-subagent/SKILL.md) (`build_react_graph`, `create_a2a_server` via `a2a-sdk`, `cards.py`, `client.py`, `state.py`, `runtime_entrypoint.py`).
- **MCP Tool (L4)**: [.agents/skills/add-mcp-tool/SKILL.md](../../.agents/skills/add-mcp-tool/SKILL.md) (`MCPServer`, `run_mcp_server`, `stateless_http=True`, `/mcp`, `configs/policies.yaml` default-deny + `agent_allowlist`, `mcp_client.py`).
- **Temporal Workflow (L10)**: [.agents/skills/add-temporal-workflow/SKILL.md](../../.agents/skills/add-temporal-workflow/SKILL.md) (`worker.py`, `get_temporal_client`, `admin.py` allowlist).

## 2. Operations, Security & Release Commands
```bash
make lint             # ruff check + mypy src/ evals/ scripts/
make test             # ingest fixture + pytest --cov (line>=92, branch>=81.5, core>=98)
make eval-smoke       # local smoke eval (proxy allowed; never release proof)
make eval-release     # strict live LLM-judge release gate
make eval-deep        # DeepEval smoke
make eval-ragas       # RAGAS smoke
make prr-evidence     # generate evidence/prr/latest.json
make ingest           # index data/raw/ and data/raw/tenants/<id>/

# Supply-chain & operational scripts
gitleaks git . --config .gitleaks.toml --gitleaks-ignore-path .gitleaksignore --redact=100
uv run --no-sync python scripts/verify_audit_chain.py [--sqlite-path <db>]
uv run --no-sync python scripts/restore_drill.py --smoke   # or --pg-dump / --qdrant-snapshot
uv run --no-sync python scripts/seed_eval.py --force       # explicit overwrite guard
kubectl apply -k deploy/overlays/production                # or deploy/overlays/production-ha
```
CI builds emit CycloneDX SBOM; releases emit BuildKit SBOM/provenance (`mode=max`) and Cosign keyless OIDC digest signatures.

## 3. Related PRR Reviews
- [REVIEW_CI-CD & GITOPS.md](../reviews/REVIEW_CI-CD%20&%20GITOPS.md)
- [REVIEW_TESTING & QA STRATEGY.md](../reviews/REVIEW_TESTING%20&%20QA%20STRATEGY.md)
- [REVIEW_ARCHITECTURE & PROTOCOLS.md](../reviews/REVIEW_ARCHITECTURE%20&%20PROTOCOLS.md)
