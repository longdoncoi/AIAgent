# coding-workflow.md

Canonical rules: [AGENTS.md](../AGENTS.md). Runbooks: [.agents/skills/](../.agents/skills/).

## Local Dev Commands (`Makefile`)
- Setup / infra: `make install`, `make infra-up`, `make ingest`
- Serving: `make serve-vllm`, `make serve-llama-chat`, `make serve-llama-embed`, `make serve-mcp`, `make serve-agents`, `make dev`
- Fast iteration: `uv run --no-sync pytest tests/<target>.py -q --no-cov`, `make lint`
- Full gates: `make test`, `make audit`, `make eval-smoke`, `make eval-deep`, `make eval-ragas`, `make eval-release` (strict live only), `make prr-evidence`
