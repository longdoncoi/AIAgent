.PHONY: install infra-up infra-down serve-vllm serve-llama-chat serve-llama-embed serve-mcp serve-agents dev lint architecture audit test test-prepare eval eval-smoke eval-release eval-deep eval-deep-full eval-ragas eval-ragas-full eval-promptfoo eval-promptfoo-redteam prr-evidence ingest docker-build load-test db-migrate db-upgrade clean memory-status pre-flight

PYTHON := uv run --no-sync python
PYTEST := uv run --no-sync pytest

install:
	uv pip install -e ".[dev]"

infra-up:
	docker compose -f deploy/docker/docker-compose.dev.yml up -d postgres qdrant redis neo4j

infra-down:
	docker compose -f deploy/docker/docker-compose.dev.yml down

serve-vllm:
	bash deploy/serving/vllm.sh

serve-llama-chat:
	bash deploy/serving/llamacpp-chat.sh

serve-llama-embed:
	bash deploy/serving/llamacpp-embed.sh

serve-mcp:
	$(PYTHON) -m src.agentic.entrypoints.mcp.code_exec_server --port 9001 & \
	$(PYTHON) -m src.agentic.entrypoints.mcp.repo_server --port 9002 & \
	$(PYTHON) -m src.agentic.entrypoints.mcp.web_search_server --port 9003

serve-agents:
	$(PYTHON) -m src.agentic.entrypoints.a2a.server --agent chat --port 9100 & \
	$(PYTHON) -m src.agentic.entrypoints.a2a.server --agent rag --port 9101 & \
	$(PYTHON) -m src.agentic.entrypoints.a2a.server --agent coding --port 9102

dev:
	uvicorn src.agentic.entrypoints.http.app:create_app --factory --host 0.0.0.0 --port 8000 --reload

architecture:
	uv run --no-sync python scripts/check_architecture.py --strict-v2

lint: architecture
	uv run --no-sync ruff check src/ migrations/ scripts/check_architecture.py tests/v2/
	uv run --no-sync mypy src/

audit:
	$(PYTHON) scripts/audit_production_dependencies.py

test-prepare:
	ENVIRONMENT=test $(PYTHON) scripts/ingest.py --data-dir data/raw --index-dir data/index

test: test-prepare
	$(PYTEST) tests/ -n auto -v --cov=src --cov-branch --cov-report=term-missing --cov-report=json:coverage.json --cov-fail-under=85
	$(PYTHON) scripts/check_coverage_thresholds.py coverage.json --line-min=88 --branch-min=76 --core-line-min=95

# CI smoke gate only. Never claim production readiness from this target.
eval: eval-smoke

eval-smoke:
	$(PYTHON) evals/run_eval.py --mode smoke

# STRICT release gate. Fails on proxy answers / missing LLM judge / downgraded thresholds.
# This is the only target allowed to produce a "Ready for Production" verdict.
eval-release:
	$(PYTHON) evals/release_gate.py

eval-deep:
	$(PYTHON) evals/deepeval_runner.py --mode smoke

eval-deep-full:
	$(PYTHON) evals/deepeval_runner.py --mode release --profile full

eval-ragas:
	$(PYTHON) evals/ragas_runner.py --mode smoke

eval-ragas-full:
	$(PYTHON) evals/ragas_runner.py --mode release --profile full

eval-promptfoo:
	$(PYTHON) evals/promptfoo_runner.py --mode smoke

eval-promptfoo-redteam:
	$(PYTHON) evals/promptfoo_runner.py --mode release --redteam

prr-evidence:
	$(PYTHON) scripts/generate_prr_evidence.py

ingest:
	$(PYTHON) scripts/ingest.py --data-dir data/raw --index-dir data/index

db-migrate:
	$(PYTHON) scripts/migrate_db.py

db-upgrade:
	uv run --no-sync alembic upgrade head

docker-build:
	docker build -f deploy/docker/Dockerfile.api -t agentic-platform/api:latest .
	docker build -f deploy/docker/Dockerfile.agent -t agentic-platform/agent:latest .
	docker build -f deploy/docker/Dockerfile.mcp -t agentic-platform/mcp:latest .

load-test:
	uv run --no-sync locust -f tests/load/locustfile.py --headless -u 100 -r 10 -t 5m --host http://localhost:8000

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +

memory-status:
	@cat .memory/activeContext.md

pre-flight: lint test audit eval
	@echo "All pre-flight quality gates passed successfully!"
	@echo "NOTE: pre-flight includes SMOKE eval only. Run 'make eval-release' for the strict release gate."

