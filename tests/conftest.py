"""Pytest fixtures and test environment setup."""

import os
import sys
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Force test configuration
os.environ["ENVIRONMENT"] = "test"
os.environ.setdefault("REQUIRE_AUTHENTICATION", "false")
os.environ["DEBUG"] = "false"
os.environ["USE_POSTGRES_CHECKPOINT"] = "false"
os.environ["ENABLE_GUARDRAILS"] = "true"
os.environ["PII_REDACTION_ENABLED"] = "true"
os.environ["A2A_RETRY_BACKOFF_BASE_SECONDS"] = "0.001"
os.environ["A2A_RETRY_BACKOFF_MAX_SECONDS"] = "0.01"
os.environ["ALLOW_LOCAL_AGENT_FALLBACK"] = "true"
os.environ["ALLOW_HOST_CODE_EXECUTION"] = "true"
os.environ["ENABLE_TEST_AUTH_TOKENS"] = "true"
os.environ["MCP_EPHEMERAL_SESSIONS"] = "true"
os.environ["LLM_REQUEST_TIMEOUT_SECONDS"] = "0.5"
os.environ["LLM_MAX_RETRIES"] = "0"
os.environ["CHECKPOINT_ASYNC_FORCE_NEW"] = "true"
os.environ["MIGRATION_SKIP_REACHABILITY_CHECK"] = "true"

from langgraph.checkpoint.memory import MemorySaver

from src.agentic.api.main import app
from src.agentic.orchestrator.graph import create_supervisor_graph


@pytest.fixture
def memory_checkpointer() -> MemorySaver:
    """Provides a fresh in-memory checkpointer for each test."""
    return MemorySaver()


@pytest.fixture
def supervisor_test_graph(memory_checkpointer: MemorySaver):
    """Provides a compiled supervisor graph configured with an in-memory checkpointer."""
    return create_supervisor_graph(checkpointer=memory_checkpointer)


@pytest.fixture
async def async_client():
    """Async HTTP test client for L1 FastAPI endpoints."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture(autouse=True)
def reset_settings_cache():
    """Ensure global Settings cache is refreshed between tests to prevent test pollution."""
    yield
    from src.agentic.core.config import get_settings

    get_settings.cache_clear()

