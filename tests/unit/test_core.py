"""Unit tests for core schemas, errors, and configuration."""

from src.agentic.core.config import get_settings
from src.agentic.core.errors import AgentError, GuardrailViolation, HITLRequiredError
from src.agentic.core.schemas import ChatRequest, ChatResponse, Decision, StepResult
from src.agentic.safety.policy import get_policy_manager


def test_settings_loading():
    settings = get_settings()
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert settings.default_reasoning_model == "reasoning-llm"
    assert settings.policies_path.name == "policies.yaml"


def test_custom_errors():
    err = AgentError("General failure", details={"code": 500})
    assert str(err) == "General failure"
    assert err.details["code"] == 500

    gv = GuardrailViolation("PII detected", rule="pii_defense")
    assert gv.rule == "pii_defense"

    hitl = HITLRequiredError("step_1", "repo_write_file", "high")
    assert hitl.step_id == "step_1"
    assert hitl.risk_level == "high"


def test_core_schemas():
    req = ChatRequest(query="Xin chào", thread_id="t_123")
    assert req.query == "Xin chào"
    assert req.thread_id == "t_123"

    step = StepResult(step_id="step_1", agent="chat", output="Hello", status="completed")
    res = ChatResponse(thread_id="t_123", answer="Hello", steps=[step])
    assert res.thread_id == "t_123"
    assert len(res.steps) == 1
    assert res.steps[0].output == "Hello"

    dec = Decision(approved=True, reason="Acceptable risk")
    assert dec.approved is True


def test_policy_manager():
    policy = get_policy_manager()
    assert policy.get_tool_risk("web_search") == "low"
    assert policy.get_tool_risk("repo_write_file") == "high"
    assert policy.is_approval_required("repo_write_file") is True
    assert policy.is_approval_required("web_search") is False

    allowed = policy.get_agent_tools("coding_agent")
    assert "repo_write_file" in allowed
    assert "code_exec_python" in allowed


def test_singleton_redis_connection_pools():
    from unittest.mock import MagicMock, patch

    from src.agentic.core.redis import (
        close_redis_pools,
        get_async_redis_client,
        get_async_redis_connection_pool,
        get_redis_client,
        get_redis_connection_pool,
    )

    sync_calls: list[tuple[str, MagicMock]] = []
    async_calls: list[tuple[str, MagicMock]] = []

    def _make_sync(url: str, **_kwargs: object) -> MagicMock:
        pool = MagicMock(name=f"sync:{url}")
        sync_calls.append((url, pool))
        return pool

    def _make_async(url: str, **_kwargs: object) -> MagicMock:
        pool = MagicMock(name=f"async:{url}")
        async_calls.append((url, pool))
        return pool

    with (
        patch("redis.ConnectionPool.from_url", side_effect=_make_sync),
        patch("redis.asyncio.ConnectionPool.from_url", side_effect=_make_async),
    ):
        close_redis_pools()

        cache = get_redis_connection_pool("redis://cache-host:6379/0")
        state = get_redis_connection_pool("redis://state-host:6379/0")
        cache_again = get_redis_connection_pool("redis://cache-host:6379/0")

        # Distinct URLs must never alias: HITL nonces and JWT revocations live
        # on the noeviction state instance, not the allkeys-lru cache.
        assert cache is not state
        assert cache is cache_again
        assert [url for url, _ in sync_calls] == [
            "redis://cache-host:6379/0",
            "redis://state-host:6379/0",
        ]

        binary = get_redis_connection_pool(
            "redis://state-host:6379/0", decode_responses=False
        )
        assert binary is not state
        assert len(sync_calls) == 3

        acache = get_async_redis_connection_pool("redis://cache-host:6379/0")
        astate = get_async_redis_connection_pool("redis://state-host:6379/0")
        assert acache is not astate
        assert [url for url, _ in async_calls] == [
            "redis://cache-host:6379/0",
            "redis://state-host:6379/0",
        ]

        with patch("redis.Redis", return_value=MagicMock()) as mock_redis_cls:
            c1 = get_redis_client("redis://state-host:6379/0")
            assert c1 is not None
            mock_redis_cls.assert_called_once_with(connection_pool=state)

        with patch("redis.asyncio.Redis", return_value=MagicMock()) as mock_aredis_cls:
            ac1 = get_async_redis_client("redis://state-host:6379/0")
            assert ac1 is not None
            mock_aredis_cls.assert_called_once_with(connection_pool=astate)

        close_redis_pools()
        cache.disconnect.assert_called_once()
        state.disconnect.assert_called_once()
        binary.disconnect.assert_called_once()
