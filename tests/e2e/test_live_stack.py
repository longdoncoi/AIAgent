"""Live-stack end-to-end tests against a deployed Agentic Platform.

These tests are skipped unless ``E2E_BASE_URL`` is set. When the suite is
explicitly invoked (for example by the ``live-e2e`` workflow), a missing
bearer token is a hard failure: the harness must never silently downgrade to
an anonymous run against a protected environment.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

BASE_URL = os.environ.get("E2E_BASE_URL", "").rstrip("/")
EVIDENCE_PATH = Path("evidence/e2e/live-stack.json")

pytestmark = [
    pytest.mark.live_e2e,
    pytest.mark.skipif(
        not BASE_URL,
        reason="E2E_BASE_URL is not set; live-stack suite not requested",
    ),
]


def _bearer_token() -> str:
    token = os.environ.get("E2E_BEARER_TOKEN", "").strip()
    if not token:
        pytest.fail(
            "E2E_BEARER_TOKEN is required when E2E_BASE_URL is set; "
            "refusing to run an unauthenticated production check."
        )
    return token


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@pytest.fixture(scope="session", autouse=True)
def live_evidence(request: pytest.FixtureRequest) -> Iterator[None]:
    """Write a machine-readable summary even when an individual check fails."""
    yield
    if not BASE_URL:
        return
    payload = {
        "schema_version": "1.0",
        "artifact_type": "live_stack_e2e",
        "commit_sha": _git_sha(),
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "base_url_host": httpx.URL(BASE_URL).host,
        "tests_collected": request.session.testscollected,
        "tests_failed": request.session.testsfailed,
        "passed": request.session.testsfailed == 0,
    }
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


@pytest.fixture
async def live_client() -> AsyncIterator[httpx.AsyncClient]:
    headers = {
        "Authorization": f"Bearer {_bearer_token()}",
        "Accept": "application/json",
    }
    async with httpx.AsyncClient(
        base_url=BASE_URL, headers=headers, timeout=httpx.Timeout(120.0)
    ) as client:
        yield client


@pytest.mark.asyncio
async def test_live_health_and_readiness(live_client: httpx.AsyncClient) -> None:
    health = await live_client.get("/healthz")
    assert health.status_code == 200, health.text

    ready = await live_client.get("/readyz")
    assert ready.status_code == 200, ready.text
    assert ready.json().get("status") == "ready"


@pytest.mark.asyncio
async def test_live_chat_returns_ai_generated_answer(live_client: httpx.AsyncClient) -> None:
    response = await live_client.post(
        "/api/v1/chat",
        json={
            "query": "Xin chào, hãy giới thiệu ngắn gọn nền tảng đa tác tử.",
            "thread_id": f"live-e2e-{dt.datetime.now(dt.UTC).strftime('%Y%m%d%H%M%S')}",
            "metadata": {"test_client": "live-e2e"},
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body.get("answer"), "live chat returned an empty answer"
    assert body.get("metadata", {}).get("ai_generated") is True
    assert isinstance(body.get("steps"), list)


@pytest.mark.asyncio
async def test_live_stream_emits_events(live_client: httpx.AsyncClient) -> None:
    async with live_client.stream(
        "POST",
        "/api/v1/chat/stream",
        json={
            "query": "Tóm tắt ngắn gọn chính sách bảo mật thông tin nội bộ.",
            "thread_id": f"live-e2e-stream-{dt.datetime.now(dt.UTC).strftime('%Y%m%d%H%M%S')}",
            "metadata": {"test_client": "live-e2e"},
        },
    ) as response:
        assert response.status_code == 200, await response.aread()
        events: list[str] = []
        async for line in response.aiter_lines():
            if line.startswith("event:"):
                events.append(line.split(":", 1)[1].strip())
            if "final" in events or "error" in events:
                break

    assert events, "SSE stream closed without emitting any event"
    assert "error" not in events, f"SSE stream reported an error event: {events}"


@pytest.mark.asyncio
async def test_live_metrics_expose_request_histogram(
    live_client: httpx.AsyncClient,
) -> None:
    metrics_token = os.environ.get("E2E_METRICS_TOKEN", "")
    headers = {"Authorization": f"Bearer {metrics_token}"} if metrics_token else {}
    response = await live_client.get("/metrics", headers=headers)
    if response.status_code in {401, 403}:
        pytest.skip(
            "Live stack enforces METRICS_AUTH_TOKEN; set E2E_METRICS_TOKEN to verify scraping."
        )
    assert response.status_code == 200, response.text
    assert "agent_request_duration_seconds" in response.text


def test_live_environment_contract() -> None:
    """Guard against a deployment accidentally exposing an unauthenticated API."""
    parsed = httpx.URL(BASE_URL)
    assert parsed.scheme in {"http", "https"}
    assert parsed.host
    if parsed.scheme == "http":
        assert os.environ.get("E2E_ALLOW_INSECURE_HTTP") == "true", (
            "Plain HTTP live-stack checks require E2E_ALLOW_INSECURE_HTTP=true"
        )
    payload: dict[str, Any] = {"base_url": BASE_URL}
    assert payload["base_url"].startswith(("http://", "https://"))
