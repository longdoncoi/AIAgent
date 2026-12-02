"""Regression tests for authenticated Prometheus scrape endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.agentic.api.routes.health import router
from src.agentic.core.config import Settings

_TOKEN = "metrics-scrape-token-0123456789abcdef"


@pytest.fixture
def metrics_client() -> Iterator[TestClient]:
    app = FastAPI()
    app.include_router(router)
    yield TestClient(app)


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "environment": "test",
        "enable_prometheus": True,
        "metrics_auth_token": None,
    }
    base.update(overrides)
    return Settings.model_construct(**base)


def test_metrics_is_open_in_test_environment_without_token(
    metrics_client: TestClient,
) -> None:
    with patch(
        "src.agentic.api.routes.health.get_settings", return_value=_settings()
    ):
        assert metrics_client.get("/metrics").status_code == 200


def test_metrics_requires_configured_bearer_token(
    metrics_client: TestClient,
) -> None:
    settings = _settings(metrics_auth_token=_TOKEN)
    with patch(
        "src.agentic.api.routes.health.get_settings", return_value=settings
    ):
        missing = metrics_client.get("/metrics")
        assert missing.status_code == 401
        assert missing.headers["www-authenticate"] == "Bearer"

        wrong_scheme = metrics_client.get(
            "/metrics", headers={"Authorization": f"Basic {_TOKEN}"}
        )
        assert wrong_scheme.status_code == 401

        wrong_token = metrics_client.get(
            "/metrics", headers={"Authorization": "Bearer not-the-real-token"}
        )
        assert wrong_token.status_code == 401

        allowed = metrics_client.get(
            "/metrics", headers={"Authorization": f"Bearer {_TOKEN}"}
        )
        assert allowed.status_code == 200
        assert "text/plain" in allowed.headers["content-type"]


def test_metrics_fails_closed_in_strict_environment_without_token(
    metrics_client: TestClient,
) -> None:
    with patch(
        "src.agentic.api.routes.health.get_settings",
        return_value=_settings(environment="production"),
    ):
        response = metrics_client.get("/metrics")
    assert response.status_code == 403
    assert "METRICS_AUTH_TOKEN" in response.json()["detail"]


def test_metrics_returns_404_when_prometheus_disabled(
    metrics_client: TestClient,
) -> None:
    with patch(
        "src.agentic.api.routes.health.get_settings",
        return_value=_settings(enable_prometheus=False),
    ):
        assert metrics_client.get("/metrics").status_code == 404


def test_metrics_token_must_be_non_trivial() -> None:
    with pytest.raises(ValidationError, match="at least 16 characters"):
        Settings(environment="test", metrics_auth_token="short")
    with pytest.raises(ValidationError, match="cannot be blank"):
        Settings(environment="test", metrics_auth_token="   ")
