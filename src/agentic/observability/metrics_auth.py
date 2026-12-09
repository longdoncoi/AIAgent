"""Authentication policy shared by Prometheus scrape endpoints.

Metrics expose tenant identifiers, model aliases and traffic volumes, so the
scrape surface must never be public. Prometheus scrapers authenticate with a
dedicated ``METRICS_AUTH_TOKEN``. Strict environments fail closed when the token
is absent instead of silently serving metrics to anyone who can reach the port
(the mesh AuthorizationPolicy remains the primary control, this is defence in
depth for direct/port-forward access).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from src.agentic.core.config import Settings, is_strict_env

_METRICS_CHALLENGE = {"WWW-Authenticate": "Bearer"}


@dataclass(frozen=True)
class MetricsAuthDecision:
    """Outcome of a scrape-authorization check."""

    allowed: bool
    status_code: int = 200
    detail: str = ""
    challenge: bool = False

    @property
    def headers(self) -> dict[str, str]:
        return dict(_METRICS_CHALLENGE) if self.challenge else {}


def authorize_metrics_request(
    authorization: str | None, settings: Settings
) -> MetricsAuthDecision:
    """Decide whether a scrape request may read the Prometheus registry."""
    configured = (settings.metrics_auth_token or "").strip()
    if configured:
        scheme, _, credentials = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(
            credentials.strip().encode("utf-8"), configured.encode("utf-8")
        ):
            return MetricsAuthDecision(
                allowed=False,
                status_code=401,
                detail="Invalid or missing metrics bearer token.",
                challenge=True,
            )
        return MetricsAuthDecision(allowed=True)
    if is_strict_env(settings):
        return MetricsAuthDecision(
            allowed=False,
            status_code=403,
            detail="Metrics scraping requires METRICS_AUTH_TOKEN in strict environments.",
        )
    return MetricsAuthDecision(allowed=True)
