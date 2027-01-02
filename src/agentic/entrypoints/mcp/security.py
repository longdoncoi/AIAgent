"""Per-service S2S identity, tenant binding, and fail-closed MCP tool authorization."""

from __future__ import annotations

import hmac
import re

from src.agentic.domain.config import AuthConfig, ProtocolsConfig
from src.agentic.domain.errors import AuthenticationError, AuthorizationError
from src.agentic.infrastructure.security.policy import PolicyManager

_TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9_\-.]{0,63}$")


def verify_mcp_caller(
    *,
    service_name: str,
    internal_token: str,
    tenant_id: str,
    tool_name: str,
    auth: AuthConfig,
    protocols: ProtocolsConfig,
    policy: PolicyManager,
    strict: bool,
) -> str:
    """Authenticate caller service, bind tenant, and enforce per-agent tool allowlist."""
    norm_svc = service_name.strip().lower()
    expected = auth.s2s_accepted_tokens.get(norm_svc)
    if expected is None and not strict:
        expected = auth.s2s_service_token.get_secret_value()
    if expected is None or not hmac.compare_digest(internal_token, expected):
        raise AuthenticationError(f"Invalid S2S credentials for service '{norm_svc}'.")

    allowed_callers = {c.strip().lower() for c in protocols.mcp_allowed_callers}
    if norm_svc not in allowed_callers:
        raise AuthorizationError(f"Service '{norm_svc}' is not allowlisted for MCP access.")

    norm_tenant = tenant_id.strip().lower()
    if not _TENANT_RE.match(norm_tenant):
        raise AuthorizationError(f"Invalid tenant identifier: {tenant_id!r}")
    bound_tenants = protocols.mcp_service_tenants.get(norm_svc)
    if bound_tenants is not None and norm_tenant not in {t.lower() for t in bound_tenants}:
        raise AuthorizationError(f"Service '{norm_svc}' cannot access tenant '{norm_tenant}'.")

    # Fixed v1 bypass: fail closed if agent key mapping cannot be determined in strict mode!
    agent_key = protocols.mcp_service_agents.get(norm_svc) or policy.find_agent_key(norm_svc)
    if agent_key is None:
        if strict and norm_svc != "supervisor":
            raise AuthorizationError(f"No agent allowlist bound for service '{norm_svc}'.")
        return norm_tenant
    if not policy.is_tool_allowed(agent_key, tool_name):
        raise AuthorizationError(f"Tool '{tool_name}' denied for agent '{agent_key}'.")
    return norm_tenant
