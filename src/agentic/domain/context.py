"""Authenticated execution context, principal identity, and retry budgets."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field

from src.agentic.domain.errors import ValidationDomainError

# Federated IDs (e.g. "auth0|123") include '|'.
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.:@\-|]{1,255}$")
_TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9_\-.]{0,63}$")


def validate_identifier(value: str, *, field_name: str = "identifier") -> str:
    """Validate an owner/user/thread identifier against strict safe characters."""
    cleaned = str(value).strip()
    if not cleaned or not _IDENTIFIER_RE.match(cleaned):
        raise ValidationDomainError(f"Invalid {field_name}: {value!r}")
    return cleaned


def validate_tenant_id(value: str) -> str:
    """Normalize and validate a tenant identifier."""
    cleaned = str(value).strip().lower()
    if not cleaned or not _TENANT_RE.match(cleaned):
        raise ValidationDomainError(f"Invalid tenant_id: {value!r}")
    return cleaned


@dataclass(frozen=True)
class Principal:
    """Verified caller identity extracted once from JWT/JWKS or S2S credentials."""

    subject: str
    tenant_id: str
    department: str = ""
    roles: tuple[str, ...] = ()
    token_jti: str | None = None
    is_service: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "subject", validate_identifier(self.subject, field_name="subject"))
        object.__setattr__(self, "tenant_id", validate_tenant_id(self.tenant_id))
        object.__setattr__(self, "department", self.department.strip().lower())
        object.__setattr__(self, "roles", tuple(sorted({r.strip().lower() for r in self.roles if r.strip()})))

    @property
    def is_platform_admin(self) -> bool:
        return "platform_admin" in self.roles

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles or self.is_platform_admin

    @property
    def is_approver(self) -> bool:
        return self.is_admin or "approver" in self.roles or "security_reviewer" in self.roles

    def acl_principals(self, *, include_public: bool = False) -> list[str]:
        """Authoritative ACL principal set (always includes tenant_id)."""
        principals: list[str] = [self.tenant_id, self.subject]
        if self.department:
            principals.append(self.department)
        principals.extend(f"role:{role}" for role in self.roles)
        if include_public:
            principals.append("public")
        return list(dict.fromkeys(principals))


class RetryBudget:
    """Thread-safe shared retry budget preventing multiplicative retry storms."""

    def __init__(self, max_retries: int = 3) -> None:
        self._max_retries = max(0, max_retries)
        self._used = 0
        self._lock = threading.Lock()

    def try_consume(self) -> bool:
        with self._lock:
            if self._used >= self._max_retries:
                return False
            self._used += 1
            return True

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self._max_retries - self._used)


@dataclass(frozen=True)
class ExecutionContext:
    """Immutable verified context propagated across graph, agents, tools, and logs."""

    principal: Principal
    request_id: str
    turn_id: str
    thread_id: str
    agent_name: str = "supervisor"
    deadline_monotonic: float | None = None
    retry_budget: RetryBudget = field(default_factory=lambda: RetryBudget(max_retries=3))
    approved_args_digests: frozenset[str] = frozenset()
    approval_grant_token: str | None = None

    @property
    def tenant_id(self) -> str:
        return self.principal.tenant_id

    @property
    def owner_id(self) -> str:
        return self.principal.subject

    def remaining_seconds(self, *, fallback: float = 60.0) -> float:
        if self.deadline_monotonic is None:
            return fallback
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def is_expired(self) -> bool:
        return self.deadline_monotonic is not None and time.monotonic() >= self.deadline_monotonic

    def cost_tags(self, environment: str) -> dict[str, str]:
        return {
            "client_id": self.principal.tenant_id,
            "department": self.principal.department or "unknown",
            "env": environment.strip().lower() or "development",
            "agent": self.agent_name,
        }


_EXECUTION_CONTEXT: ContextVar[ExecutionContext | None] = ContextVar(
    "agentic_execution_context", default=None
)


def get_execution_context() -> ExecutionContext | None:
    return _EXECUTION_CONTEXT.get()


def reset_execution_context(token: Token[ExecutionContext | None]) -> None:
    _EXECUTION_CONTEXT.reset(token)


@contextmanager
def bind_execution_context(ctx: ExecutionContext) -> Iterator[ExecutionContext]:
    """Bind ExecutionContext for the current coroutine/thread with guaranteed reset."""
    token = _EXECUTION_CONTEXT.set(ctx)
    try:
        yield ctx
    finally:
        _EXECUTION_CONTEXT.reset(token)
