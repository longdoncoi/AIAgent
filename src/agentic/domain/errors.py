"""Typed domain errors mapped cleanly to RFC 9457 HTTP Problem Details."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DomainError(Exception):
    """Base error carrying an HTTP-ready status code and stable problem code."""

    message: str
    code: str = "internal_error"
    status_code: int = 500
    detail: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Exception.__init__(self, self.message)

    def to_problem(self, *, instance: str | None = None, request_id: str | None = None) -> dict[str, object]:
        """Serialize as RFC 9457 Problem Details JSON payload."""
        payload: dict[str, object] = {
            "type": f"https://agentic-platform.local/problems/{self.code}",
            "title": self.code.replace("_", " ").title(),
            "status": self.status_code,
            "detail": self.message,
        }
        if instance:
            payload["instance"] = instance
        if request_id:
            payload["request_id"] = request_id
        if self.detail:
            payload["meta"] = dict(self.detail)
        return payload


class ConfigurationError(DomainError):
    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message, code="configuration_error", status_code=500, detail=detail)


class ValidationDomainError(DomainError):
    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message, code="validation_error", status_code=422, detail=detail)


class AuthenticationError(DomainError):
    def __init__(self, message: str = "Authentication required", **detail: object) -> None:
        super().__init__(message, code="authentication_error", status_code=401, detail=detail)


class AuthorizationError(DomainError):
    def __init__(self, message: str = "Forbidden", **detail: object) -> None:
        super().__init__(message, code="authorization_error", status_code=403, detail=detail)


class NotFoundError(DomainError):
    def __init__(self, message: str = "Resource not found", **detail: object) -> None:
        super().__init__(message, code="not_found", status_code=404, detail=detail)


class ConflictError(DomainError):
    def __init__(self, message: str = "Resource conflict", **detail: object) -> None:
        super().__init__(message, code="conflict", status_code=409, detail=detail)


class RateLimitError(DomainError):
    def __init__(self, message: str = "Rate limit exceeded", **detail: object) -> None:
        super().__init__(message, code="rate_limit_exceeded", status_code=429, detail=detail)


class BudgetExceededError(DomainError):
    def __init__(self, message: str = "Model budget exceeded", **detail: object) -> None:
        super().__init__(message, code="budget_exceeded", status_code=429, detail=detail)


class QueueFullError(DomainError):
    def __init__(self, message: str = "Execution queue is full", **detail: object) -> None:
        super().__init__(message, code="queue_full", status_code=503, detail=detail)


class ServiceUnavailableError(DomainError):
    def __init__(self, message: str = "Service temporarily unavailable", **detail: object) -> None:
        super().__init__(message, code="service_unavailable", status_code=503, detail=detail)


class TimeoutDomainError(DomainError):
    def __init__(self, message: str = "Operation timed out", **detail: object) -> None:
        super().__init__(message, code="timeout", status_code=504, detail=detail)


class GuardrailViolationError(DomainError):
    def __init__(self, message: str, *, category: str = "policy", **detail: object) -> None:
        meta: dict[str, object] = {"category": category, **detail}
        super().__init__(message, code="guardrail_violation", status_code=400, detail=meta)


class ApprovalRequiredError(DomainError):
    """Control-flow error signalling a high-risk tool call requires HITL approval."""

    def __init__(
        self,
        tool_name: str,
        tool_args: dict[str, object],
        *,
        reason: str = "approval_required",
        step_id: str | None = None,
        args_digest: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.tool_args = dict(tool_args)
        self.reason = reason
        self.step_id = step_id
        self.args_digest = args_digest
        super().__init__(
            f"Approval required for tool '{tool_name}'",
            code="approval_required",
            status_code=202,
            detail={"tool_name": tool_name, "reason": reason},
        )


class ApprovalDeniedError(DomainError):
    def __init__(self, message: str = "Tool approval denied", **detail: object) -> None:
        super().__init__(message, code="approval_denied", status_code=403, detail=detail)
