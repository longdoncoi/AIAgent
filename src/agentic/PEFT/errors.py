"""Typed errors mapped to RFC 9457 Problem Details responses."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PEFTServiceError(Exception):
    """Base error carrying an HTTP status code and stable problem URI code."""

    message: str
    code: str = "peft_internal_error"
    status_code: int = 500
    detail: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        Exception.__init__(self, self.message)

    def to_problem(
        self, *, instance: str | None = None, request_id: str | None = None
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "type": f"https://agentic-platform.local/problems/peft/{self.code}",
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


class PEFTValidationError(PEFTServiceError):
    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message, code="validation_error", status_code=422, detail=detail)


class PEFTAuthenticationError(PEFTServiceError):
    def __init__(self, message: str = "Authentication required", **detail: object) -> None:
        super().__init__(message, code="authentication_error", status_code=401, detail=detail)


class PEFTAuthorizationError(PEFTServiceError):
    def __init__(self, message: str = "Insufficient permissions", **detail: object) -> None:
        super().__init__(message, code="authorization_error", status_code=403, detail=detail)


class PEFTNotFoundError(PEFTServiceError):
    def __init__(self, message: str = "Resource not found", **detail: object) -> None:
        super().__init__(message, code="not_found", status_code=404, detail=detail)


class PEFTConflictError(PEFTServiceError):
    def __init__(self, message: str = "Resource conflict", **detail: object) -> None:
        super().__init__(message, code="conflict", status_code=409, detail=detail)


class PEFTQueueFullError(PEFTServiceError):
    def __init__(self, message: str = "Training queue is full", **detail: object) -> None:
        super().__init__(message, code="queue_full", status_code=503, detail=detail)


class PEFTCapabilityError(PEFTServiceError):
    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message, code="capability_unavailable", status_code=501, detail=detail)


class PEFTJobCancelledError(PEFTServiceError):
    def __init__(self, message: str = "Job was cancelled", **detail: object) -> None:
        super().__init__(message, code="job_cancelled", status_code=409, detail=detail)


class PEFTSecurityError(PEFTServiceError):
    def __init__(self, message: str, **detail: object) -> None:
        super().__init__(message, code="security_violation", status_code=403, detail=detail)


class PEFTRateLimitError(PEFTServiceError):
    def __init__(
        self, message: str = "Rate limit exceeded", *, retry_after_seconds: int = 1, **detail: object
    ) -> None:
        super().__init__(
            message,
            code="rate_limit_exceeded",
            status_code=429,
            detail={"retry_after_seconds": retry_after_seconds, **detail},
        )


class PEFTServiceUnavailableError(PEFTServiceError):
    def __init__(self, message: str = "Service temporarily unavailable", **detail: object) -> None:
        super().__init__(message, code="service_unavailable", status_code=503, detail=detail)
