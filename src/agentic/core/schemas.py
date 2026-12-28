"""Core Pydantic data schemas used across all system layers."""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

_MAX_REQUEST_METADATA_KEYS = 64
_MAX_REQUEST_METADATA_BYTES = 16 * 1024
# The HITL resume path carries the exact approved tool call (including its
# arguments) inside metadata. That grant-bound field is exempt from the base
# metadata budget but gets a dedicated cap so generated code/patch arguments
# do not silently drop a valid approval on size alone.
_MAX_APPROVED_TOOL_CALL_BYTES = 512 * 1024
_METADATA_KEY_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")


def _metadata_size(value: object, label: str) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False, default=str).encode("utf-8"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be JSON serializable") from exc


def validate_request_metadata(
    value: dict[str, object], *, allow_approved_tool_call: bool = False
) -> dict[str, object]:
    """Bound request metadata before it can reach checkpoints, prompts, or logs.

    Only the A2A execution path may opt into the dedicated budget for the
    HITL ``approved_tool_call`` field; user/chat metadata keeps the 16 KiB
    ceiling for every field.
    """
    if len(value) > _MAX_REQUEST_METADATA_KEYS:
        raise ValueError(f"metadata cannot contain more than {_MAX_REQUEST_METADATA_KEYS} keys")
    for key in value:
        if not isinstance(key, str) or (
            key not in {"_identity", "_auth_envelope"}
            and not _METADATA_KEY_PATTERN.fullmatch(key)
        ):
            raise ValueError("metadata keys must be short alphanumeric names")
    base = (
        {key: item for key, item in value.items() if key != "approved_tool_call"}
        if allow_approved_tool_call
        else value
    )
    if _metadata_size(base, "metadata") > _MAX_REQUEST_METADATA_BYTES:
        raise ValueError(
            f"metadata cannot exceed {_MAX_REQUEST_METADATA_BYTES} UTF-8 bytes"
        )
    approved = value.get("approved_tool_call")
    if (
        allow_approved_tool_call
        and approved is not None
        and _metadata_size(approved, "approved_tool_call")
        > _MAX_APPROVED_TOOL_CALL_BYTES
    ):
        raise ValueError(
            "approved_tool_call cannot exceed "
            f"{_MAX_APPROVED_TOOL_CALL_BYTES} UTF-8 bytes"
        )
    return value


class ChatRequest(BaseModel):
    """User incoming chat request."""

    query: str = Field(..., max_length=50000, description="User query or instruction")
    thread_id: str | None = Field(
        default=None, max_length=128, description="Conversation session ID for checkpointing"
    )
    user_id: str | None = Field(default="default_user", max_length=128, description="Identifier of the requester")
    stream: bool = Field(default=True, description="Whether to stream response via SSE")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Custom request metadata")

    _validate_metadata = field_validator("metadata")(validate_request_metadata)


class StepResult(BaseModel):
    """Result of an individual plan step execution."""

    step_id: str
    agent: str
    output: str
    status: Literal["completed", "failed", "pending", "running", "interrupted"] = "completed"
    error: str | None = None
    duration_seconds: float = 0.0


class ChatResponse(BaseModel):
    """Final response returned to caller."""

    thread_id: str
    answer: str
    steps: list[StepResult] = Field(default_factory=list)
    requires_approval: bool = False
    pending_approval_step: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SSEEvent(BaseModel):
    """Server-Sent Event payload."""

    event: Literal[
        "start",
        "queued",
        "plan",
        "step_start",
        "step_progress",
        "step_complete",
        "safety_flag",
        "hitl_required",
        "reflection",
        "token",
        "final",
        "error",
    ]
    data: dict[str, Any]


class Decision(BaseModel):
    """Human decision payload for approval checkpoints."""

    approved: bool = Field(..., description="Whether the action is approved or rejected")
    reason: str | None = Field(default=None, description="Feedback or rejection rationale")
    modified_input: str | None = Field(default=None, description="Optional modified instruction")
    fingerprint: str | None = Field(
        default=None,
        description="Exact step fingerprint displayed in the approval request",
    )
    args_digest: str | None = Field(
        default=None,
        description="Exact approved tool-arguments digest, when a tool call is pending",
    )
    turn_id: str | None = Field(
        default=None,
        description="Conversation turn bound to this approval",
    )


class ApprovalRequest(BaseModel):
    """Payload to resume a suspended HITL execution."""

    thread_id: str
    step_id: str
    decision: Decision


class ApprovalResponse(BaseModel):
    """Acknowledgement of approval decision."""

    thread_id: str
    status: Literal["resumed", "aborted"]
    message: str
    final_answer: str | None = None
    requires_approval: bool = False
    pending_approval_step: str | None = None
    job_id: str | None = None


class ChatJobSubmitResponse(BaseModel):
    """Immediate acknowledgement for queued async chat execution (202 Accepted)."""

    job_id: str
    thread_id: str
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    queue_position: int = Field(default=0, ge=0)
    status_url: str


class ChatJobStatusResponse(BaseModel):
    """Status and result payload for a queued async chat job."""

    job_id: str
    thread_id: str
    status: Literal["queued", "running", "completed", "failed"]
    queue_position: int = Field(default=0, ge=0)
    result: ChatResponse | None = None
    error: str | None = None
    created_at: float
    updated_at: float
