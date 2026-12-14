"""Structured execution event model for Scooper observability.

Every event emitted during an agent execution is a frozen Pydantic model
that carries a consistent set of correlation fields plus event-specific
metadata.  Events are designed to be:

- Serialisable to JSON (all fields are JSON-compatible types).
- Safe to log by default (no API keys, model prompts, or tool arguments
  are included in any event unless explicitly enabled by the caller).
- Self-contained: each event can be understood without reading other events.

Event type taxonomy
-------------------
execution.*    — Lifecycle of a single agent execution.
model.*        — Model request/response within an execution.
tool.*         — A tool call and its outcome.
tool.permission.* — Permission-check decisions for a tool call.
tool.approval.* — Human/automated approval decisions for a tool call.
"""

from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Shared base
# ---------------------------------------------------------------------------


def _utcnow() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    """Return a new short random identifier (hex, 16 chars)."""
    return uuid4().hex[:16]


class BaseEvent(BaseModel):
    """Fields present on every event.

    Attributes:
        event_id:     Unique identifier for this event instance.
        event_type:   Dot-separated type string (e.g. ``execution.started``).
        execution_id: Identifier for the agent execution that produced the event.
                      All events from one ``executor.execute()`` call share this ID.
        session_id:   Persistent session identifier when available (None otherwise).
        agent_name:   Name of the executing agent.
        timestamp:    UTC ISO-8601 timestamp when the event was created.
    """

    event_id: str = Field(default_factory=_new_id)
    event_type: str
    execution_id: str
    session_id: str | None = None
    agent_name: str
    timestamp: str = Field(default_factory=_utcnow)

    model_config = {"frozen": True}


# ---------------------------------------------------------------------------
# Execution lifecycle
# ---------------------------------------------------------------------------


class ExecutionStartedEvent(BaseEvent):
    """Emitted when an execution begins.

    Attributes:
        max_iterations: Upper bound on model iterations for this execution.
        resumed:        True when execution starts from an existing session history.
    """

    event_type: Literal["execution.started"] = "execution.started"
    max_iterations: int
    resumed: bool = False


class ExecutionCompletedEvent(BaseEvent):
    """Emitted when an execution finishes successfully.

    Attributes:
        iterations:      Number of model iterations performed.
        tool_calls_made: Total tool calls executed in this run.
        duration_ms:     Wall-clock duration in milliseconds (best-effort).
        token_count:     Token count from the final model response, if reported.
    """

    event_type: Literal["execution.completed"] = "execution.completed"
    iterations: int
    tool_calls_made: int
    duration_ms: float | None = None
    token_count: int | None = None


class ExecutionFailedEvent(BaseEvent):
    """Emitted when an execution stops due to an error.

    Attributes:
        stop_reason:     Machine-readable reason (e.g. ``"error"``,
                         ``"max_iterations"``, ``"tool_limit_exceeded"``,
                         ``"tool_permission_denied"``).
        iterations:      Number of iterations completed before failure.
        tool_calls_made: Tool calls completed before failure.
        duration_ms:     Wall-clock duration in milliseconds (best-effort).
        error_type:      Python exception class name (e.g. ``"ToolPermissionDeniedError"``).
        error_summary:   Short, non-sensitive summary of the error.  Truncated
                         to 200 characters; never includes argument values or
                         model content.
    """

    event_type: Literal["execution.failed"] = "execution.failed"
    stop_reason: str
    iterations: int
    tool_calls_made: int
    duration_ms: float | None = None
    error_type: str | None = None
    error_summary: str | None = None


class ExecutionCancelledEvent(BaseEvent):
    """Emitted when an execution is cancelled via asyncio.CancelledError.

    Attributes:
        iterations:      Number of iterations completed before cancellation.
        tool_calls_made: Tool calls completed before cancellation.
        duration_ms:     Wall-clock duration in milliseconds (best-effort).
    """

    event_type: Literal["execution.cancelled"] = "execution.cancelled"
    iterations: int
    tool_calls_made: int
    duration_ms: float | None = None


class ExecutionTimedOutEvent(BaseEvent):
    """Emitted when execution is stopped because the wall-clock timeout expired.

    Attributes:
        timeout_s:       The configured timeout value in seconds.
        iterations:      Iterations completed before the timeout.
        tool_calls_made: Tool calls completed before the timeout.
        duration_ms:     Actual elapsed time in milliseconds.
    """

    event_type: Literal["execution.timed_out"] = "execution.timed_out"
    timeout_s: float
    iterations: int
    tool_calls_made: int
    duration_ms: float | None = None


# ---------------------------------------------------------------------------
# Model interactions
# ---------------------------------------------------------------------------


class ModelRequestStartedEvent(BaseEvent):
    """Emitted immediately before a model provider ``generate()`` call.

    Attributes:
        iteration:         The 1-based loop iteration index.
        messages_in_context: Number of messages sent to the model.
    """

    event_type: Literal["model.request.started"] = "model.request.started"
    iteration: int
    messages_in_context: int


class ModelRequestCompletedEvent(BaseEvent):
    """Emitted after a successful model provider ``generate()`` call.

    Attributes:
        iteration:     The 1-based loop iteration index.
        response_type: ``"text"`` or ``"tool_calls"``.
        finish_reason: Provider-reported finish reason.
        token_count:   Token count from the response, if reported.
        duration_ms:   Time spent waiting for the model, in milliseconds.
        tool_call_count: Number of tool calls requested (0 for text responses).
        attempt:       Which attempt this was (1 = first attempt, 2+ = retry).
    """

    event_type: Literal["model.request.completed"] = "model.request.completed"
    iteration: int
    response_type: str
    finish_reason: str
    token_count: int | None = None
    duration_ms: float | None = None
    tool_call_count: int = 0
    attempt: int = 1


class ModelRequestFailedEvent(BaseEvent):
    """Emitted when a model provider ``generate()`` call fails (before any retry).

    Attributes:
        iteration:     The 1-based loop iteration index.
        attempt:       Which attempt just failed (1 = first try).
        error_type:    Python exception class name.
        error_summary: Short, non-sensitive error description (≤200 chars).
        will_retry:    True if another attempt will be made.
        delay_s:       Seconds the executor will sleep before the next attempt
                       (0.0 when ``will_retry`` is False).
    """

    event_type: Literal["model.request.failed"] = "model.request.failed"
    iteration: int
    attempt: int
    error_type: str
    error_summary: str
    will_retry: bool
    delay_s: float = 0.0


# ---------------------------------------------------------------------------
# Tool lifecycle
# ---------------------------------------------------------------------------


class ToolCallRequestedEvent(BaseEvent):
    """Emitted when the model requests a tool call, before any enforcement.

    Attributes:
        tool_call_id: The model-assigned identifier for this call.
        tool_name:    Name of the requested tool.
        argument_keys: Sorted list of argument *keys* (never values) for
                       structural tracing without exposing sensitive data.
    """

    event_type: Literal["tool.call.requested"] = "tool.call.requested"
    tool_call_id: str
    tool_name: str
    argument_keys: list[str] = Field(default_factory=list)


class ToolCallStartedEvent(BaseEvent):
    """Emitted immediately before tool execution (after all permission checks pass).

    Attributes:
        tool_call_id:   The model-assigned identifier for this call.
        tool_name:      Name of the tool being executed.
        call_number:    Sequence number within this execution (1-based).
    """

    event_type: Literal["tool.call.started"] = "tool.call.started"
    tool_call_id: str
    tool_name: str
    call_number: int


class ToolCallCompletedEvent(BaseEvent):
    """Emitted after a tool execution completes successfully.

    Attributes:
        tool_call_id: The model-assigned identifier for this call.
        tool_name:    Name of the tool.
        call_number:  Sequence number within this execution (1-based).
        success:      Whether ``ToolResult.success`` was True.
        duration_ms:  Wall-clock execution time in milliseconds.
    """

    event_type: Literal["tool.call.completed"] = "tool.call.completed"
    tool_call_id: str
    tool_name: str
    call_number: int
    success: bool
    duration_ms: float


class ToolCallFailedEvent(BaseEvent):
    """Emitted when a tool execution raises an exception (not a permission error).

    These are ordinary tool errors (ToolNotFoundError, ToolValidationError,
    ToolExecutionError) that are returned to the model as error messages.
    They do *not* stop the overall execution.

    Attributes:
        tool_call_id:  The model-assigned identifier for this call.
        tool_name:     Name of the tool.
        call_number:   Sequence number within this execution (1-based).
        error_type:    Python exception class name.
        error_summary: Short, non-sensitive error description (≤200 chars).
        duration_ms:   Time elapsed before the error, in milliseconds.
    """

    event_type: Literal["tool.call.failed"] = "tool.call.failed"
    tool_call_id: str
    tool_name: str
    call_number: int
    error_type: str
    error_summary: str
    duration_ms: float


# ---------------------------------------------------------------------------
# Permission events
# ---------------------------------------------------------------------------


class ToolPermissionGrantedEvent(BaseEvent):
    """Emitted when a tool passes the permission policy check.

    Attributes:
        tool_call_id: The model-assigned identifier for this call.
        tool_name:    Name of the tool.
    """

    event_type: Literal["tool.permission.granted"] = "tool.permission.granted"
    tool_call_id: str
    tool_name: str


class ToolPermissionDeniedEvent(BaseEvent):
    """Emitted when a tool is blocked by the permission policy.

    **This event is emitted *before* the exception is raised**, so it is
    guaranteed to be recorded even if the event sink errors.

    Attributes:
        tool_call_id: The model-assigned identifier for this call.
        tool_name:    Name of the tool.
        denial_reason: One of ``"denylist"``, ``"not_in_allowlist"``,
                       ``"approval_required_no_handler"``,
                       ``"approval_denied"``, ``"approval_callback_error"``,
                       ``"execution_limit_exceeded"``.
    """

    event_type: Literal["tool.permission.denied"] = "tool.permission.denied"
    tool_call_id: str
    tool_name: str
    denial_reason: str


# ---------------------------------------------------------------------------
# Approval events
# ---------------------------------------------------------------------------


class ToolApprovalRequestedEvent(BaseEvent):
    """Emitted when a tool that requires approval triggers the approval callback.

    Attributes:
        tool_call_id: The model-assigned identifier for this call.
        tool_name:    Name of the tool.
    """

    event_type: Literal["tool.approval.requested"] = "tool.approval.requested"
    tool_call_id: str
    tool_name: str


class ToolApprovalGrantedEvent(BaseEvent):
    """Emitted when approval is granted for a tool execution.

    Attributes:
        tool_call_id: The model-assigned identifier for this call.
        tool_name:    Name of the tool.
    """

    event_type: Literal["tool.approval.granted"] = "tool.approval.granted"
    tool_call_id: str
    tool_name: str


class ToolApprovalDeniedEvent(BaseEvent):
    """Emitted when approval is explicitly denied or the callback raises.

    Attributes:
        tool_call_id:  The model-assigned identifier for this call.
        tool_name:     Name of the tool.
        denial_reason: ``"callback_returned_false"`` or
                       ``"callback_raised_exception"``.
    """

    event_type: Literal["tool.approval.denied"] = "tool.approval.denied"
    tool_call_id: str
    tool_name: str
    denial_reason: str


# ---------------------------------------------------------------------------
# Streaming events
# ---------------------------------------------------------------------------


class StreamStartedEvent(BaseEvent):
    """Emitted when a streaming response begins.

    Attributes:
        iteration: The 1-based model loop iteration index.
    """

    event_type: Literal["stream.started"] = "stream.started"
    iteration: int


class StreamChunkEvent(BaseEvent):
    """Emitted for each non-empty text chunk received from the stream.

    Attributes:
        iteration:    The 1-based model loop iteration index.
        chunk_index:  0-based index of this chunk within the stream.
        content_len:  Length of the chunk content in characters.
                      The content itself is never included for privacy.
    """

    event_type: Literal["stream.chunk"] = "stream.chunk"
    iteration: int
    chunk_index: int
    content_len: int


class StreamCompletedEvent(BaseEvent):
    """Emitted when a stream finishes successfully (done=True received).

    Attributes:
        iteration:   The 1-based model loop iteration index.
        total_chunks: Total number of content chunks delivered.
        total_chars:  Total character count across all chunks.
        response_type: ``"text"`` or ``"tool_calls"``.
        finish_reason: Provider-reported finish reason.
    """

    event_type: Literal["stream.completed"] = "stream.completed"
    iteration: int
    total_chunks: int
    total_chars: int
    response_type: str
    finish_reason: str


class StreamErrorEvent(BaseEvent):
    """Emitted when a stream fails mid-flight.

    Attributes:
        iteration:     The 1-based model loop iteration index.
        error_type:    Python exception class name.
        error_summary: Short, non-sensitive description (≤200 chars).
    """

    event_type: Literal["stream.error"] = "stream.error"
    iteration: int
    error_type: str
    error_summary: str


# ---------------------------------------------------------------------------
# Union type for type-checking event sinks
# ---------------------------------------------------------------------------

ScooperEvent = (
    ExecutionStartedEvent
    | ExecutionCompletedEvent
    | ExecutionFailedEvent
    | ExecutionCancelledEvent
    | ExecutionTimedOutEvent
    | ModelRequestStartedEvent
    | ModelRequestCompletedEvent
    | ModelRequestFailedEvent
    | ToolCallRequestedEvent
    | ToolCallStartedEvent
    | ToolCallCompletedEvent
    | ToolCallFailedEvent
    | ToolPermissionGrantedEvent
    | ToolPermissionDeniedEvent
    | ToolApprovalRequestedEvent
    | ToolApprovalGrantedEvent
    | ToolApprovalDeniedEvent
    | StreamStartedEvent
    | StreamChunkEvent
    | StreamCompletedEvent
    | StreamErrorEvent
)

__all__ = [
    "BaseEvent",
    "ScooperEvent",
    # Execution
    "ExecutionStartedEvent",
    "ExecutionCompletedEvent",
    "ExecutionFailedEvent",
    "ExecutionCancelledEvent",
    "ExecutionTimedOutEvent",
    # Model
    "ModelRequestStartedEvent",
    "ModelRequestCompletedEvent",
    "ModelRequestFailedEvent",
    # Tool lifecycle
    "ToolCallRequestedEvent",
    "ToolCallStartedEvent",
    "ToolCallCompletedEvent",
    "ToolCallFailedEvent",
    # Permission
    "ToolPermissionGrantedEvent",
    "ToolPermissionDeniedEvent",
    # Approval
    "ToolApprovalRequestedEvent",
    "ToolApprovalGrantedEvent",
    "ToolApprovalDeniedEvent",
    # Streaming
    "StreamStartedEvent",
    "StreamChunkEvent",
    "StreamCompletedEvent",
    "StreamErrorEvent",
]
