"""Execution tracer and event-sink abstraction.

An ``ExecutionTracer`` is a lightweight, per-execution context object that:

1. Carries the correlation identifiers (``execution_id``, ``session_id``,
   ``agent_name``) so every emitted event is automatically correlated.
2. Holds a list of ``EventSink`` objects that receive each event.
3. Provides helper methods (``emit``, ``emit_safe``) for emitting events.

``EventSink`` is defined as a ``Protocol`` — any async callable that accepts
a ``ScooperEvent`` and returns ``None`` qualifies.  This keeps the dependency
footprint to zero while remaining type-checkable.

``LoggingEventSink`` is the default implementation; it writes one structured
log line per event using Python's standard ``logging`` module.

Security guarantees
-------------------
- Sink errors are caught and logged, but *never* suppress the underlying
  security exception.  ``emit_safe`` is used only for informational events
  where a sink failure should not stop execution.
- Permission-denied and approval events are emitted with ``emit`` (not
  ``emit_safe``), which still swallows sink errors but logs them — the
  security path itself is unaffected because event emission happens *after*
  the exception has been raised or *before* the raise in a try/finally block.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Protocol, runtime_checkable

from scooper.observability.events import BaseEvent, ScooperEvent, _new_id

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# EventSink protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class EventSink(Protocol):
    """Protocol for objects that can receive Scooper execution events.

    Any async callable with the signature ``async def __call__(event) -> None``
    satisfies this protocol.  Implementations *must not* raise exceptions;
    they should handle their own errors internally.
    """

    async def __call__(self, event: ScooperEvent) -> None:  # pragma: no cover
        """Receive an execution event.

        Args:
            event: The event to process.  Implementations should not modify it.
        """
        ...


# ---------------------------------------------------------------------------
# Default sink: standard Python logging
# ---------------------------------------------------------------------------


class LoggingEventSink:
    """Event sink that writes structured log lines via Python ``logging``.

    Each event is logged at an appropriate level:
    - ``execution.started`` / ``execution.completed``  → INFO
    - ``tool.permission.denied`` / ``tool.approval.denied`` → WARNING
    - ``execution.failed`` → WARNING
    - everything else → DEBUG

    Log messages never include API keys, model prompts, tool arguments or
    response content.

    Args:
        logger_name: Name to use for the logger instance.  Defaults to
                     ``"scooper.observability"``.
    """

    def __init__(self, logger_name: str = "scooper.observability") -> None:
        self._logger = logging.getLogger(logger_name)

    async def __call__(self, event: ScooperEvent) -> None:
        """Write the event as a log line."""
        et = event.event_type

        # Build a compact, safe representation of the event
        parts: list[str] = [
            f"[{et}]",
            f"exec={event.execution_id}",
        ]
        if event.session_id:
            parts.append(f"session={event.session_id}")
        parts.append(f"agent={event.agent_name}")

        # Append event-specific fields — only non-sensitive ones
        extra = _safe_extra_fields(event)
        if extra:
            parts.append(extra)

        message = " ".join(parts)

        # Choose log level
        if et in {
            "tool.permission.denied",
            "tool.approval.denied",
            "execution.failed",
        }:
            self._logger.warning(message)
        elif et in {
            "execution.started",
            "execution.completed",
        }:
            self._logger.info(message)
        else:
            self._logger.debug(message)


def _safe_extra_fields(event: ScooperEvent) -> str:
    """Return a compact string of safe (non-sensitive) event-specific fields."""
    et = event.event_type
    fields: dict[str, Any] = {}

    if et == "execution.started":
        fields = {"max_iter": event.max_iterations, "resumed": event.resumed}  # type: ignore[union-attr]
    elif et == "execution.completed":
        fields = {
            "iterations": event.iterations,  # type: ignore[union-attr]
            "tool_calls": event.tool_calls_made,  # type: ignore[union-attr]
            "duration_ms": event.duration_ms,  # type: ignore[union-attr]
            "tokens": event.token_count,  # type: ignore[union-attr]
        }
    elif et == "execution.failed":
        fields = {
            "stop_reason": event.stop_reason,  # type: ignore[union-attr]
            "iterations": event.iterations,  # type: ignore[union-attr]
            "error_type": event.error_type,  # type: ignore[union-attr]
        }
    elif et == "model.request.started":
        fields = {
            "iteration": event.iteration,  # type: ignore[union-attr]
            "ctx_msgs": event.messages_in_context,  # type: ignore[union-attr]
        }
    elif et == "model.request.completed":
        fields = {
            "iteration": event.iteration,  # type: ignore[union-attr]
            "type": event.response_type,  # type: ignore[union-attr]
            "tool_calls": event.tool_call_count,  # type: ignore[union-attr]
            "tokens": event.token_count,  # type: ignore[union-attr]
            "duration_ms": event.duration_ms,  # type: ignore[union-attr]
        }
    elif et in {
        "tool.call.requested",
        "tool.call.started",
        "tool.call.completed",
        "tool.call.failed",
    }:
        base = {
            "tool": event.tool_name,  # type: ignore[union-attr]
            "call_id": event.tool_call_id,  # type: ignore[union-attr]
        }
        if et == "tool.call.requested":
            base["arg_keys"] = ",".join(event.argument_keys) if event.argument_keys else ""  # type: ignore[union-attr]
        elif et == "tool.call.completed":
            base["success"] = event.success  # type: ignore[union-attr]
            base["duration_ms"] = event.duration_ms  # type: ignore[union-attr]
        elif et == "tool.call.failed":
            base["error_type"] = event.error_type  # type: ignore[union-attr]
            base["duration_ms"] = event.duration_ms  # type: ignore[union-attr]
        fields = base
    elif et in {
        "tool.permission.granted",
        "tool.permission.denied",
    }:
        fields = {"tool": event.tool_name}  # type: ignore[union-attr]
        if et == "tool.permission.denied":
            fields["reason"] = event.denial_reason  # type: ignore[union-attr]
    elif et in {
        "tool.approval.requested",
        "tool.approval.granted",
        "tool.approval.denied",
    }:
        fields = {"tool": event.tool_name}  # type: ignore[union-attr]
        if et == "tool.approval.denied":
            fields["reason"] = event.denial_reason  # type: ignore[union-attr]

    return " ".join(f"{k}={v}" for k, v in fields.items() if v is not None)


# ---------------------------------------------------------------------------
# ExecutionTracer
# ---------------------------------------------------------------------------


class ExecutionTracer:
    """Per-execution context that correlates and routes events to sinks.

    One ``ExecutionTracer`` must be created per execution (i.e. per
    ``executor.execute()`` call).  It generates a unique ``execution_id``
    and stores the ``session_id`` and ``agent_name`` for automatic injection
    into every event.

    Concurrent executions each have their own tracer instance with distinct
    ``execution_id`` values, so there is no shared mutable state between runs.

    Args:
        agent_name:  Name of the executing agent.
        session_id:  Persistent session identifier (None for stateless runs).
        sinks:       Event sinks to dispatch events to.  An empty list means
                     events are silently discarded.
        execution_id: Override the auto-generated execution ID.  Useful in
                      tests that need a known ID.
    """

    def __init__(
        self,
        agent_name: str,
        session_id: str | None = None,
        sinks: list[EventSink] | None = None,
        execution_id: str | None = None,
    ) -> None:
        self.execution_id: str = execution_id or _new_id()
        self.agent_name = agent_name
        self.session_id = session_id
        self._sinks: list[EventSink] = sinks or []
        self._start_time: float = time.monotonic()

    # ------------------------------------------------------------------
    # Event factory helpers
    # ------------------------------------------------------------------

    def _base_kwargs(self) -> dict[str, Any]:
        """Return the shared correlation fields for a new event."""
        return {
            "execution_id": self.execution_id,
            "session_id": self.session_id,
            "agent_name": self.agent_name,
        }

    def elapsed_ms(self) -> float:
        """Return milliseconds since this tracer was created."""
        return (time.monotonic() - self._start_time) * 1000.0

    # ------------------------------------------------------------------
    # Emit helpers
    # ------------------------------------------------------------------

    async def emit(self, event: BaseEvent) -> None:
        """Dispatch an event to all registered sinks.

        Sink errors are caught, logged, and suppressed.  They must never
        propagate — a broken sink must not stop agent execution.
        """
        for sink in self._sinks:
            try:
                await sink(event)  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001
                # Log the sink error at WARNING level, do not reraise.
                logger.warning(
                    f"EventSink {sink!r} raised an error on event '{event.event_type}': {exc!r}"
                )

    # Alias: both emit and emit_safe have identical semantics (sink errors
    # are always swallowed).  We keep the alias for readability at call
    # sites where the distinction matters conceptually.
    emit_safe = emit

    # ------------------------------------------------------------------
    # Convenience factories — one per event type
    # ------------------------------------------------------------------

    def make_execution_started(self, max_iterations: int, resumed: bool = False) -> BaseEvent:
        from scooper.observability.events import ExecutionStartedEvent

        return ExecutionStartedEvent(
            **self._base_kwargs(),
            max_iterations=max_iterations,
            resumed=resumed,
        )

    def make_execution_completed(
        self,
        iterations: int,
        tool_calls_made: int,
        token_count: int | None = None,
    ) -> BaseEvent:
        from scooper.observability.events import ExecutionCompletedEvent

        return ExecutionCompletedEvent(
            **self._base_kwargs(),
            iterations=iterations,
            tool_calls_made=tool_calls_made,
            duration_ms=self.elapsed_ms(),
            token_count=token_count,
        )

    def make_execution_failed(
        self,
        stop_reason: str,
        iterations: int,
        tool_calls_made: int,
        error: Exception | None = None,
    ) -> BaseEvent:
        from scooper.observability.events import ExecutionFailedEvent

        error_type = type(error).__name__ if error is not None else None
        # Truncate error message to 200 chars — never log argument values.
        error_summary: str | None = None
        if error is not None:
            raw = str(error)
            error_summary = raw[:200] + ("…" if len(raw) > 200 else "")

        return ExecutionFailedEvent(
            **self._base_kwargs(),
            stop_reason=stop_reason,
            iterations=iterations,
            tool_calls_made=tool_calls_made,
            duration_ms=self.elapsed_ms(),
            error_type=error_type,
            error_summary=error_summary,
        )

    def make_model_request_started(self, iteration: int, messages_in_context: int) -> BaseEvent:
        from scooper.observability.events import ModelRequestStartedEvent

        return ModelRequestStartedEvent(
            **self._base_kwargs(),
            iteration=iteration,
            messages_in_context=messages_in_context,
        )

    def make_model_request_completed(
        self,
        iteration: int,
        response_type: str,
        finish_reason: str,
        token_count: int | None,
        duration_ms: float,
        tool_call_count: int = 0,
        attempt: int = 1,
    ) -> BaseEvent:
        from scooper.observability.events import ModelRequestCompletedEvent

        return ModelRequestCompletedEvent(
            **self._base_kwargs(),
            iteration=iteration,
            response_type=response_type,
            finish_reason=finish_reason,
            token_count=token_count,
            duration_ms=duration_ms,
            tool_call_count=tool_call_count,
            attempt=attempt,
        )

    def make_model_request_failed(
        self,
        iteration: int,
        attempt: int,
        error: Exception,
        will_retry: bool,
        delay_s: float = 0.0,
    ) -> BaseEvent:
        from scooper.observability.events import ModelRequestFailedEvent

        raw = str(error)
        return ModelRequestFailedEvent(
            **self._base_kwargs(),
            iteration=iteration,
            attempt=attempt,
            error_type=type(error).__name__,
            error_summary=raw[:200] + ("…" if len(raw) > 200 else ""),
            will_retry=will_retry,
            delay_s=delay_s,
        )

    def make_execution_cancelled(
        self,
        iterations: int,
        tool_calls_made: int,
    ) -> BaseEvent:
        from scooper.observability.events import ExecutionCancelledEvent

        return ExecutionCancelledEvent(
            **self._base_kwargs(),
            iterations=iterations,
            tool_calls_made=tool_calls_made,
            duration_ms=self.elapsed_ms(),
        )

    def make_execution_timed_out(
        self,
        timeout_s: float,
        iterations: int,
        tool_calls_made: int,
    ) -> BaseEvent:
        from scooper.observability.events import ExecutionTimedOutEvent

        return ExecutionTimedOutEvent(
            **self._base_kwargs(),
            timeout_s=timeout_s,
            iterations=iterations,
            tool_calls_made=tool_calls_made,
            duration_ms=self.elapsed_ms(),
        )

    def make_stream_started(self, iteration: int) -> BaseEvent:
        from scooper.observability.events import StreamStartedEvent

        return StreamStartedEvent(
            **self._base_kwargs(),
            iteration=iteration,
        )

    def make_stream_chunk(self, iteration: int, chunk_index: int, content_len: int) -> BaseEvent:
        from scooper.observability.events import StreamChunkEvent

        return StreamChunkEvent(
            **self._base_kwargs(),
            iteration=iteration,
            chunk_index=chunk_index,
            content_len=content_len,
        )

    def make_stream_completed(
        self,
        iteration: int,
        total_chunks: int,
        total_chars: int,
        response_type: str,
        finish_reason: str,
    ) -> BaseEvent:
        from scooper.observability.events import StreamCompletedEvent

        return StreamCompletedEvent(
            **self._base_kwargs(),
            iteration=iteration,
            total_chunks=total_chunks,
            total_chars=total_chars,
            response_type=response_type,
            finish_reason=finish_reason,
        )

    def make_stream_error(self, iteration: int, error: Exception) -> BaseEvent:
        from scooper.observability.events import StreamErrorEvent

        raw = str(error)
        return StreamErrorEvent(
            **self._base_kwargs(),
            iteration=iteration,
            error_type=type(error).__name__,
            error_summary=raw[:200] + ("…" if len(raw) > 200 else ""),
        )

    def make_tool_call_requested(
        self,
        tool_call_id: str,
        tool_name: str,
        argument_keys: list[str],
    ) -> BaseEvent:
        from scooper.observability.events import ToolCallRequestedEvent

        return ToolCallRequestedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            argument_keys=argument_keys,
        )

    def make_tool_call_started(
        self, tool_call_id: str, tool_name: str, call_number: int
    ) -> BaseEvent:
        from scooper.observability.events import ToolCallStartedEvent

        return ToolCallStartedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            call_number=call_number,
        )

    def make_tool_call_completed(
        self,
        tool_call_id: str,
        tool_name: str,
        call_number: int,
        success: bool,
        duration_ms: float,
    ) -> BaseEvent:
        from scooper.observability.events import ToolCallCompletedEvent

        return ToolCallCompletedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            call_number=call_number,
            success=success,
            duration_ms=duration_ms,
        )

    def make_tool_call_failed(
        self,
        tool_call_id: str,
        tool_name: str,
        call_number: int,
        error: Exception,
        duration_ms: float,
    ) -> BaseEvent:
        from scooper.observability.events import ToolCallFailedEvent

        raw = str(error)
        return ToolCallFailedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            call_number=call_number,
            error_type=type(error).__name__,
            error_summary=raw[:200] + ("…" if len(raw) > 200 else ""),
            duration_ms=duration_ms,
        )

    def make_tool_permission_granted(self, tool_call_id: str, tool_name: str) -> BaseEvent:
        from scooper.observability.events import ToolPermissionGrantedEvent

        return ToolPermissionGrantedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
        )

    def make_tool_permission_denied(
        self, tool_call_id: str, tool_name: str, denial_reason: str
    ) -> BaseEvent:
        from scooper.observability.events import ToolPermissionDeniedEvent

        return ToolPermissionDeniedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            denial_reason=denial_reason,
        )

    def make_tool_approval_requested(self, tool_call_id: str, tool_name: str) -> BaseEvent:
        from scooper.observability.events import ToolApprovalRequestedEvent

        return ToolApprovalRequestedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
        )

    def make_tool_approval_granted(self, tool_call_id: str, tool_name: str) -> BaseEvent:
        from scooper.observability.events import ToolApprovalGrantedEvent

        return ToolApprovalGrantedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
        )

    def make_tool_approval_denied(
        self, tool_call_id: str, tool_name: str, denial_reason: str
    ) -> BaseEvent:
        from scooper.observability.events import ToolApprovalDeniedEvent

        return ToolApprovalDeniedEvent(
            **self._base_kwargs(),
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            denial_reason=denial_reason,
        )


# ---------------------------------------------------------------------------
# Null tracer — a tracer with no sinks, used as a no-op default
# ---------------------------------------------------------------------------


def null_tracer(agent_name: str, session_id: str | None = None) -> ExecutionTracer:
    """Return a tracer with no sinks.  All events are discarded.

    This is returned by default when no tracer is configured, so existing
    code paths are unaffected.
    """
    return ExecutionTracer(agent_name=agent_name, session_id=session_id, sinks=[])


__all__ = [
    "EventSink",
    "LoggingEventSink",
    "ExecutionTracer",
    "null_tracer",
]
