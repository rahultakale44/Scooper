"""Observability and audit-logging for Scooper.

This package provides structured execution events, an event-sink abstraction,
and a per-execution tracer that correlates all events from a single agent run.

Quick start
-----------
::

    from scooper.observability import ExecutionTracer, LoggingEventSink
    from scooper.runtime import AgentExecutor

    tracer = ExecutionTracer(
        agent_name="my-agent",
        sinks=[LoggingEventSink()],
    )

    executor = AgentExecutor(config, provider, tracer=tracer)
    result = await executor.execute(agent, task)

See ``examples/observability.py`` for a complete working demonstration.
"""

from scooper.observability.events import (
    BaseEvent,
    ExecutionCancelledEvent,
    ExecutionCompletedEvent,
    ExecutionFailedEvent,
    ExecutionStartedEvent,
    ExecutionTimedOutEvent,
    ModelRequestCompletedEvent,
    ModelRequestFailedEvent,
    ModelRequestStartedEvent,
    ScooperEvent,
    StreamChunkEvent,
    StreamCompletedEvent,
    StreamErrorEvent,
    StreamStartedEvent,
    ToolApprovalDeniedEvent,
    ToolApprovalGrantedEvent,
    ToolApprovalRequestedEvent,
    ToolCallCompletedEvent,
    ToolCallFailedEvent,
    ToolCallRequestedEvent,
    ToolCallStartedEvent,
    ToolPermissionDeniedEvent,
    ToolPermissionGrantedEvent,
)
from scooper.observability.tracer import (
    EventSink,
    ExecutionTracer,
    LoggingEventSink,
    null_tracer,
)

__all__ = [
    # Events
    "BaseEvent",
    "ScooperEvent",
    "ExecutionStartedEvent",
    "ExecutionCompletedEvent",
    "ExecutionFailedEvent",
    "ExecutionCancelledEvent",
    "ExecutionTimedOutEvent",
    "ModelRequestStartedEvent",
    "ModelRequestCompletedEvent",
    "ModelRequestFailedEvent",
    "ToolCallRequestedEvent",
    "ToolCallStartedEvent",
    "ToolCallCompletedEvent",
    "ToolCallFailedEvent",
    "ToolPermissionGrantedEvent",
    "ToolPermissionDeniedEvent",
    "ToolApprovalRequestedEvent",
    "ToolApprovalGrantedEvent",
    "ToolApprovalDeniedEvent",
    # Streaming events
    "StreamStartedEvent",
    "StreamChunkEvent",
    "StreamCompletedEvent",
    "StreamErrorEvent",
    # Tracer / sinks
    "EventSink",
    "ExecutionTracer",
    "LoggingEventSink",
    "null_tracer",
]
