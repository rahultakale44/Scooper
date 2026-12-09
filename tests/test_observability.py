"""Comprehensive tests for Scooper observability and audit-logging.

Coverage targets:
1.  Execution start and completion events.
2.  Failed and stopped execution events.
3.  Tool execution lifecycle events.
4.  Permission granted and denied events.
5.  Approval request and decision events.
6.  Correlation IDs (execution_id propagation).
7.  Persistent session correlation (session_id in events).
8.  Multiple concurrent executions — isolated IDs.
9.  Sensitive-data redaction.
10. Event-sink failures do not stop execution.
11. Backward compatibility — executors work without tracer.
12. Logging behaviour when a permission error stops execution.
"""

import asyncio

import pytest

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.models import FakeModelProvider
from scooper.models.base import ModelResponse, ToolCall
from scooper.observability import (
    ExecutionCompletedEvent,
    ExecutionFailedEvent,
    ExecutionStartedEvent,
    ExecutionTracer,
    LoggingEventSink,
    ModelRequestCompletedEvent,
    ModelRequestStartedEvent,
    ScooperEvent,
    ToolApprovalDeniedEvent,
    ToolApprovalGrantedEvent,
    ToolApprovalRequestedEvent,
    ToolCallCompletedEvent,
    ToolCallFailedEvent,
    ToolCallRequestedEvent,
    ToolPermissionDeniedEvent,
    ToolPermissionGrantedEvent,
    null_tracer,
)
from scooper.observability.events import BaseEvent
from scooper.observability.tracer import EventSink
from scooper.runtime import Agent, AgentConfig, AgentExecutor
from scooper.runtime.session_executor import PersistentAgentExecutor
from scooper.tools import (
    ApprovalRequest,
    SafeToolRegistry,
    Tool,
    ToolInput,
    ToolPermissionLevel,
    ToolPermissionPolicy,
    ToolRegistry,
    ToolResult,
)

# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------


def _make_config() -> ScooperConfig:
    return ScooperConfig(log_level="ERROR", max_iterations=10)


def _make_agent(name: str = "test-agent") -> Agent:
    return Agent(
        AgentConfig(
            name=name,
            provider_config=ModelProviderConfig(
                provider_type="fake",
                base_url="http://localhost:8000",
                model_name="test",
            ),
        )
    )


class CaptureSink:
    """Event sink that records all received events."""

    def __init__(self) -> None:
        self.events: list[ScooperEvent] = []

    async def __call__(self, event: ScooperEvent) -> None:
        self.events.append(event)

    def types(self) -> list[str]:
        return [e.event_type for e in self.events]

    def by_type(self, et: str) -> list[ScooperEvent]:
        return [e for e in self.events if e.event_type == et]

    def first(self, et: str) -> ScooperEvent:
        matches = self.by_type(et)
        assert matches, f"No event of type {et!r} found; got: {self.types()}"
        return matches[0]


class FailingSink:
    """Event sink that always raises."""

    async def __call__(self, event: ScooperEvent) -> None:
        raise RuntimeError("Sink intentionally broken")


class SafeTool(Tool):
    @property
    def name(self) -> str:
        return "safe_tool"

    @property
    def description(self) -> str:
        return "A safe test tool"

    def validate_input(self, tool_input: ToolInput) -> bool:
        return True

    async def execute(self, tool_input: ToolInput) -> ToolResult:
        return ToolResult(success=True, output="ok")


class DangerousTool(Tool):
    @property
    def name(self) -> str:
        return "dangerous_tool"

    @property
    def description(self) -> str:
        return "Requires approval"

    @property
    def permission_level(self) -> ToolPermissionLevel:
        return ToolPermissionLevel.REQUIRES_APPROVAL

    def validate_input(self, tool_input: ToolInput) -> bool:
        return True

    async def execute(self, tool_input: ToolInput) -> ToolResult:
        return ToolResult(success=True, output="approved and executed")


class FailingTool(Tool):
    @property
    def name(self) -> str:
        return "failing_tool"

    @property
    def description(self) -> str:
        return "Always fails"

    def validate_input(self, tool_input: ToolInput) -> bool:
        return True

    async def execute(self, tool_input: ToolInput) -> ToolResult:
        raise RuntimeError("Tool exploded")


def _make_text_response(content: str = "Done") -> ModelResponse:
    return ModelResponse(
        response_type="text",
        content=content,
        finish_reason="completed",
        token_count=5,
    )


def _make_tool_call_response(*names: str) -> ModelResponse:
    return ModelResponse(
        response_type="tool_calls",
        tool_calls=[
            ToolCall(id=f"call-{i}", name=n, arguments={"key": "value"})
            for i, n in enumerate(names)
        ],
        finish_reason="tool_calls",
        token_count=10,
    )


# ---------------------------------------------------------------------------
# 1. Execution start and completion events
# ---------------------------------------------------------------------------


class TestExecutionLifecycleEvents:
    @pytest.mark.asyncio
    async def test_execution_started_emitted(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        await executor.execute(_make_agent(), "hello")

        event = sink.first("execution.started")
        assert isinstance(event, ExecutionStartedEvent)
        assert event.agent_name == "test-agent"
        assert event.max_iterations == 10
        assert event.resumed is False

    @pytest.mark.asyncio
    async def test_execution_completed_emitted(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response("hello")])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        result = await executor.execute(_make_agent(), "hello")

        event = sink.first("execution.completed")
        assert isinstance(event, ExecutionCompletedEvent)
        assert event.iterations == 1
        assert event.tool_calls_made == 0
        assert event.duration_ms is not None
        assert event.duration_ms >= 0
        assert event.token_count == 5
        # execution_id flows into result
        assert result.execution_id == event.execution_id

    @pytest.mark.asyncio
    async def test_model_request_events_emitted(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        await executor.execute(_make_agent(), "hello")

        started = sink.first("model.request.started")
        completed = sink.first("model.request.completed")
        assert isinstance(started, ModelRequestStartedEvent)
        assert isinstance(completed, ModelRequestCompletedEvent)
        assert started.iteration == 1
        assert completed.iteration == 1
        assert completed.response_type == "text"
        assert completed.finish_reason == "completed"
        assert completed.duration_ms >= 0

    @pytest.mark.asyncio
    async def test_execution_started_comes_before_completed(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await executor.execute(_make_agent(), "hello")

        types = sink.types()
        assert types.index("execution.started") < types.index("execution.completed")


# ---------------------------------------------------------------------------
# 2. Failed and stopped execution events
# ---------------------------------------------------------------------------


class TestFailedExecutionEvents:
    @pytest.mark.asyncio
    async def test_max_iterations_emits_failed(self):
        # Provider always returns tool_calls — hits max iterations
        always_tool = FakeModelProvider(
            scripted_responses=[_make_tool_call_response("safe_tool") for _ in range(12)]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())

        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(
            ScooperConfig(log_level="ERROR", max_iterations=3),
            always_tool,
            tool_registry=registry,
            tracer=tracer,
        )

        result = await executor.execute(_make_agent(), "loop")
        assert result.stop_reason == "max_iterations"
        event = sink.first("execution.failed")
        assert isinstance(event, ExecutionFailedEvent)
        assert event.stop_reason == "max_iterations"

    @pytest.mark.asyncio
    async def test_provider_unhealthy_emits_failed(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(fail_health_check=True)
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        result = await executor.execute(_make_agent(), "hello")
        assert result.stop_reason == "provider_unhealthy"
        event = sink.first("execution.failed")
        assert event.stop_reason == "provider_unhealthy"

    @pytest.mark.asyncio
    async def test_failed_event_has_duration(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(fail_health_check=True)
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await executor.execute(_make_agent(), "hello")

        event = sink.first("execution.failed")
        assert isinstance(event, ExecutionFailedEvent)
        assert event.duration_ms is not None
        assert event.duration_ms >= 0

    @pytest.mark.asyncio
    async def test_execution_started_before_failed(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(fail_health_check=True)
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await executor.execute(_make_agent(), "hello")

        types = sink.types()
        assert "execution.started" in types
        assert "execution.failed" in types
        assert types.index("execution.started") < types.index("execution.failed")


# ---------------------------------------------------------------------------
# 3. Tool execution lifecycle events
# ---------------------------------------------------------------------------


class TestToolLifecycleEvents:
    @pytest.mark.asyncio
    async def test_tool_lifecycle_events_emitted(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        await executor.execute(_make_agent(), "run tool")

        assert "tool.call.requested" in sink.types()
        assert "tool.call.started" in sink.types()
        assert "tool.call.completed" in sink.types()

    @pytest.mark.asyncio
    async def test_tool_call_requested_has_argument_keys_not_values(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        await executor.execute(_make_agent(), "run tool")

        event = sink.first("tool.call.requested")
        assert isinstance(event, ToolCallRequestedEvent)
        assert event.tool_name == "safe_tool"
        assert "key" in event.argument_keys  # key name present
        assert "value" not in event.argument_keys  # value NOT in keys list

    @pytest.mark.asyncio
    async def test_tool_call_completed_has_duration(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        await executor.execute(_make_agent(), "run tool")

        event = sink.first("tool.call.completed")
        assert isinstance(event, ToolCallCompletedEvent)
        assert event.duration_ms >= 0
        assert event.success is True

    @pytest.mark.asyncio
    async def test_tool_call_failed_event_emitted(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("failing_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(FailingTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        await executor.execute(_make_agent(), "run failing tool")

        event = sink.first("tool.call.failed")
        assert isinstance(event, ToolCallFailedEvent)
        assert event.tool_name == "failing_tool"
        assert event.error_type in {"RuntimeError", "ToolExecutionError"}
        assert event.duration_ms >= 0

    @pytest.mark.asyncio
    async def test_multiple_tools_all_tracked(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool", "safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        await executor.execute(_make_agent(), "run two tools")

        completed = sink.by_type("tool.call.completed")
        assert len(completed) == 2
        # Call numbers are 1-based and sequential
        numbers = [e.call_number for e in completed]  # type: ignore[union-attr]
        assert numbers == [1, 2]

    @pytest.mark.asyncio
    async def test_tool_event_ordering(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        await executor.execute(_make_agent(), "run tool")

        types = sink.types()
        req_idx = types.index("tool.call.requested")
        start_idx = types.index("tool.call.started")
        comp_idx = types.index("tool.call.completed")
        assert req_idx < start_idx < comp_idx


# ---------------------------------------------------------------------------
# 4. Permission granted and denied events
# ---------------------------------------------------------------------------


class TestPermissionEvents:
    @pytest.mark.asyncio
    async def test_permission_granted_emitted_for_allowed_tool(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        policy = ToolPermissionPolicy(allowlist={"safe_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        await executor.execute(_make_agent(), "run tool")

        event = sink.first("tool.permission.granted")
        assert isinstance(event, ToolPermissionGrantedEvent)
        assert event.tool_name == "safe_tool"

    @pytest.mark.asyncio
    async def test_denylist_emits_permission_denied(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        policy = ToolPermissionPolicy(denylist={"safe_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run denied tool")

        assert result.stop_reason == "tool_permission_denied"
        event = sink.first("tool.permission.denied")
        assert isinstance(event, ToolPermissionDeniedEvent)
        assert event.tool_name == "safe_tool"
        assert event.denial_reason == "denylist"

    @pytest.mark.asyncio
    async def test_allowlist_miss_emits_permission_denied(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        policy = ToolPermissionPolicy(allowlist={"other_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run tool")

        assert result.stop_reason == "tool_permission_denied"
        event = sink.first("tool.permission.denied")
        assert event.denial_reason == "not_in_allowlist"

    @pytest.mark.asyncio
    async def test_execution_limit_emits_permission_denied(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool", "safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        # Limit to 1 call
        safe_reg = SafeToolRegistry(registry, max_tool_calls_per_execution=1)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run two tools")

        assert result.stop_reason == "tool_limit_exceeded"
        # The second call should emit permission.denied with execution_limit_exceeded
        denied_events = sink.by_type("tool.permission.denied")
        assert any(
            e.denial_reason == "execution_limit_exceeded"  # type: ignore[union-attr]
            for e in denied_events
        )

    @pytest.mark.asyncio
    async def test_permission_denied_recorded_before_execution_fails(self):
        """The permission denied event must appear before execution.failed."""
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_tool_call_response("safe_tool")])
        registry = ToolRegistry()
        registry.register(SafeTool())
        policy = ToolPermissionPolicy(denylist={"safe_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        await executor.execute(_make_agent(), "run")

        types = sink.types()
        assert "tool.permission.denied" in types
        assert "execution.failed" in types
        assert types.index("tool.permission.denied") < types.index("execution.failed")


# ---------------------------------------------------------------------------
# 5. Approval request and decision events
# ---------------------------------------------------------------------------


class TestApprovalEvents:
    @pytest.mark.asyncio
    async def test_approval_requested_and_granted_events(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])

        async def approve(req: ApprovalRequest) -> bool:
            return True

        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("dangerous_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(DangerousTool())
        policy = ToolPermissionPolicy(approval_callback=approve)
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run dangerous")

        assert result.success is True
        assert "tool.approval.requested" in sink.types()
        assert "tool.approval.granted" in sink.types()

        req_event = sink.first("tool.approval.requested")
        grant_event = sink.first("tool.approval.granted")
        assert isinstance(req_event, ToolApprovalRequestedEvent)
        assert isinstance(grant_event, ToolApprovalGrantedEvent)
        assert req_event.tool_name == "dangerous_tool"
        assert grant_event.tool_name == "dangerous_tool"

    @pytest.mark.asyncio
    async def test_approval_denied_event(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])

        async def deny(req: ApprovalRequest) -> bool:
            return False

        provider = FakeModelProvider(
            scripted_responses=[_make_tool_call_response("dangerous_tool")]
        )
        registry = ToolRegistry()
        registry.register(DangerousTool())
        policy = ToolPermissionPolicy(approval_callback=deny)
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run dangerous")

        assert result.stop_reason == "tool_permission_denied"
        event = sink.first("tool.approval.denied")
        assert isinstance(event, ToolApprovalDeniedEvent)
        assert event.denial_reason == "approval_denied"

    @pytest.mark.asyncio
    async def test_approval_callback_exception_emits_denied(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])

        async def exploding_callback(req: ApprovalRequest) -> bool:
            raise RuntimeError("Approval system down")

        provider = FakeModelProvider(
            scripted_responses=[_make_tool_call_response("dangerous_tool")]
        )
        registry = ToolRegistry()
        registry.register(DangerousTool())
        policy = ToolPermissionPolicy(approval_callback=exploding_callback)
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run dangerous")

        assert result.stop_reason == "tool_permission_denied"
        event = sink.first("tool.approval.denied")
        assert event.denial_reason == "approval_callback_error"

    @pytest.mark.asyncio
    async def test_no_approval_handler_emits_permission_denied(self):
        """No policy at all → ToolApprovalRequiredError → permission.denied event."""
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[_make_tool_call_response("dangerous_tool")]
        )
        registry = ToolRegistry()
        registry.register(DangerousTool())
        # No policy on the SafeToolRegistry
        safe_reg = SafeToolRegistry(registry)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run dangerous")

        assert result.stop_reason == "tool_permission_denied"
        event = sink.first("tool.permission.denied")
        assert event.denial_reason == "approval_required_no_handler"

    @pytest.mark.asyncio
    async def test_approval_events_ordered_correctly(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])

        async def approve(req: ApprovalRequest) -> bool:
            return True

        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("dangerous_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(DangerousTool())
        policy = ToolPermissionPolicy(approval_callback=approve)
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        await executor.execute(_make_agent(), "run")

        types = sink.types()
        # tool.call.requested is emitted in executor before _execute_tool_call
        req_idx = types.index("tool.call.requested")
        # tool.call.started is emitted at the top of _execute_tool_call,
        # before registry.execute() is called
        started_idx = types.index("tool.call.started")
        # approval happens inside SafeToolRegistry.execute() (called from
        # _execute_tool_call), so approval.requested/granted come after started
        approval_req_idx = types.index("tool.approval.requested")
        approval_grant_idx = types.index("tool.approval.granted")
        # tool.call.completed is emitted after registry.execute() returns
        completed_idx = types.index("tool.call.completed")

        assert req_idx < started_idx
        assert started_idx < approval_req_idx < approval_grant_idx < completed_idx


# ---------------------------------------------------------------------------
# 6. Correlation IDs
# ---------------------------------------------------------------------------


class TestCorrelationIds:
    @pytest.mark.asyncio
    async def test_all_events_share_execution_id(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        result = await executor.execute(_make_agent(), "run")

        ids = {e.execution_id for e in sink.events}
        assert len(ids) == 1, f"Multiple execution IDs found: {ids}"
        assert result.execution_id in ids

    @pytest.mark.asyncio
    async def test_execution_id_in_result(self):
        tracer = ExecutionTracer(agent_name="a", sinks=[])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        result = await executor.execute(_make_agent(), "hello")

        assert result.execution_id is not None
        assert len(result.execution_id) == 16  # hex

    @pytest.mark.asyncio
    async def test_all_events_carry_agent_name(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        await executor.execute(_make_agent("my-agent"), "hello")

        for event in sink.events:
            assert event.agent_name == "my-agent"

    @pytest.mark.asyncio
    async def test_all_events_have_timestamp(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        await executor.execute(_make_agent(), "hello")

        for event in sink.events:
            assert event.timestamp  # non-empty ISO string
            assert "T" in event.timestamp  # basic ISO-8601 check


# ---------------------------------------------------------------------------
# 7. Persistent session correlation
# ---------------------------------------------------------------------------


class TestSessionCorrelation:
    @pytest.mark.asyncio
    async def test_session_id_in_all_events(self, tmp_path):
        from scooper.persistence import SessionStore

        db = str(tmp_path / "test.db")
        store = SessionStore(db_path=db)

        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = PersistentAgentExecutor(
            _make_config(), provider, session_store=store, tracer=tracer
        )

        await executor.execute_with_session(_make_agent(), "hello", session_id="sess-1")
        store.close()

        for event in sink.events:
            assert event.session_id == "sess-1", f"Event {event.event_type!r} missing session_id"

    @pytest.mark.asyncio
    async def test_resumed_session_has_resumed_true(self, tmp_path):
        from scooper.persistence import SessionStore

        db = str(tmp_path / "test.db")
        store = SessionStore(db_path=db)

        # First run — creates session
        sink1 = CaptureSink()
        tracer1 = ExecutionTracer(agent_name="a", sinks=[sink1])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = PersistentAgentExecutor(
            _make_config(), provider, session_store=store, tracer=tracer1
        )
        await executor.execute_with_session(_make_agent(), "hello", session_id="s1", resume=False)

        started1 = sink1.first("execution.started")
        assert isinstance(started1, ExecutionStartedEvent)
        assert started1.resumed is False

        # Second run — resumes session
        sink2 = CaptureSink()
        tracer2 = ExecutionTracer(agent_name="a", sinks=[sink2])
        provider2 = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor2 = PersistentAgentExecutor(
            _make_config(), provider2, session_store=store, tracer=tracer2
        )
        await executor2.execute_with_session(
            _make_agent(), "follow up", session_id="s1", resume=True
        )
        store.close()

        started2 = sink2.first("execution.started")
        assert isinstance(started2, ExecutionStartedEvent)
        assert started2.resumed is True


# ---------------------------------------------------------------------------
# 8. Multiple concurrent executions — isolated IDs
# ---------------------------------------------------------------------------


class TestConcurrentIsolation:
    @pytest.mark.asyncio
    async def test_concurrent_executions_have_distinct_ids(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])

        providers = [
            FakeModelProvider(scripted_responses=[_make_text_response()]) for _ in range(5)
        ]
        config = _make_config()

        executors = [AgentExecutor(config, p, tracer=tracer) for p in providers]

        results = await asyncio.gather(
            *[ex.execute(_make_agent(), f"task-{i}") for i, ex in enumerate(executors)]
        )

        exec_ids = {r.execution_id for r in results}
        assert len(exec_ids) == 5, "All 5 concurrent executions must have distinct IDs"

    @pytest.mark.asyncio
    async def test_concurrent_executions_events_all_correlated(self):
        """Events from each execution should only share one execution_id."""
        sinks = [CaptureSink() for _ in range(3)]
        tracers = [ExecutionTracer(agent_name="a", sinks=[s]) for s in sinks]
        config = _make_config()

        async def run(tracer: ExecutionTracer) -> str | None:
            provider = FakeModelProvider(scripted_responses=[_make_text_response()])
            executor = AgentExecutor(config, provider, tracer=tracer)
            result = await executor.execute(_make_agent(), "task")
            return result.execution_id

        results = await asyncio.gather(*[run(t) for t in tracers])

        for i, sink in enumerate(sinks):
            ids = {e.execution_id for e in sink.events}
            assert len(ids) == 1
            assert results[i] in ids


# ---------------------------------------------------------------------------
# 9. Sensitive-data redaction
# ---------------------------------------------------------------------------


class TestSensitiveDataRedaction:
    @pytest.mark.asyncio
    async def test_tool_arguments_values_not_in_requested_event(self):
        """ToolCallRequestedEvent must carry argument KEYS only, not values."""
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        # Tool call with a "secret" argument
        provider = FakeModelProvider(
            scripted_responses=[
                ModelResponse(
                    response_type="tool_calls",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="safe_tool",
                            arguments={"api_key": "super-secret-123"},
                        )
                    ],
                    finish_reason="tool_calls",
                    token_count=5,
                ),
                _make_text_response(),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)
        await executor.execute(_make_agent(), "run")

        event = sink.first("tool.call.requested")
        assert isinstance(event, ToolCallRequestedEvent)
        assert "api_key" in event.argument_keys
        assert "super-secret-123" not in str(event.model_dump())

    @pytest.mark.asyncio
    async def test_error_summary_truncated_to_200_chars(self):
        """error_summary must be ≤ 201 chars (200 + ellipsis)."""
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("failing_tool"),
                _make_text_response(),
            ]
        )

        class LongErrorTool(Tool):
            @property
            def name(self) -> str:
                return "failing_tool"

            @property
            def description(self) -> str:
                return "fails"

            def validate_input(self, t: ToolInput) -> bool:
                return True

            async def execute(self, t: ToolInput) -> ToolResult:
                raise RuntimeError("x" * 500)

        registry = ToolRegistry()
        registry.register(LongErrorTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)
        await executor.execute(_make_agent(), "run")

        event = sink.first("tool.call.failed")
        assert isinstance(event, ToolCallFailedEvent)
        assert len(event.error_summary) <= 201  # 200 + "…"

    def test_no_api_key_in_events(self):
        """Verify no ModelProviderConfig.api_key-style field is on any event type."""
        # Events should have no field that could carry a credential
        from scooper.observability import events as ev_module

        event_classes = [
            getattr(ev_module, name)
            for name in dir(ev_module)
            if isinstance(getattr(ev_module, name), type)
            and issubclass(getattr(ev_module, name), BaseEvent)
            and getattr(ev_module, name) is not BaseEvent
        ]
        credential_fields = {"api_key", "password", "token", "secret", "credential"}
        for cls in event_classes:
            fields = set(cls.model_fields.keys())
            overlap = fields & credential_fields
            assert not overlap, f"{cls.__name__} has credential field(s): {overlap}"


# ---------------------------------------------------------------------------
# 10. Event-sink failures do not stop execution
# ---------------------------------------------------------------------------


class TestSinkFailureIsolation:
    @pytest.mark.asyncio
    async def test_failing_sink_does_not_stop_execution(self):
        """A broken event sink must not propagate its exception into the execution."""
        failing = FailingSink()
        capture = CaptureSink()

        tracer = ExecutionTracer(agent_name="a", sinks=[failing, capture])
        provider = FakeModelProvider(
            scripted_responses=[
                _make_tool_call_response("safe_tool"),
                _make_text_response("success"),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=registry, tracer=tracer)

        result = await executor.execute(_make_agent(), "run")

        # Execution must succeed despite the broken sink
        assert result.success is True
        assert result.final_output == "success"

    @pytest.mark.asyncio
    async def test_working_sink_still_receives_events_when_another_fails(self):
        """The capture sink should still receive events even with the failing sink first."""
        failing = FailingSink()
        capture = CaptureSink()

        tracer = ExecutionTracer(agent_name="a", sinks=[failing, capture])
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)

        await executor.execute(_make_agent(), "hello")

        # capture sink must have received the events even though failing sink raised
        assert len(capture.events) > 0
        assert "execution.started" in capture.types()
        assert "execution.completed" in capture.types()

    @pytest.mark.asyncio
    async def test_sink_failure_on_permission_denied_does_not_execute_tool(self):
        """A sink failure on a permission.denied event must NOT allow the tool to run."""
        executed = []

        class TrackingTool(Tool):
            @property
            def name(self) -> str:
                return "safe_tool"

            @property
            def description(self) -> str:
                return "tracked"

            def validate_input(self, t: ToolInput) -> bool:
                return True

            async def execute(self, t: ToolInput) -> ToolResult:
                executed.append(True)
                return ToolResult(success=True, output="ran")

        failing = FailingSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[failing])

        provider = FakeModelProvider(scripted_responses=[_make_tool_call_response("safe_tool")])
        registry = ToolRegistry()
        registry.register(TrackingTool())
        policy = ToolPermissionPolicy(denylist={"safe_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run")

        assert result.stop_reason == "tool_permission_denied"
        assert executed == [], "Tool must not have executed despite sink failure"


# ---------------------------------------------------------------------------
# 11. Backward compatibility — no tracer required
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    @pytest.mark.asyncio
    async def test_executor_works_without_tracer(self):
        """AgentExecutor without tracer must behave exactly as before."""
        provider = FakeModelProvider(scripted_responses=[_make_text_response("hello")])
        executor = AgentExecutor(_make_config(), provider)

        result = await executor.execute(_make_agent(), "hi")

        assert result.success is True
        assert result.final_output == "hello"

    @pytest.mark.asyncio
    async def test_persistent_executor_works_without_tracer(self, tmp_path):
        from scooper.persistence import SessionStore

        db = str(tmp_path / "test.db")
        store = SessionStore(db_path=db)
        provider = FakeModelProvider(scripted_responses=[_make_text_response("hello")])
        executor = PersistentAgentExecutor(_make_config(), provider, session_store=store)

        result, _ = await executor.execute_with_session(_make_agent(), "hi", session_id="s1")
        store.close()

        assert result.success is True

    @pytest.mark.asyncio
    async def test_execution_id_absent_when_no_tracer(self):
        """When no tracer is passed the result still carries a (null-tracer) execution_id."""
        provider = FakeModelProvider(scripted_responses=[_make_text_response()])
        executor = AgentExecutor(_make_config(), provider)
        result = await executor.execute(_make_agent(), "hi")
        # execution_id is always set (from the null_tracer)
        assert result.execution_id is not None

    @pytest.mark.asyncio
    async def test_null_tracer_produces_no_events(self):
        """null_tracer discards all events silently."""
        tracer = null_tracer("agent")
        # Emitting should not raise
        from scooper.observability.events import ExecutionStartedEvent

        event = ExecutionStartedEvent(
            execution_id="x",
            agent_name="a",
            max_iterations=10,
        )
        await tracer.emit(event)  # no error, no output


# ---------------------------------------------------------------------------
# 12. Logging behaviour when permission error stops execution
# ---------------------------------------------------------------------------


class TestPermissionLoggingBehaviour:
    @pytest.mark.asyncio
    async def test_execution_failed_event_has_error_type_on_permission_denial(self):
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(scripted_responses=[_make_tool_call_response("safe_tool")])
        registry = ToolRegistry()
        registry.register(SafeTool())
        policy = ToolPermissionPolicy(denylist={"safe_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        result = await executor.execute(_make_agent(), "run")

        failed_event = sink.first("execution.failed")
        assert isinstance(failed_event, ExecutionFailedEvent)
        assert failed_event.error_type == "ToolPermissionDeniedError"
        assert failed_event.stop_reason == "tool_permission_denied"
        assert result.stop_reason == "tool_permission_denied"

    @pytest.mark.asyncio
    async def test_error_summary_does_not_contain_tool_arguments(self):
        """The error_summary on execution.failed must not echo tool arguments."""
        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        provider = FakeModelProvider(
            scripted_responses=[
                ModelResponse(
                    response_type="tool_calls",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="safe_tool",
                            arguments={"secret_field": "do-not-log-me"},
                        )
                    ],
                    finish_reason="tool_calls",
                    token_count=5,
                ),
            ]
        )
        registry = ToolRegistry()
        registry.register(SafeTool())
        policy = ToolPermissionPolicy(denylist={"safe_tool"})
        safe_reg = SafeToolRegistry(registry, policy=policy)
        executor = AgentExecutor(_make_config(), provider, tool_registry=safe_reg, tracer=tracer)

        await executor.execute(_make_agent(), "run")

        failed_event = sink.first("execution.failed")
        assert isinstance(failed_event, ExecutionFailedEvent)
        # Argument values must not appear anywhere in the failed event
        assert "do-not-log-me" not in str(failed_event.model_dump())

    @pytest.mark.asyncio
    async def test_logging_sink_does_not_raise(self, caplog):
        """LoggingEventSink must not raise on any event type."""

        sink = LoggingEventSink()

        from scooper.observability.events import (
            ExecutionStartedEvent,
            ToolPermissionDeniedEvent,
        )

        events = [
            ExecutionStartedEvent(execution_id="x", agent_name="a", max_iterations=5),
            ToolPermissionDeniedEvent(
                execution_id="x",
                agent_name="a",
                tool_call_id="c1",
                tool_name="bad_tool",
                denial_reason="denylist",
            ),
        ]
        for event in events:
            await sink(event)  # must not raise


# ---------------------------------------------------------------------------
# Event model tests
# ---------------------------------------------------------------------------


class TestEventModel:
    def test_base_event_has_auto_id_and_timestamp(self):
        from scooper.observability.events import ExecutionStartedEvent

        e = ExecutionStartedEvent(
            execution_id="exec-1",
            agent_name="a",
            max_iterations=10,
        )
        assert len(e.event_id) == 16
        assert "T" in e.timestamp

    def test_events_are_frozen(self):
        from pydantic import ValidationError

        from scooper.observability.events import ExecutionStartedEvent

        e = ExecutionStartedEvent(
            execution_id="x",
            agent_name="a",
            max_iterations=5,
        )
        with pytest.raises(ValidationError):
            e.agent_name = "modified"  # type: ignore[misc]

    def test_tracer_generates_distinct_execution_ids(self):
        t1 = ExecutionTracer(agent_name="a")
        t2 = ExecutionTracer(agent_name="a")
        assert t1.execution_id != t2.execution_id

    def test_tracer_elapsed_ms(self):
        import time

        tracer = ExecutionTracer(agent_name="a")
        time.sleep(0.01)
        ms = tracer.elapsed_ms()
        assert ms >= 10  # at least 10ms

    def test_logging_event_sink_satisfies_protocol(self):
        sink = LoggingEventSink()
        assert isinstance(sink, EventSink)

    def test_capture_sink_satisfies_protocol(self):
        sink = CaptureSink()
        assert isinstance(sink, EventSink)
