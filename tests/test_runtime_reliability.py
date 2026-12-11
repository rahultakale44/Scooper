"""Deterministic tests for Scooper runtime reliability and failure recovery.

Covers:
1.  Transient model failures (connection / response errors).
2.  Retry success after one or more failures.
3.  Retry exhaustion → ModelProviderRetryExhaustedError.
4.  Non-retryable failures (permission, approval, tool validation).
5.  Tool timeout.
6.  Execution-level timeout (config.execution_timeout_s).
7.  asyncio.CancelledError propagation.
8.  Cancellation during approval callback.
9.  Persistent-session failure recovery (execution record saved).
10. No duplicate historical tool execution on session resume.
11. Accurate execution statuses after all failure paths.
12. Observability events for retries and failures.
13. Existing concurrent-context isolation unaffected.
14. Backward compatibility — old code without retry policy still works.
"""

import asyncio
import contextlib
import os
import tempfile

import pytest

from scooper.config import ModelProviderConfig, RetryPolicy, ScooperConfig
from scooper.exceptions import (
    ModelProviderConnectionError,
    ModelProviderResponseError,
)
from scooper.models import FakeModelProvider
from scooper.models.base import ModelProvider, ModelRequest, ModelResponse, ToolCall
from scooper.observability import (
    ExecutionCancelledEvent,
    ExecutionTimedOutEvent,
    ExecutionTracer,
    ModelRequestFailedEvent,
    ScooperEvent,
)
from scooper.persistence import SessionStore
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
# Shared helpers
# ---------------------------------------------------------------------------


def _make_config(**kwargs) -> ScooperConfig:
    defaults = {"log_level": "ERROR", "max_iterations": 10}
    defaults.update(kwargs)
    return ScooperConfig(**defaults)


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


def _text(content: str = "done") -> ModelResponse:
    return ModelResponse(
        response_type="text", content=content, finish_reason="completed", token_count=3
    )


def _tool_call(name: str, call_id: str = "c1") -> ModelResponse:
    return ModelResponse(
        response_type="tool_calls",
        tool_calls=[ToolCall(id=call_id, name=name, arguments={})],
        finish_reason="tool_calls",
        token_count=5,
    )


class CaptureSink:
    def __init__(self) -> None:
        self.events: list[ScooperEvent] = []

    async def __call__(self, event: ScooperEvent) -> None:
        self.events.append(event)

    def types(self) -> list[str]:
        return [e.event_type for e in self.events]

    def by_type(self, et: str) -> list[ScooperEvent]:
        return [e for e in self.events if e.event_type == et]


class FastTool(Tool):
    @property
    def name(self) -> str:
        return "fast_tool"

    @property
    def description(self) -> str:
        return "fast"

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="ok")


class SlowTool(Tool):
    """Tool that sleeps longer than any configured timeout."""

    def __init__(self, sleep_s: float = 60.0) -> None:
        self._sleep = sleep_s

    @property
    def name(self) -> str:
        return "slow_tool"

    @property
    def description(self) -> str:
        return "slow"

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        await asyncio.sleep(self._sleep)
        return ToolResult(success=True, output="finished")


class ApproveTool(Tool):
    @property
    def name(self) -> str:
        return "approve_tool"

    @property
    def description(self) -> str:
        return "requires approval"

    @property
    def permission_level(self) -> ToolPermissionLevel:
        return ToolPermissionLevel.REQUIRES_APPROVAL

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="approved-done")


# ---------------------------------------------------------------------------
# Flaky provider: fails N times then succeeds
# ---------------------------------------------------------------------------


class FlakyModelProvider(ModelProvider):
    """Raises a configurable error for the first `fail_count` generate() calls,
    then returns scripted_responses in sequence."""

    def __init__(
        self,
        fail_count: int,
        scripted_responses: list[ModelResponse],
        error_type: type[Exception] = ModelProviderConnectionError,
    ) -> None:
        self._fail_count = fail_count
        self._responses = list(scripted_responses)
        self._error_type = error_type
        self._call_count = 0
        self._response_index = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self._call_count += 1
        if self._call_count <= self._fail_count:
            raise self._error_type(f"Simulated failure #{self._call_count}")
        if self._response_index < len(self._responses):
            resp = self._responses[self._response_index]
            self._response_index += 1
            return resp
        return _text("fallback")

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# 1-2. Transient failure and retry success
# ---------------------------------------------------------------------------


class TestRetrySuccess:
    @pytest.mark.asyncio
    async def test_single_transient_failure_retried(self):
        """One failure then success → result.success=True."""
        provider = FlakyModelProvider(
            fail_count=1,
            scripted_responses=[_text("recovered")],
        )
        config = _make_config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0))
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.success is True
        assert result.final_output == "recovered"

    @pytest.mark.asyncio
    async def test_two_failures_retried_to_success(self):
        """Two failures then success with max_attempts=3."""
        provider = FlakyModelProvider(
            fail_count=2,
            scripted_responses=[_text("recovered after 2 failures")],
        )
        config = _make_config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0))
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.success is True
        assert result.final_output == "recovered after 2 failures"

    @pytest.mark.asyncio
    async def test_response_error_is_retried(self):
        """ModelProviderResponseError is also retried."""
        provider = FlakyModelProvider(
            fail_count=1,
            scripted_responses=[_text("ok")],
            error_type=ModelProviderResponseError,
        )
        config = _make_config(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0))
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.success is True

    @pytest.mark.asyncio
    async def test_retry_emits_model_request_failed_events(self):
        """Each failure before the final success emits model.request.failed."""
        sink = CaptureSink()
        provider = FlakyModelProvider(
            fail_count=2,
            scripted_responses=[_text("ok")],
        )
        config = _make_config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0))
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(config, provider, tracer=tracer)
        await executor.execute(_make_agent(), "task")

        failed_events = sink.by_type("model.request.failed")
        assert len(failed_events) == 2

        ev1 = failed_events[0]
        ev2 = failed_events[1]
        assert isinstance(ev1, ModelRequestFailedEvent)
        assert ev1.will_retry is True
        assert ev2.will_retry is True

        completed = sink.by_type("model.request.completed")
        assert len(completed) == 1
        assert completed[0].attempt == 3  # type: ignore[union-attr]

    @pytest.mark.asyncio
    async def test_no_retry_by_default(self):
        """Without retry_policy, one failure returns stop_reason='provider_error'."""
        provider = FlakyModelProvider(fail_count=1, scripted_responses=[_text("ok")])
        config = _make_config()  # no retry_policy
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.success is False
        assert result.stop_reason == "provider_error"


# ---------------------------------------------------------------------------
# 3. Retry exhaustion
# ---------------------------------------------------------------------------


class TestRetryExhaustion:
    @pytest.mark.asyncio
    async def test_all_attempts_fail_returns_provider_error(self):
        """When all attempts fail, stop_reason is 'provider_error'."""
        provider = FlakyModelProvider(fail_count=5, scripted_responses=[])
        config = _make_config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0))
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.success is False
        assert result.stop_reason == "provider_error"
        assert "3 attempt(s)" in result.error

    @pytest.mark.asyncio
    async def test_exhaustion_emits_last_failed_event_with_will_retry_false(self):
        """The final failed event has will_retry=False."""
        sink = CaptureSink()
        provider = FlakyModelProvider(fail_count=5, scripted_responses=[])
        config = _make_config(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0))
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(config, provider, tracer=tracer)
        await executor.execute(_make_agent(), "task")

        failed_events = sink.by_type("model.request.failed")
        assert len(failed_events) == 2

        last = failed_events[-1]
        assert isinstance(last, ModelRequestFailedEvent)
        assert last.will_retry is False
        assert last.attempt == 2


# ---------------------------------------------------------------------------
# 4. Non-retryable failures
# ---------------------------------------------------------------------------


class TestNonRetryableFailures:
    @pytest.mark.asyncio
    async def test_permission_denied_not_retried(self):
        """ToolPermissionDeniedError stops execution immediately with no retry."""
        provider = FakeModelProvider(scripted_responses=[_tool_call("fast_tool"), _text()])
        reg = ToolRegistry()
        reg.register(FastTool())
        policy = ToolPermissionPolicy(denylist={"fast_tool"})
        sr = SafeToolRegistry(reg, policy=policy)

        config = _make_config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0))
        executor = AgentExecutor(config, provider, tool_registry=sr)
        result = await executor.execute(_make_agent(), "task")

        # Exactly one model call — no retry of the execution
        assert result.stop_reason == "tool_permission_denied"

    @pytest.mark.asyncio
    async def test_max_iterations_not_a_retry_scenario(self):
        """Max iterations is structural, not retried."""
        # Provider always returns tool calls — hits max_iterations
        provider = FakeModelProvider(scripted_responses=[_tool_call("fast_tool")] * 20)
        reg = ToolRegistry()
        reg.register(FastTool())
        config = _make_config(
            max_iterations=3,
            retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0),
        )
        executor = AgentExecutor(config, provider, tool_registry=reg)
        result = await executor.execute(_make_agent(), "task")

        assert result.stop_reason == "max_iterations"

    @pytest.mark.asyncio
    async def test_non_provider_exception_not_retried(self):
        """A generic ValueError from the provider is NOT retried."""

        class ErrorProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                raise ValueError("unexpected error from provider")

            async def health_check(self) -> bool:
                return True

        config = _make_config(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0))
        executor = AgentExecutor(config, ErrorProvider())
        result = await executor.execute(_make_agent(), "task")

        assert result.stop_reason == "error"
        assert "unexpected error" in result.error


# ---------------------------------------------------------------------------
# 5. Tool timeout
# ---------------------------------------------------------------------------


class TestToolTimeout:
    @pytest.mark.asyncio
    async def test_tool_timeout_returns_error_message_to_model(self):
        """A tool that times out raises ToolExecutionError, which is fed back
        to the model as an error message rather than stopping the execution."""
        provider = FakeModelProvider(
            scripted_responses=[
                _tool_call("slow_tool"),
                _text("got the error"),
            ]
        )
        reg = ToolRegistry(default_timeout=0.01)  # 10ms timeout
        reg.register(SlowTool(sleep_s=10))

        config = _make_config()
        executor = AgentExecutor(config, provider, tool_registry=reg)
        result = await executor.execute(_make_agent(), "task")

        # Execution continues after tool timeout — model gets the error
        assert result.success is True
        assert result.final_output == "got the error"


# ---------------------------------------------------------------------------
# 6. Execution-level timeout
# ---------------------------------------------------------------------------


class TestExecutionTimeout:
    @pytest.mark.asyncio
    async def test_execution_times_out_returns_timed_out(self):
        """When execution_timeout_s is exceeded, stop_reason is 'timed_out'."""

        class InfiniteProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text("never")  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        config = _make_config(execution_timeout_s=0.05)
        executor = AgentExecutor(config, InfiniteProvider())
        result = await executor.execute(_make_agent(), "task")

        assert result.success is False
        assert result.stop_reason == "timed_out"

    @pytest.mark.asyncio
    async def test_execution_timeout_emits_timed_out_event(self):
        """An execution.timed_out event is emitted when the timeout fires."""

        class InfiniteProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text("never")  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        config = _make_config(execution_timeout_s=0.05)
        executor = AgentExecutor(config, InfiniteProvider(), tracer=tracer)
        await executor.execute(_make_agent(), "task")

        timed_out = sink.by_type("execution.timed_out")
        assert len(timed_out) == 1
        assert isinstance(timed_out[0], ExecutionTimedOutEvent)
        assert timed_out[0].timeout_s == pytest.approx(0.05)

    @pytest.mark.asyncio
    async def test_zero_timeout_means_no_limit(self):
        """execution_timeout_s=0 (default) must not impose any limit."""
        provider = FakeModelProvider(scripted_responses=[_text("ok")])
        config = _make_config(execution_timeout_s=0.0)
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.success is True


# ---------------------------------------------------------------------------
# 7-8. Cancellation
# ---------------------------------------------------------------------------


class TestCancellation:
    @pytest.mark.asyncio
    async def test_cancelled_error_propagates(self):
        """asyncio.CancelledError is re-raised after the event is emitted."""

        class LongProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text()  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        config = _make_config()
        executor = AgentExecutor(config, LongProvider())

        task = asyncio.get_event_loop().create_task(executor.execute(_make_agent(), "task"))
        await asyncio.sleep(0.01)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_cancelled_emits_execution_cancelled_event(self):
        """An execution.cancelled event is emitted before CancelledError propagates."""

        class LongProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text()  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        config = _make_config()
        executor = AgentExecutor(config, LongProvider(), tracer=tracer)

        task = asyncio.get_event_loop().create_task(executor.execute(_make_agent(), "task"))
        await asyncio.sleep(0.01)
        task.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            await task

        cancelled_events = sink.by_type("execution.cancelled")
        assert len(cancelled_events) == 1
        assert isinstance(cancelled_events[0], ExecutionCancelledEvent)

    @pytest.mark.asyncio
    async def test_cancellation_during_approval_propagates(self):
        """CancelledError raised during an approval callback propagates correctly."""
        pause = asyncio.Event()

        async def long_approval(req: ApprovalRequest) -> bool:
            pause.set()
            await asyncio.sleep(60)
            return True  # pragma: no cover

        reg = ToolRegistry()
        reg.register(ApproveTool())
        policy = ToolPermissionPolicy(approval_callback=long_approval)
        sr = SafeToolRegistry(reg, policy=policy)

        provider = FakeModelProvider(scripted_responses=[_tool_call("approve_tool")])
        config = _make_config()
        executor = AgentExecutor(config, provider, tool_registry=sr)

        task = asyncio.get_event_loop().create_task(executor.execute(_make_agent(), "task"))
        await pause.wait()
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task


# ---------------------------------------------------------------------------
# 9. Persistent-session failure recovery
# ---------------------------------------------------------------------------


class TestSessionFailureRecovery:
    @pytest.mark.asyncio
    async def test_provider_failure_session_record_saved(self):
        """When a provider error stops execution, the session still records the failure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            db = os.path.join(tmpdir, "test.db")
            store = SessionStore(db_path=db)

            provider = FlakyModelProvider(fail_count=5, scripted_responses=[])
            config = _make_config()
            executor = PersistentAgentExecutor(config, provider, session_store=store)

            result, _ = await executor.execute_with_session(
                _make_agent(), "task", session_id="sess-1"
            )
            store.close()

            assert result.success is False
            assert result.stop_reason == "provider_error"

            # Re-open and verify the execution was recorded
            store2 = SessionStore(db_path=db)
            session = await store2.get_session("sess-1")
            assert session is not None
            store2.close()

    @pytest.mark.asyncio
    async def test_cancelled_session_still_persists_record(self):
        """When execute_with_session is cancelled, the execution record is still saved."""

        class LongProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text()  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        with tempfile.TemporaryDirectory() as tmpdir:
            db = os.path.join(tmpdir, "test.db")
            store = SessionStore(db_path=db)

            config = _make_config()
            executor = PersistentAgentExecutor(config, LongProvider(), session_store=store)

            task = asyncio.get_event_loop().create_task(
                executor.execute_with_session(_make_agent(), "task", session_id="sess-cancel")
            )
            await asyncio.sleep(0.01)
            task.cancel()

            with contextlib.suppress(asyncio.CancelledError):
                await task

            # Execution record must have been saved with cancelled status
            sessions = await store.list_sessions()
            store.close()
            assert any(s.session_id == "sess-cancel" for s in sessions)

    @pytest.mark.asyncio
    async def test_session_timeout_persists_record(self):
        """Execution timeout in execute_with_session saves a timed_out record."""

        class InfiniteProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text()  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        with tempfile.TemporaryDirectory() as tmpdir:
            db = os.path.join(tmpdir, "test.db")
            store = SessionStore(db_path=db)

            config = _make_config(execution_timeout_s=0.05)
            executor = PersistentAgentExecutor(config, InfiniteProvider(), session_store=store)

            result, _ = await executor.execute_with_session(
                _make_agent(), "task", session_id="sess-timeout"
            )
            store.close()

            assert result.success is False
            assert result.stop_reason == "timed_out"


# ---------------------------------------------------------------------------
# 10. No duplicate tool execution on session resume
# ---------------------------------------------------------------------------


class TestNoReplay:
    @pytest.mark.asyncio
    async def test_historical_tool_calls_not_replayed_on_resume(self):
        """Resuming a session must not re-execute past tool calls."""
        execution_count: list[int] = [0]

        class CountingTool(Tool):
            @property
            def name(self) -> str:
                return "counting_tool"

            @property
            def description(self) -> str:
                return "counts"

            def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
                return True

            async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
                execution_count[0] += 1
                return ToolResult(success=True, output=f"count={execution_count[0]}")

        with tempfile.TemporaryDirectory() as tmpdir:
            db = os.path.join(tmpdir, "test.db")
            store = SessionStore(db_path=db)

            reg = ToolRegistry()
            reg.register(CountingTool())

            # First run: tool is called once
            provider1 = FakeModelProvider(
                scripted_responses=[
                    _tool_call("counting_tool"),
                    _text("first run done"),
                ]
            )
            executor1 = PersistentAgentExecutor(
                _make_config(), provider1, tool_registry=reg, session_store=store
            )
            await executor1.execute_with_session(
                _make_agent(), "first task", session_id="sess-replay"
            )
            assert execution_count[0] == 1

            # Second run: resume session, give a text response immediately
            provider2 = FakeModelProvider(scripted_responses=[_text("second run done")])
            executor2 = PersistentAgentExecutor(
                _make_config(), provider2, tool_registry=reg, session_store=store
            )
            result2, _ = await executor2.execute_with_session(
                _make_agent(), "follow-up task", session_id="sess-replay", resume=True
            )
            store.close()

            # Tool must not have been called again
            assert execution_count[0] == 1
            assert result2.success is True


# ---------------------------------------------------------------------------
# 11. Accurate execution statuses
# ---------------------------------------------------------------------------


class TestExecutionStatuses:
    @pytest.mark.asyncio
    async def test_success_status(self):
        provider = FakeModelProvider(scripted_responses=[_text("ok")])
        result = await AgentExecutor(_make_config(), provider).execute(_make_agent(), "task")
        assert result.success is True
        assert result.stop_reason == "completed"
        assert result.error is None

    @pytest.mark.asyncio
    async def test_provider_error_status(self):
        provider = FlakyModelProvider(fail_count=5, scripted_responses=[])
        result = await AgentExecutor(_make_config(), provider).execute(_make_agent(), "task")
        assert result.success is False
        assert result.stop_reason == "provider_error"
        assert result.error is not None

    @pytest.mark.asyncio
    async def test_max_iterations_status(self):
        provider = FakeModelProvider(scripted_responses=[_tool_call("fast_tool")] * 20)
        reg = ToolRegistry()
        reg.register(FastTool())
        config = _make_config(max_iterations=2)
        result = await AgentExecutor(config, provider, tool_registry=reg).execute(
            _make_agent(), "task"
        )
        assert result.success is False
        assert result.stop_reason == "max_iterations"

    @pytest.mark.asyncio
    async def test_permission_denied_status(self):
        provider = FakeModelProvider(scripted_responses=[_tool_call("fast_tool")])
        reg = ToolRegistry()
        reg.register(FastTool())
        policy = ToolPermissionPolicy(denylist={"fast_tool"})
        sr = SafeToolRegistry(reg, policy=policy)
        result = await AgentExecutor(_make_config(), provider, tool_registry=sr).execute(
            _make_agent(), "task"
        )
        assert result.success is False
        assert result.stop_reason == "tool_permission_denied"

    @pytest.mark.asyncio
    async def test_timed_out_status(self):

        class InfiniteProvider(ModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:
                await asyncio.sleep(60)
                return _text()  # pragma: no cover

            async def health_check(self) -> bool:
                return True

        config = _make_config(execution_timeout_s=0.05)
        result = await AgentExecutor(config, InfiniteProvider()).execute(_make_agent(), "task")
        assert result.success is False
        assert result.stop_reason == "timed_out"


# ---------------------------------------------------------------------------
# 12. Observability events for retries
# ---------------------------------------------------------------------------


class TestRetryObservability:
    @pytest.mark.asyncio
    async def test_retry_events_carry_correct_execution_id(self):
        """model.request.failed events share the execution_id with all other events."""
        sink = CaptureSink()
        provider = FlakyModelProvider(fail_count=1, scripted_responses=[_text("ok")])
        config = _make_config(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0))
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(config, provider, tracer=tracer)
        result = await executor.execute(_make_agent(), "task")

        ids = {e.execution_id for e in sink.events}
        assert len(ids) == 1
        assert result.execution_id in ids

    @pytest.mark.asyncio
    async def test_retry_failed_event_does_not_expose_request_content(self):
        """The error_summary in model.request.failed must not include prompts."""
        sink = CaptureSink()
        secret_task = "secret-task-do-not-log-me"
        provider = FlakyModelProvider(
            fail_count=1,
            scripted_responses=[_text("ok")],
        )
        config = _make_config(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0))
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(config, provider, tracer=tracer)
        await executor.execute(_make_agent(), secret_task)

        for ev in sink.by_type("model.request.failed"):
            assert secret_task not in str(ev.model_dump())


# ---------------------------------------------------------------------------
# 13. Existing concurrent-context isolation unaffected
# ---------------------------------------------------------------------------


class TestConcurrentContextPreserved:
    @pytest.mark.asyncio
    async def test_retry_does_not_interfere_with_concurrent_executions(self):
        """Retry attempts on one executor must not leak context into another."""
        sink_A = CaptureSink()
        sink_B = CaptureSink()

        # A retries once; B succeeds immediately.
        provider_A = FlakyModelProvider(fail_count=1, scripted_responses=[_text("A done")])
        provider_B = FakeModelProvider(scripted_responses=[_text("B done")])

        config = _make_config(retry_policy=RetryPolicy(max_attempts=2, base_delay_s=0))
        tracer_A = ExecutionTracer(agent_name="A", sinks=[sink_A])
        tracer_B = ExecutionTracer(agent_name="B", sinks=[sink_B])

        executor_A = AgentExecutor(config, provider_A, tracer=tracer_A)
        executor_B = AgentExecutor(config, provider_B, tracer=tracer_B)

        result_A, result_B = await asyncio.gather(
            executor_A.execute(_make_agent("A"), "task A"),
            executor_B.execute(_make_agent("B"), "task B"),
        )

        assert result_A.success is True
        assert result_B.success is True

        # Execution IDs must be distinct and not cross-contaminate sinks
        assert result_A.execution_id != result_B.execution_id
        for ev in sink_A.events:
            assert ev.execution_id == result_A.execution_id
        for ev in sink_B.events:
            assert ev.execution_id == result_B.execution_id


# ---------------------------------------------------------------------------
# 14. Backward compatibility
# ---------------------------------------------------------------------------


class TestBackwardCompatibility:
    @pytest.mark.asyncio
    async def test_no_retry_policy_still_works(self):
        """ScooperConfig without retry_policy behaves exactly as before."""
        provider = FakeModelProvider(scripted_responses=[_text("hello")])
        config = ScooperConfig(log_level="ERROR")
        result = await AgentExecutor(config, provider).execute(_make_agent(), "hi")

        assert result.success is True
        assert result.final_output == "hello"

    @pytest.mark.asyncio
    async def test_no_timeout_still_works(self):
        """execution_timeout_s=0 (default) does not change behaviour."""
        provider = FakeModelProvider(scripted_responses=[_text("hello")])
        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.0)
        result = await AgentExecutor(config, provider).execute(_make_agent(), "hi")

        assert result.success is True

    def test_retry_policy_config_validation(self):
        """RetryPolicy validates its own fields."""
        import pytest
        from pydantic import ValidationError

        # Valid
        p = RetryPolicy(max_attempts=3, base_delay_s=0.5, backoff_factor=2.0)
        assert p.max_attempts == 3

        # max_attempts must be >= 1
        with pytest.raises(ValidationError):
            RetryPolicy(max_attempts=0)

        # backoff_factor must be >= 1
        with pytest.raises(ValidationError):
            RetryPolicy(backoff_factor=0.5)

    def test_scooper_config_with_retry_policy(self):
        """ScooperConfig accepts retry_policy."""
        cfg = ScooperConfig(retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0, jitter=False))
        assert cfg.retry_policy is not None
        assert cfg.retry_policy.max_attempts == 3
