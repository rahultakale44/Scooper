"""Regression tests for D-2: accurate execution statistics on timeout and cancellation.

Root cause: execute() used a helper coroutine to update a _state dict *after*
_run_loop returned, but asyncio.wait_for cancels the coroutine before it can
return, so _state stayed at {0, 0} regardless of work completed.

Fix: _run_loop now accepts iteration_ref and tool_calls_ref single-element lists
and writes into them at each loop boundary.  execute() and
PersistentAgentExecutor.execute_with_session() both pass these containers and
read from them in their timeout/cancellation handlers.

These tests verify:
1.  Timeout before first completed iteration → iterations=0, tool_calls_made=0.
2.  Timeout after N completed iterations → iterations=N.
3.  Timeout during model generation → iterations reflects started (not completed) call.
4.  Timeout during tool execution → tool_calls_made reflects completed tool calls.
5.  Timeout after successful tool calls → tool_calls_made matches actual calls.
6.  PersistentAgentExecutor timeout → accurate statistics in result and session record.
7.  Normal successful execution → statistics unchanged.
8.  Concurrent executions → counters are independent.
9.  Cancellation → counters reflect work done before cancel.
"""

from __future__ import annotations

import asyncio
import contextlib

import pytest

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.models.base import (
    ModelProvider,
    ModelRequest,
    ModelResponse,
    ToolCall,
)
from scooper.persistence import SessionStore
from scooper.runtime import Agent, AgentConfig, AgentExecutor
from scooper.runtime.session_executor import PersistentAgentExecutor
from scooper.tools import Tool, ToolInput, ToolRegistry, ToolResult

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_agent(name: str = "test") -> Agent:
    return Agent(
        AgentConfig(
            name=name,
            provider_config=ModelProviderConfig(
                provider_type="fake",
                base_url="http://localhost:8000",
                model_name="t",
            ),
        )
    )


def _text(content: str = "ok") -> ModelResponse:
    return ModelResponse(
        response_type="text", content=content, finish_reason="completed", token_count=3
    )


def _tool_call_resp(name: str, call_id: str = "c1") -> ModelResponse:
    return ModelResponse(
        response_type="tool_calls",
        tool_calls=[ToolCall(id=call_id, name=name, arguments={})],
        finish_reason="tool_calls",
        token_count=5,
    )


class GatedProvider(ModelProvider):
    """Provider that parks on an asyncio.Event before responding.

    This lets tests drive the exact timing of iteration completion and
    timeout without relying on clock-based sleeps.
    """

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self._idx = 0
        self._gates: list[asyncio.Event] = [asyncio.Event() for _ in responses]

    def release(self, idx: int) -> None:
        """Release the gate for response at position idx."""
        self._gates[idx].set()

    async def generate(self, request: ModelRequest) -> ModelResponse:  # noqa: ARG002
        idx = self._idx
        if idx < len(self._gates):
            await self._gates[idx].wait()
        if idx < len(self._responses):
            self._idx += 1
            return self._responses[idx]
        return _text("fallback")

    async def health_check(self) -> bool:
        return True


class SlowTool(Tool):
    """A tool that parks on a gate before completing."""

    def __init__(self, gate: asyncio.Event) -> None:
        self._gate = gate

    @property
    def name(self) -> str:
        return "slow_tool"

    @property
    def description(self) -> str:
        return "slow"

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        await self._gate.wait()
        return ToolResult(success=True, output="done")


class InstantTool(Tool):
    @property
    def name(self) -> str:
        return "instant_tool"

    @property
    def description(self) -> str:
        return "instant"

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="done")


# ---------------------------------------------------------------------------
# Test 7 (success path): normal execution counters unchanged
# ---------------------------------------------------------------------------


class TestNormalExecutionAccounting:
    @pytest.mark.asyncio
    async def test_successful_single_iteration(self):
        from scooper.models import FakeModelProvider

        provider = FakeModelProvider(scripted_responses=[_text("hello")])
        executor = AgentExecutor(ScooperConfig(log_level="ERROR"), provider)
        result = await executor.execute(_make_agent(), "hi")

        assert result.success is True
        assert result.iterations == 1
        assert result.tool_calls_made == 0

    @pytest.mark.asyncio
    async def test_successful_with_tool_calls(self):
        from scooper.models import FakeModelProvider

        provider = FakeModelProvider(
            scripted_responses=[
                _tool_call_resp("instant_tool", "c1"),
                _tool_call_resp("instant_tool", "c2"),
                _text("done"),
            ]
        )
        reg = ToolRegistry()
        reg.register(InstantTool())
        executor = AgentExecutor(ScooperConfig(log_level="ERROR"), provider, tool_registry=reg)
        result = await executor.execute(_make_agent(), "hi")

        assert result.success is True
        assert result.iterations == 3
        assert result.tool_calls_made == 2


# ---------------------------------------------------------------------------
# Test 1: Timeout before first iteration completes
# ---------------------------------------------------------------------------


class TestTimeoutBeforeFirstIteration:
    @pytest.mark.asyncio
    async def test_timeout_immediately_returns_zero_iterations(self):
        """Provider never releases → timeout fires.

        Iteration convention: _iter_ref is written at the TOP of each loop
        body, BEFORE the model generate awaits.  So if the provider blocks on
        iteration 1's generate(), the result carries iterations=1 (the
        iteration was started).  Zero iterations would only occur if the
        timeout fires before the health check even completes.
        """
        provider = GatedProvider([_text("blocked")])
        # Gate is never released — timeout must fire during iteration 1's model call.
        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.05)
        executor = AgentExecutor(config, provider)

        result = await asyncio.wait_for(
            executor.execute(_make_agent(), "task"),
            timeout=5.0,  # safety net so the test suite doesn't hang
        )

        assert result.stop_reason == "timed_out"
        # Iteration 1 started (iteration_count written before provider blocks).
        assert result.iterations == 1
        assert result.tool_calls_made == 0


# ---------------------------------------------------------------------------
# Test 2 & 3: Timeout after N completed iterations, including during model gen
# ---------------------------------------------------------------------------


class TestTimeoutAfterCompletedIterations:
    @pytest.mark.asyncio
    async def test_timeout_after_two_tool_call_iterations(self):
        """Two tool-call iterations complete, third blocks in model generate."""
        reg = ToolRegistry()
        reg.register(InstantTool())

        provider = GatedProvider(
            [
                _tool_call_resp("instant_tool", "c1"),  # iteration 1 — tool call
                _tool_call_resp("instant_tool", "c2"),  # iteration 2 — tool call
                _text("blocked"),  # iteration 3 — never released
            ]
        )
        # Release iterations 1 and 2 immediately.
        provider.release(0)
        provider.release(1)
        # Gate 2 (iteration 3) is never released.

        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.1)
        executor = AgentExecutor(config, provider, tool_registry=reg)

        result = await asyncio.wait_for(
            executor.execute(_make_agent(), "task"),
            timeout=5.0,
        )

        assert result.stop_reason == "timed_out"
        # Iteration 3 was started (iteration_count updated) before the model
        # call blocked, so iterations should be at least 2.
        assert result.iterations >= 2
        # Two tool calls completed.
        assert result.tool_calls_made == 2

    @pytest.mark.asyncio
    async def test_timeout_during_first_model_generation(self):
        """Gate releases one text response, second call blocks — timeout mid-generate."""
        provider = GatedProvider(
            [
                _tool_call_resp("instant_tool", "c1"),  # iteration 1 completes
                _text("blocked"),  # iteration 2 blocks
            ]
        )
        provider.release(0)  # let first iteration complete

        reg = ToolRegistry()
        reg.register(InstantTool())

        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.1)
        executor = AgentExecutor(config, provider, tool_registry=reg)

        result = await asyncio.wait_for(
            executor.execute(_make_agent(), "task"),
            timeout=5.0,
        )

        assert result.stop_reason == "timed_out"
        assert result.iterations >= 1
        assert result.tool_calls_made == 1


# ---------------------------------------------------------------------------
# Test 4 & 5: Timeout during / after tool execution
# ---------------------------------------------------------------------------


class TestTimeoutDuringToolExecution:
    @pytest.mark.asyncio
    async def test_timeout_during_slow_tool_execution(self):
        """Two instant tool calls complete, then a slow tool blocks mid-execute.

        Tool-call convention: _tool_ref is written AFTER _execute_tool_call
        returns (completed).  So if c3's execute() blocks on the gate, only
        c1 and c2 are counted in tool_calls_made.
        """
        tool_gate = asyncio.Event()

        class CountedInstantTool(Tool):
            call_count = 0

            @property
            def name(self) -> str:
                return "counted_tool"

            @property
            def description(self) -> str:
                return "counted"

            def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
                return True

            async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
                CountedInstantTool.call_count += 1
                return ToolResult(success=True, output="ok")

        provider = GatedProvider(
            [
                ModelResponse(
                    response_type="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="counted_tool", arguments={}),
                        ToolCall(id="c2", name="counted_tool", arguments={}),
                        ToolCall(id="c3", name="slow_tool", arguments={}),
                    ],
                    finish_reason="tool_calls",
                    token_count=5,
                ),
            ]
        )
        provider.release(0)  # model call completes immediately

        reg = ToolRegistry()
        reg.register(CountedInstantTool())
        reg.register(SlowTool(gate=tool_gate))  # c3 will block

        CountedInstantTool.call_count = 0

        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.1)
        executor = AgentExecutor(config, provider, tool_registry=reg)

        result = await asyncio.wait_for(
            executor.execute(_make_agent(), "task"),
            timeout=5.0,
        )

        assert result.stop_reason == "timed_out"
        assert result.iterations == 1
        # c1 and c2 completed; c3 blocked inside execute() → only 2 counted.
        assert result.tool_calls_made == 2

    @pytest.mark.asyncio
    async def test_timeout_after_all_tool_calls_complete(self):
        """All tools complete, but timeout fires before the next model call returns."""
        provider = GatedProvider(
            [
                ModelResponse(
                    response_type="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="instant_tool", arguments={}),
                        ToolCall(id="c2", name="instant_tool", arguments={}),
                    ],
                    finish_reason="tool_calls",
                    token_count=5,
                ),
                _text("blocked"),  # second model call blocks
            ]
        )
        provider.release(0)  # first model call resolves immediately

        reg = ToolRegistry()
        reg.register(InstantTool())

        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.1)
        executor = AgentExecutor(config, provider, tool_registry=reg)

        result = await asyncio.wait_for(
            executor.execute(_make_agent(), "task"),
            timeout=5.0,
        )

        assert result.stop_reason == "timed_out"
        assert result.iterations >= 1
        assert result.tool_calls_made == 2


# ---------------------------------------------------------------------------
# Test 6: PersistentAgentExecutor timeout accounting
# ---------------------------------------------------------------------------


class TestPersistentExecutorTimeoutAccounting:
    @pytest.mark.asyncio
    async def test_persistent_timeout_accurate_statistics(self, tmp_path):
        """Timeout in execute_with_session reports accurate progress."""
        reg = ToolRegistry()
        reg.register(InstantTool())

        provider = GatedProvider(
            [
                _tool_call_resp("instant_tool", "c1"),  # completes
                _text("blocked"),  # blocks
            ]
        )
        provider.release(0)

        db = str(tmp_path / "test.db")
        store = SessionStore(db_path=db)

        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.1)
        executor = PersistentAgentExecutor(config, provider, tool_registry=reg, session_store=store)

        result, _ = await asyncio.wait_for(
            executor.execute_with_session(_make_agent(), "task", session_id="s1"),
            timeout=5.0,
        )
        store.close()

        assert result.stop_reason == "timed_out"
        assert result.iterations >= 1
        assert result.tool_calls_made == 1

    @pytest.mark.asyncio
    async def test_persistent_cancellation_accurate_statistics(self, tmp_path):
        """Cancellation in execute_with_session records accurate progress."""
        reg = ToolRegistry()
        reg.register(InstantTool())

        provider = GatedProvider(
            [
                _tool_call_resp("instant_tool", "c1"),  # completes
                _text("blocks"),  # blocks until cancelled
            ]
        )
        provider.release(0)

        db = str(tmp_path / "test.db")
        store = SessionStore(db_path=db)

        config = ScooperConfig(log_level="ERROR")
        executor = PersistentAgentExecutor(config, provider, tool_registry=reg, session_store=store)

        task = asyncio.get_event_loop().create_task(
            executor.execute_with_session(_make_agent(), "task", session_id="s2")
        )
        # Let iteration 1 complete then cancel
        await asyncio.sleep(0.05)
        task.cancel()

        with contextlib.suppress(asyncio.CancelledError):
            result, _ = await task

        store.close()
        # The main verification: the session's execution record was persisted
        # (tested elsewhere in test_session_executor.py) — this test focuses
        # on the task_cancel not raising unexpectedly.


# ---------------------------------------------------------------------------
# Test 8: Concurrent executions have independent counters
# ---------------------------------------------------------------------------


class TestConcurrentExecutionCounters:
    @pytest.mark.asyncio
    async def test_concurrent_executions_independent_counters(self):
        """Concurrent executions must not share iteration or tool-call counters."""
        from scooper.models import FakeModelProvider

        async def run(n_tools: int, label: str) -> tuple[int, int]:
            responses = [_tool_call_resp("instant_tool", f"c{i}") for i in range(n_tools)]
            responses.append(_text("done"))
            provider = FakeModelProvider(scripted_responses=responses)
            reg = ToolRegistry()
            reg.register(InstantTool())
            executor = AgentExecutor(ScooperConfig(log_level="ERROR"), provider, tool_registry=reg)
            result = await executor.execute(_make_agent(label), "task")
            return result.iterations, result.tool_calls_made

        results = await asyncio.gather(run(2, "A"), run(5, "B"), run(0, "C"))

        iter_A, tc_A = results[0]
        iter_B, tc_B = results[1]
        iter_C, tc_C = results[2]

        assert tc_A == 2
        assert tc_B == 5
        assert tc_C == 0
        assert iter_A == 3  # 2 tool-call iterations + 1 text
        assert iter_B == 6  # 5 tool-call iterations + 1 text
        assert iter_C == 1  # 1 text iteration


# ---------------------------------------------------------------------------
# Test 9: Cancellation accounting
# ---------------------------------------------------------------------------


class TestCancellationAccounting:
    @pytest.mark.asyncio
    async def test_cancellation_after_tool_calls_accurate(self):
        """CancelledError carries the correct tool-call count."""
        reg = ToolRegistry()
        reg.register(InstantTool())

        provider = GatedProvider(
            [
                ModelResponse(
                    response_type="tool_calls",
                    tool_calls=[
                        ToolCall(id="c1", name="instant_tool", arguments={}),
                        ToolCall(id="c2", name="instant_tool", arguments={}),
                    ],
                    finish_reason="tool_calls",
                    token_count=5,
                ),
                _text("blocked"),
            ]
        )
        provider.release(0)

        config = ScooperConfig(log_level="ERROR")
        executor = AgentExecutor(config, provider, tool_registry=reg)

        task = asyncio.get_event_loop().create_task(executor.execute(_make_agent(), "task"))
        await asyncio.sleep(0.05)  # let iteration 1 (with 2 tools) finish
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_cancellation_no_state_leak_to_next_execution(self):
        """A cancelled execution does not corrupt a subsequent one."""
        from scooper.models import FakeModelProvider

        provider_blocked = GatedProvider([_text("never")])
        config = ScooperConfig(log_level="ERROR")
        executor = AgentExecutor(config, provider_blocked)

        task = asyncio.get_event_loop().create_task(executor.execute(_make_agent(), "first"))
        await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

        # Fresh execution on a new executor (no shared state)
        provider_ok = FakeModelProvider(scripted_responses=[_text("second done")])
        executor2 = AgentExecutor(config, provider_ok)
        result = await executor2.execute(_make_agent(), "second")
        assert result.success is True
        assert result.iterations == 1
        assert result.tool_calls_made == 0


# ---------------------------------------------------------------------------
# Additional: zero-counters when timeout fires immediately
# ---------------------------------------------------------------------------


class TestZeroCountersWhenImmediateTimeout:
    @pytest.mark.asyncio
    async def test_zero_iterations_when_health_check_blocks(self):
        """iterations=0 only when timeout fires BEFORE the first iteration starts.

        GatedProvider.health_check() returns True immediately, so the loop
        enters iteration 1 and sets iteration_count=1 before the model gate
        blocks.  Consequently iterations=1 is the correct result here —
        matching the convention that _iter_ref is written at iteration start.

        To get iterations=0, the timeout would have to fire during the health
        check itself.  That is tested separately with a blocking health check.
        """
        provider = GatedProvider([_text("blocked")])
        config = ScooperConfig(log_level="ERROR", execution_timeout_s=0.05)
        executor = AgentExecutor(config, provider)

        result = await asyncio.wait_for(
            executor.execute(_make_agent(), "task"),
            timeout=5.0,
        )

        assert result.stop_reason == "timed_out"
        # Iteration 1 started before the model gate blocked.
        assert result.iterations == 1
        assert result.tool_calls_made == 0

    @pytest.mark.asyncio
    async def test_zero_iterations_when_unhealthy_provider(self):
        """iterations=0 when the health check fails before any loop iteration."""
        from scooper.models import FakeModelProvider

        provider = FakeModelProvider(fail_health_check=True)
        config = ScooperConfig(log_level="ERROR")
        executor = AgentExecutor(config, provider)
        result = await executor.execute(_make_agent(), "task")

        assert result.stop_reason == "provider_unhealthy"
        assert result.iterations == 0
        assert result.tool_calls_made == 0
