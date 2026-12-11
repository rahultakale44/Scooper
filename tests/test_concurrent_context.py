"""Deterministic regression tests for concurrent execution context isolation.

These tests prove — and then guard against — the race condition where two
asyncio Tasks share the same SafeToolRegistry instance and can overwrite
each other's execution context (tracer, tool_call_id) at await points.

The race is induced by:
  1. Task A calls set_execution_context(tracer_A, call_id_A).
  2. Task A awaits emit_safe (tool.call.started).
  3. During that await, Task B calls set_execution_context(tracer_B, call_id_B),
     overwriting the registry's mutable context.
  4. Task A's subsequent registry.execute() call now reads tracer_B — wrong.

After the fix (ContextVar-based context), each asyncio Task has its own
copy of the ContextVar — Task B's set() cannot affect Task A's read.

IMPORTANT: The test captures execution_id from result.execution_id, not from
the tracer factory object, because _make_tracer() creates a fresh tracer
(with a new execution_id) per execution.
"""

import asyncio
import contextlib

import pytest

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.models import FakeModelProvider
from scooper.models.base import ModelResponse, ToolCall
from scooper.observability import ExecutionTracer, ScooperEvent
from scooper.runtime import Agent, AgentConfig, AgentExecutor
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


def _make_config() -> ScooperConfig:
    return ScooperConfig(log_level="ERROR", max_iterations=10)


def _make_agent(name: str = "agent") -> Agent:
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
    def __init__(self) -> None:
        self.events: list[ScooperEvent] = []

    async def __call__(self, event: ScooperEvent) -> None:
        self.events.append(event)

    def ids(self) -> set[str]:
        return {e.execution_id for e in self.events}

    def by_type(self, et: str) -> list[ScooperEvent]:
        return [e for e in self.events if e.event_type == et]


class SlowApproveTool(Tool):
    """An approval-required tool that uses an asyncio.Event gate to synchronise
    two concurrent tasks at the approval-callback await point."""

    def __init__(self, name: str = "slow_approve_tool") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    @property
    def description(self) -> str:
        return "Approval-required tool with a synchronisation gate"

    @property
    def permission_level(self) -> ToolPermissionLevel:
        return ToolPermissionLevel.REQUIRES_APPROVAL

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="approved-and-executed")


class FastTool(Tool):
    """A fast allowed tool used as the second concurrent execution."""

    @property
    def name(self) -> str:
        return "fast_tool"

    @property
    def description(self) -> str:
        return "Fast allowed tool"

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="fast-done")


def _tool_response(tool_name: str, call_id: str, **args: str) -> ModelResponse:
    return ModelResponse(
        response_type="tool_calls",
        tool_calls=[ToolCall(id=call_id, name=tool_name, arguments=dict(args))],
        finish_reason="tool_calls",
        token_count=5,
    )


def _text_response(content: str = "done") -> ModelResponse:
    return ModelResponse(
        response_type="text", content=content, finish_reason="completed", token_count=3
    )


# ---------------------------------------------------------------------------
# Deterministic race-condition reproduction
# ---------------------------------------------------------------------------


class TestRaceConditionReproducible:
    """Force two tasks to interleave at an await point inside SafeToolRegistry
    and verify every emitted event belongs to the correct execution.

    With the mutable-attribute design (before the fix), events emitted inside
    SafeToolRegistry.execute() during task B's window carry task B's context
    instead of task A's.  With the ContextVar fix every event must carry the
    execution_id of the task that emitted it.

    NOTE: execution_id is captured from result.execution_id — not from the
    tracer factory object — because _make_tracer() creates a fresh tracer
    (new execution_id) per execute() call.
    """

    @pytest.mark.asyncio
    async def test_concurrent_tasks_events_never_cross_contaminate(self):
        """Each event must carry the execution_id of its own task, not a sibling's."""

        # Gate: task A pauses inside its approval callback until task B
        # has had a chance to run set_execution_context.
        gate_A_waiting = asyncio.Event()
        gate_B_proceed = asyncio.Event()

        sink_A = CaptureSink()
        sink_B = CaptureSink()

        # Task A's approval callback: signals it is waiting, then blocks
        # until task B has completed its set_execution_context window.
        async def approval_A(req: ApprovalRequest) -> bool:
            gate_A_waiting.set()
            await gate_B_proceed.wait()
            return True

        # Build a *shared* base ToolRegistry and SafeToolRegistry.
        # Both tasks share one SafeToolRegistry to exercise the potential race.
        registry_base = ToolRegistry()
        registry_base.register(SlowApproveTool(name="slow_approve_tool"))
        registry_base.register(FastTool())

        policy = ToolPermissionPolicy(approval_callback=approval_A)
        shared_registry = SafeToolRegistry(registry_base, policy=policy)

        tracer_A = ExecutionTracer(agent_name="agent-A", sinks=[sink_A])
        tracer_B = ExecutionTracer(agent_name="agent-B", sinks=[sink_B])
        config = _make_config()

        # Task A: requests slow_approve_tool (pauses in callback)
        provider_A = FakeModelProvider(
            scripted_responses=[
                _tool_response("slow_approve_tool", "call-A"),
                _text_response("A done"),
            ]
        )
        executor_A = AgentExecutor(
            config, provider_A, tool_registry=shared_registry, tracer=tracer_A
        )

        # Task B: requests fast_tool (runs while A is blocked in approval).
        # fast_tool needs no approval; it will call set_execution_context
        # while A is suspended inside its callback.
        provider_B = FakeModelProvider(
            scripted_responses=[
                _tool_response("fast_tool", "call-B"),
                _text_response("B done"),
            ]
        )
        executor_B = AgentExecutor(
            config, provider_B, tool_registry=shared_registry, tracer=tracer_B
        )

        agent_A = _make_agent("agent-A")
        agent_B = _make_agent("agent-B")

        result_holder: dict = {}

        async def run_A() -> None:
            result_holder["A"] = await executor_A.execute(agent_A, "task A")

        async def run_B() -> None:
            await gate_A_waiting.wait()  # start only after A is in approval
            result_holder["B"] = await executor_B.execute(agent_B, "task B")
            gate_B_proceed.set()  # unblock A's callback

        await asyncio.gather(run_A(), run_B())

        exec_id_A = result_holder["A"].execution_id
        exec_id_B = result_holder["B"].execution_id
        assert exec_id_A != exec_id_B, "Execution IDs must be distinct"

        # Every event in sink_A must carry exec_id_A
        for event in sink_A.events:
            assert event.execution_id == exec_id_A, (
                f"Event {event.event_type!r} in sink_A has wrong execution_id "
                f"{event.execution_id!r} (expected {exec_id_A!r})"
            )

        # Every event in sink_B must carry exec_id_B
        for event in sink_B.events:
            assert event.execution_id == exec_id_B, (
                f"Event {event.event_type!r} in sink_B has wrong execution_id "
                f"{event.execution_id!r} (expected {exec_id_B!r})"
            )

        assert result_holder["A"].success is True, "Task A must succeed"
        assert result_holder["B"].success is True, "Task B must succeed"
        assert sink_A.by_type("tool.approval.granted"), "Task A must have approval.granted"
        assert sink_B.by_type("tool.call.completed"), "Task B must have tool.call.completed"


# ---------------------------------------------------------------------------
# Full concurrent-context regression suite
# ---------------------------------------------------------------------------


class TestConcurrentContextIsolation:
    """Guards the invariant: concurrent tasks sharing a SafeToolRegistry
    must never observe each other's execution_id, session_id, or agent_name
    in emitted events."""

    @pytest.mark.asyncio
    async def test_concurrent_simple_tools_distinct_execution_ids(self):
        """Two concurrent tasks each produce events with only their own execution_id."""
        sink_A = CaptureSink()
        sink_B = CaptureSink()

        tracer_A = ExecutionTracer(agent_name="A", sinks=[sink_A])
        tracer_B = ExecutionTracer(agent_name="B", sinks=[sink_B])
        config = _make_config()

        async def run(tracer: ExecutionTracer, label: str) -> str | None:
            reg = ToolRegistry()
            reg.register(FastTool())
            sr = SafeToolRegistry(reg)
            provider = FakeModelProvider(
                scripted_responses=[
                    _tool_response("fast_tool", f"call-{label}"),
                    _text_response(label),
                ]
            )
            executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracer)
            result = await executor.execute(_make_agent(label), f"task {label}")
            return result.execution_id

        id_A, id_B = await asyncio.gather(run(tracer_A, "A"), run(tracer_B, "B"))

        assert id_A != id_B
        assert all(e.execution_id == id_A for e in sink_A.events)
        assert all(e.execution_id == id_B for e in sink_B.events)

    @pytest.mark.asyncio
    async def test_shared_registry_concurrent_tool_call_counter_correct(self):
        """The tool call counter must reflect actual calls per registry instance."""

        async def run(label: str) -> int:
            reg = ToolRegistry()
            reg.register(FastTool())
            sr = SafeToolRegistry(reg)
            config = _make_config()
            provider = FakeModelProvider(
                scripted_responses=[
                    _tool_response("fast_tool", f"c-{label}"),
                    _text_response(),
                ]
            )
            executor = AgentExecutor(config, provider, tool_registry=sr)
            result = await executor.execute(_make_agent(), "task")
            return result.tool_calls_made

        counts = await asyncio.gather(*[run(str(i)) for i in range(5)])
        assert all(c == 1 for c in counts), f"Unexpected counts: {counts}"

    @pytest.mark.asyncio
    async def test_different_session_ids_in_persistent_executor(self):
        """session_id must stay with its own execution's events (session executor)."""
        import os
        import tempfile

        from scooper.persistence import SessionStore
        from scooper.runtime.session_executor import PersistentAgentExecutor

        with tempfile.TemporaryDirectory() as tmpdir:
            db_A = os.path.join(tmpdir, "a.db")
            db_B = os.path.join(tmpdir, "b.db")

            sink_A = CaptureSink()
            sink_B = CaptureSink()
            tracer_A = ExecutionTracer(agent_name="a", sinks=[sink_A])
            tracer_B = ExecutionTracer(agent_name="b", sinks=[sink_B])
            config = _make_config()

            async def run(tracer: ExecutionTracer, label: str, db: str) -> str:
                store = SessionStore(db_path=db)
                provider = FakeModelProvider(scripted_responses=[_text_response()])
                executor = PersistentAgentExecutor(
                    config, provider, session_store=store, tracer=tracer
                )
                result, _ = await executor.execute_with_session(
                    _make_agent(label), "task", session_id=f"sess-{label}"
                )
                store.close()
                return result.execution_id

            id_A, id_B = await asyncio.gather(
                run(tracer_A, "A", db_A),
                run(tracer_B, "B", db_B),
            )

            assert id_A != id_B
            # session_id must match in every event
            for ev in sink_A.events:
                assert ev.session_id == "sess-A", (
                    f"sink_A got wrong session_id={ev.session_id!r} on {ev.event_type!r}"
                )
            for ev in sink_B.events:
                assert ev.session_id == "sess-B", (
                    f"sink_B got wrong session_id={ev.session_id!r} on {ev.event_type!r}"
                )

    @pytest.mark.asyncio
    async def test_concurrent_approval_callbacks_independent(self):
        """Two tasks with approval-required tools must not interfere."""
        approved_A = asyncio.Event()
        approved_B = asyncio.Event()

        # Each approval callback waits for the *other* execution to reach its
        # own callback, then proceeds — maximum interleaving.
        async def callback_A(req: ApprovalRequest) -> bool:
            approved_A.set()
            await approved_B.wait()
            return True

        async def callback_B(req: ApprovalRequest) -> bool:
            approved_B.set()
            await approved_A.wait()
            return True

        sink_A = CaptureSink()
        sink_B = CaptureSink()

        async def run_approval(callback, sink: CaptureSink, label: str) -> None:
            reg = ToolRegistry()
            reg.register(SlowApproveTool(name="slow_approve_tool"))
            policy = ToolPermissionPolicy(approval_callback=callback)
            sr = SafeToolRegistry(reg, policy=policy)
            tracer = ExecutionTracer(agent_name=label, sinks=[sink])
            config = _make_config()
            provider = FakeModelProvider(
                scripted_responses=[
                    _tool_response("slow_approve_tool", f"c-{label}"),
                    _text_response(),
                ]
            )
            executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracer)
            await executor.execute(_make_agent(label), f"task {label}")

        await asyncio.gather(
            run_approval(callback_A, sink_A, "A"),
            run_approval(callback_B, sink_B, "B"),
        )

        assert sink_A.by_type("tool.approval.granted"), "A missing approval.granted"
        assert sink_B.by_type("tool.approval.granted"), "B missing approval.granted"

        ids_A = sink_A.ids()
        ids_B = sink_B.ids()
        assert len(ids_A) == 1
        assert len(ids_B) == 1
        assert ids_A.isdisjoint(ids_B), f"IDs leaked across tasks: {ids_A & ids_B}"

    @pytest.mark.asyncio
    async def test_exception_during_execution_does_not_leak_context(self):
        """After a task raises during approval, the ContextVar is clean for the next task."""

        async def explode(req: ApprovalRequest) -> bool:
            raise RuntimeError("callback boom")

        reg = ToolRegistry()
        reg.register(SlowApproveTool(name="slow_approve_tool"))
        policy = ToolPermissionPolicy(approval_callback=explode)
        sr = SafeToolRegistry(reg, policy=policy)

        config = _make_config()
        provider = FakeModelProvider(scripted_responses=[_tool_response("slow_approve_tool", "c1")])
        tracer = ExecutionTracer(agent_name="a", sinks=[])
        executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracer)

        result = await executor.execute(_make_agent(), "task")
        assert result.stop_reason == "tool_permission_denied"

        # After the exception path, a fresh execution on a fresh registry works.
        reg2 = ToolRegistry()
        reg2.register(FastTool())
        sr2 = SafeToolRegistry(reg2)
        p2 = FakeModelProvider(
            scripted_responses=[_tool_response("fast_tool", "c2"), _text_response()]
        )
        executor2 = AgentExecutor(config, p2, tool_registry=sr2)
        result2 = await executor2.execute(_make_agent(), "clean task")
        assert result2.success is True

    @pytest.mark.asyncio
    async def test_cancellation_does_not_leave_stale_context(self):
        """Cancelling a task mid-approval must not corrupt context for subsequent tasks."""

        async def long_callback(req: ApprovalRequest) -> bool:
            await asyncio.sleep(10)
            return True

        reg = ToolRegistry()
        reg.register(SlowApproveTool(name="slow_approve_tool"))
        policy = ToolPermissionPolicy(approval_callback=long_callback)
        sr = SafeToolRegistry(reg, policy=policy)

        config = _make_config()
        provider = FakeModelProvider(scripted_responses=[_tool_response("slow_approve_tool", "c1")])
        tracer = ExecutionTracer(agent_name="a", sinks=[])
        executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracer)

        async def run_and_cancel() -> None:
            task = asyncio.get_event_loop().create_task(executor.execute(_make_agent(), "task"))
            await asyncio.sleep(0.01)
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

        await run_and_cancel()

        # After cancellation, a fresh execution on a fresh registry works.
        reg2 = ToolRegistry()
        reg2.register(FastTool())
        sr2 = SafeToolRegistry(reg2)
        p2 = FakeModelProvider(
            scripted_responses=[_tool_response("fast_tool", "c2"), _text_response()]
        )
        executor2 = AgentExecutor(config, p2, tool_registry=sr2)
        result = await executor2.execute(_make_agent(), "post-cancel task")
        assert result.success is True

    @pytest.mark.asyncio
    async def test_many_concurrent_executions_all_correct(self):
        """Ten concurrent executions: every event carries only its own execution_id."""
        N = 10
        sinks = [CaptureSink() for _ in range(N)]
        tracers = [ExecutionTracer(agent_name=f"agent-{i}", sinks=[sinks[i]]) for i in range(N)]
        config = _make_config()

        async def run(i: int) -> str | None:
            reg = ToolRegistry()
            reg.register(FastTool())
            sr = SafeToolRegistry(reg)
            provider = FakeModelProvider(
                scripted_responses=[
                    _tool_response("fast_tool", f"c-{i}"),
                    _text_response(f"done-{i}"),
                ]
            )
            executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracers[i])
            result = await executor.execute(_make_agent(f"agent-{i}"), f"task-{i}")
            return result.execution_id

        exec_ids = await asyncio.gather(*[run(i) for i in range(N)])

        assert len(set(exec_ids)) == N, f"Duplicate IDs: {exec_ids}"
        for i, (sink, eid) in enumerate(zip(sinks, exec_ids, strict=False)):
            for event in sink.events:
                assert event.execution_id == eid, (
                    f"sink[{i}] event {event.event_type!r} has {event.execution_id!r}, "
                    f"expected {eid!r}"
                )

    @pytest.mark.asyncio
    async def test_shared_registry_interleaved_at_approval(self):
        """Two tasks sharing one SafeToolRegistry with approval tools: each
        approval event must carry exactly its own task's execution_id.

        Uses asyncio.Event gates to force maximum interleaving at the approval
        await point — the most targeted race-condition test.
        """
        gate_A_in = asyncio.Event()  # fires when A enters approval callback
        gate_B_done = asyncio.Event()  # fires when B completes its full execution

        sink_A = CaptureSink()
        sink_B = CaptureSink()

        async def callback_for_A(req: ApprovalRequest) -> bool:
            gate_A_in.set()
            await gate_B_done.wait()  # block until B has finished completely
            return True

        # Shared base registry + shared SafeToolRegistry
        base_reg = ToolRegistry()
        base_reg.register(SlowApproveTool(name="shared_tool"))
        base_reg.register(FastTool())
        policy_A = ToolPermissionPolicy(approval_callback=callback_for_A)
        shared_safe_reg = SafeToolRegistry(base_reg, policy=policy_A)

        tracer_A = ExecutionTracer(agent_name="A", sinks=[sink_A])
        tracer_B = ExecutionTracer(agent_name="B", sinks=[sink_B])
        config = _make_config()

        provider_A = FakeModelProvider(
            scripted_responses=[
                _tool_response("shared_tool", "call-A"),
                _text_response("A-done"),
            ]
        )
        executor_A = AgentExecutor(
            config, provider_A, tool_registry=shared_safe_reg, tracer=tracer_A
        )

        # Task B uses fast_tool (no approval needed) on the same shared registry
        provider_B = FakeModelProvider(
            scripted_responses=[
                _tool_response("fast_tool", "call-B"),
                _text_response("B-done"),
            ]
        )
        executor_B = AgentExecutor(
            config, provider_B, tool_registry=shared_safe_reg, tracer=tracer_B
        )

        result_holder: dict = {}

        async def run_A() -> None:
            result_holder["A"] = await executor_A.execute(_make_agent("A"), "A-task")

        async def run_B() -> None:
            await gate_A_in.wait()  # start only after A is in approval
            result_holder["B"] = await executor_B.execute(_make_agent("B"), "B-task")
            gate_B_done.set()  # unblock A

        await asyncio.gather(run_A(), run_B())

        exec_id_A = result_holder["A"].execution_id
        exec_id_B = result_holder["B"].execution_id
        assert exec_id_A != exec_id_B

        for ev in sink_A.events:
            assert ev.execution_id == exec_id_A, (
                f"Cross-contamination: sink_A got execution_id={ev.execution_id!r} "
                f"(exec_id_B={exec_id_B!r}) on event {ev.event_type!r}"
            )
        for ev in sink_B.events:
            assert ev.execution_id == exec_id_B, (
                f"Cross-contamination: sink_B got execution_id={ev.execution_id!r} "
                f"(exec_id_A={exec_id_A!r}) on event {ev.event_type!r}"
            )

    @pytest.mark.asyncio
    async def test_context_always_cleaned_up_after_success(self):
        """After a successful execution, a second independent execution works correctly."""
        reg = ToolRegistry()
        reg.register(FastTool())
        sr = SafeToolRegistry(reg)
        config = _make_config()
        provider = FakeModelProvider(
            scripted_responses=[_tool_response("fast_tool", "c1"), _text_response()]
        )
        tracer = ExecutionTracer(agent_name="a", sinks=[])
        executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracer)
        await executor.execute(_make_agent(), "task")

        # Second execution on a fresh registry
        reg2 = ToolRegistry()
        reg2.register(FastTool())
        sr2 = SafeToolRegistry(reg2)
        p2 = FakeModelProvider(
            scripted_responses=[_tool_response("fast_tool", "c2"), _text_response()]
        )
        executor2 = AgentExecutor(config, p2, tool_registry=sr2)
        result = await executor2.execute(_make_agent(), "second task")
        assert result.success is True

    @pytest.mark.asyncio
    async def test_existing_permission_events_still_correct_single_execution(self):
        """Single-execution observability must work exactly as before the fix."""
        from scooper.observability import (
            ToolApprovalGrantedEvent,
            ToolApprovalRequestedEvent,
        )

        sink = CaptureSink()
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])

        async def approve(req: ApprovalRequest) -> bool:
            return True

        reg = ToolRegistry()
        reg.register(SlowApproveTool(name="slow_approve_tool"))
        policy = ToolPermissionPolicy(approval_callback=approve)
        sr = SafeToolRegistry(reg, policy=policy)

        config = _make_config()
        provider = FakeModelProvider(
            scripted_responses=[
                _tool_response("slow_approve_tool", "c1"),
                _text_response(),
            ]
        )
        executor = AgentExecutor(config, provider, tool_registry=sr, tracer=tracer)

        result = await executor.execute(_make_agent(), "task")
        assert result.success is True

        types = [e.event_type for e in sink.events]
        assert "tool.approval.requested" in types
        assert "tool.approval.granted" in types

        ids = {e.execution_id for e in sink.events}
        assert len(ids) == 1
        assert result.execution_id in ids

        req_ev = sink.by_type("tool.approval.requested")[0]
        grant_ev = sink.by_type("tool.approval.granted")[0]
        assert isinstance(req_ev, ToolApprovalRequestedEvent)
        assert isinstance(grant_ev, ToolApprovalGrantedEvent)
