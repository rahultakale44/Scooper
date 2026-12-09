"""Scooper observability example.

Demonstrates:
- Creating an agent with tools.
- Attaching an ExecutionTracer with a custom event sink.
- Running an execution and inspecting structured events.
- Observing execution IDs, model timing, and tool call latency.
- Watching a permission-denied event stop execution cleanly.

Run with:
    python examples/observability.py
"""

import asyncio

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.models import FakeModelProvider
from scooper.models.base import ModelResponse, ToolCall
from scooper.observability import (
    ExecutionTracer,
    LoggingEventSink,
    ScooperEvent,
)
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
# Example tools
# ---------------------------------------------------------------------------


class WebSearchTool(Tool):
    """Simulates a web search."""

    @property
    def name(self) -> str:
        return "web_search"

    @property
    def description(self) -> str:
        return "Search the web for information"

    def validate_input(self, tool_input: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, tool_input: ToolInput) -> ToolResult:
        query = tool_input.model_extra.get("query", "unknown") if tool_input.model_extra else "?"  # type: ignore[union-attr]
        return ToolResult(success=True, output=f"Search results for: {query}")


class FileDeleteTool(Tool):
    """Simulates a dangerous file-deletion operation (requires approval)."""

    @property
    def name(self) -> str:
        return "delete_file"

    @property
    def description(self) -> str:
        return "Delete a file from the filesystem"

    @property
    def permission_level(self) -> ToolPermissionLevel:
        return ToolPermissionLevel.REQUIRES_APPROVAL

    def validate_input(self, tool_input: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, tool_input: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="File deleted")


# ---------------------------------------------------------------------------
# Custom event sink — pretty-prints to stdout
# ---------------------------------------------------------------------------


class PrettyPrintSink:
    """Prints each event to stdout in a readable format."""

    async def __call__(self, event: ScooperEvent) -> None:
        et = event.event_type
        eid = event.execution_id[:8]  # short ID for display

        # Colour-code by category (simple prefix trick)
        if et.startswith("execution."):
            prefix = "⚙️ "
        elif et.startswith("model."):
            prefix = "🧠"
        elif et.startswith("tool.permission") or et.startswith("tool.approval"):
            prefix = "🔒"
        else:
            prefix = "🔧"

        # Build the detail line — event-type-specific fields only
        detail = ""
        if et == "execution.started":
            detail = f"max_iter={event.max_iterations} resumed={event.resumed}"  # type: ignore[union-attr]
        elif et == "execution.completed":
            detail = (
                f"iterations={event.iterations} "  # type: ignore[union-attr]
                f"tools={event.tool_calls_made} "  # type: ignore[union-attr]
                f"duration={event.duration_ms:.1f}ms"  # type: ignore[union-attr]
            )
        elif et == "execution.failed":
            detail = f"stop_reason={event.stop_reason} error_type={event.error_type}"  # type: ignore[union-attr]
        elif et == "model.request.completed":
            detail = (
                f"type={event.response_type} "  # type: ignore[union-attr]
                f"tokens={event.token_count} "  # type: ignore[union-attr]
                f"duration={event.duration_ms:.1f}ms"  # type: ignore[union-attr]
            )
        elif et == "tool.call.requested":
            detail = f"tool={event.tool_name} arg_keys={event.argument_keys}"  # type: ignore[union-attr]
        elif et == "tool.call.completed":
            detail = (
                f"tool={event.tool_name} success={event.success} duration={event.duration_ms:.1f}ms"  # type: ignore[union-attr]
            )
        elif et == "tool.call.failed":
            detail = f"tool={event.tool_name} error={event.error_type}"  # type: ignore[union-attr]
        elif et == "tool.permission.granted":
            detail = f"tool={event.tool_name}"  # type: ignore[union-attr]
        elif et == "tool.permission.denied":
            detail = f"tool={event.tool_name} reason={event.denial_reason}"  # type: ignore[union-attr]
        elif et == "tool.approval.requested" or et == "tool.approval.granted":
            detail = f"tool={event.tool_name}"  # type: ignore[union-attr]
        elif et == "tool.approval.denied":
            detail = f"tool={event.tool_name} reason={event.denial_reason}"  # type: ignore[union-attr]

        print(f"  {prefix} [{eid}] {et:<35} {detail}")


# ---------------------------------------------------------------------------
# Demo 1: Successful multi-step execution with tool calls
# ---------------------------------------------------------------------------


async def demo_successful_execution() -> None:
    print("\n" + "=" * 65)
    print("DEMO 1: Successful multi-step execution with tool calls")
    print("=" * 65)

    # Script: model calls web_search, then gives a text response
    scripted_responses = [
        ModelResponse(
            response_type="tool_calls",
            content="Let me search for that.",
            tool_calls=[
                ToolCall(
                    id="call-001",
                    name="web_search",
                    arguments={"query": "Python async best practices"},
                )
            ],
            finish_reason="tool_calls",
            token_count=12,
        ),
        ModelResponse(
            response_type="text",
            content="Based on the search results, here are the best practices...",
            finish_reason="completed",
            token_count=25,
        ),
    ]

    provider = FakeModelProvider(scripted_responses=scripted_responses)

    registry = ToolRegistry()
    registry.register(WebSearchTool())
    policy = ToolPermissionPolicy(allowlist={"web_search"})
    safe_registry = SafeToolRegistry(registry, policy=policy)

    # Set up observability: both pretty-print and standard logging sinks
    sink = PrettyPrintSink()
    tracer = ExecutionTracer(
        agent_name="research-agent",
        sinks=[sink, LoggingEventSink()],
    )

    config = ScooperConfig(log_level="ERROR", max_iterations=10)
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake-llm",
    )
    agent = Agent(AgentConfig(name="research-agent", provider_config=model_config))
    executor = AgentExecutor(config, provider, tool_registry=safe_registry, tracer=tracer)

    print("\nEvents emitted:")
    result = await executor.execute(agent, "What are Python async best practices?")

    print("\nResult:")
    print(f"  success:      {result.success}")
    print(f"  stop_reason:  {result.stop_reason}")
    print(f"  iterations:   {result.iterations}")
    print(f"  tool_calls:   {result.tool_calls_made}")
    print(f"  execution_id: {result.execution_id}")


# ---------------------------------------------------------------------------
# Demo 2: Permission denied — denylist blocks a tool
# ---------------------------------------------------------------------------


async def demo_permission_denied() -> None:
    print("\n" + "=" * 65)
    print("DEMO 2: Permission denied — denylist blocks execution")
    print("=" * 65)

    scripted_responses = [
        ModelResponse(
            response_type="tool_calls",
            tool_calls=[
                ToolCall(id="call-002", name="delete_file", arguments={"path": "/data/log.txt"})
            ],
            finish_reason="tool_calls",
            token_count=8,
        ),
    ]

    provider = FakeModelProvider(scripted_responses=scripted_responses)

    registry = ToolRegistry()
    registry.register(FileDeleteTool())

    # Explicitly deny delete_file
    policy = ToolPermissionPolicy(denylist={"delete_file"})
    safe_registry = SafeToolRegistry(registry, policy=policy)

    sink = PrettyPrintSink()
    tracer = ExecutionTracer(agent_name="ops-agent", sinks=[sink])

    config = ScooperConfig(log_level="ERROR", max_iterations=5)
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake-llm",
    )
    agent = Agent(AgentConfig(name="ops-agent", provider_config=model_config))
    executor = AgentExecutor(config, provider, tool_registry=safe_registry, tracer=tracer)

    print("\nEvents emitted:")
    result = await executor.execute(agent, "Delete the log file")

    print("\nResult:")
    print(f"  success:      {result.success}")
    print(f"  stop_reason:  {result.stop_reason}")
    print(f"  error:        {result.error}")
    print(f"  execution_id: {result.execution_id}")


# ---------------------------------------------------------------------------
# Demo 3: Approval workflow — human grants, then denies
# ---------------------------------------------------------------------------


async def demo_approval_workflow() -> None:
    print("\n" + "=" * 65)
    print("DEMO 3: Approval workflow")
    print("=" * 65)

    # First run: approval granted
    print("\n--- 3a: Approval GRANTED ---")
    await _run_approval_demo(approved=True)

    # Second run: approval denied
    print("\n--- 3b: Approval DENIED ---")
    await _run_approval_demo(approved=False)


async def _run_approval_demo(approved: bool) -> None:
    scripted_responses = [
        ModelResponse(
            response_type="tool_calls",
            tool_calls=[
                ToolCall(id="call-003", name="delete_file", arguments={"path": "/tmp/cache"})
            ],
            finish_reason="tool_calls",
            token_count=8,
        ),
        ModelResponse(
            response_type="text",
            content="File deleted successfully.",
            finish_reason="completed",
            token_count=5,
        ),
    ]

    provider = FakeModelProvider(scripted_responses=scripted_responses)
    registry = ToolRegistry()
    registry.register(FileDeleteTool())

    async def approval_callback(request: ApprovalRequest) -> bool:
        print(f"    [APPROVAL] Tool: {request.tool_name!r} — {'GRANTED' if approved else 'DENIED'}")
        return approved

    policy = ToolPermissionPolicy(approval_callback=approval_callback)
    safe_registry = SafeToolRegistry(registry, policy=policy)

    sink = PrettyPrintSink()
    tracer = ExecutionTracer(agent_name="ops-agent", sinks=[sink])

    config = ScooperConfig(log_level="ERROR", max_iterations=5)
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake-llm",
    )
    agent = Agent(AgentConfig(name="ops-agent", provider_config=model_config))
    executor = AgentExecutor(config, provider, tool_registry=safe_registry, tracer=tracer)

    print("\nEvents emitted:")
    result = await executor.execute(agent, "Delete the cache")
    print(f"  success={result.success}  stop_reason={result.stop_reason}")


# ---------------------------------------------------------------------------
# Demo 4: Inspect execution IDs and confirm isolation
# ---------------------------------------------------------------------------


async def demo_concurrent_isolation() -> None:
    print("\n" + "=" * 65)
    print("DEMO 4: Concurrent executions — distinct execution IDs")
    print("=" * 65)

    config = ScooperConfig(log_level="ERROR", max_iterations=5)
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake-llm",
    )
    agent = Agent(AgentConfig(name="agent", provider_config=model_config))

    tracer = ExecutionTracer(agent_name="agent", sinks=[])  # no output — just IDs

    async def run_one(task: str) -> str | None:
        provider = FakeModelProvider(
            scripted_responses=[
                ModelResponse(
                    response_type="text",
                    content=f"Done: {task}",
                    finish_reason="completed",
                    token_count=5,
                )
            ]
        )
        executor = AgentExecutor(config, provider, tracer=tracer)
        result = await executor.execute(agent, task)
        return result.execution_id

    ids = await asyncio.gather(*[run_one(f"task-{i}") for i in range(5)])
    unique = set(ids)
    print("\n  Launched 5 concurrent executions.")
    print(f"  Unique execution IDs: {len(unique)}")
    for eid in sorted(str(i) for i in unique):
        print(f"    {eid}")
    assert len(unique) == 5, "FAIL: IDs not distinct"
    print("  ✓ All execution IDs are distinct.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    print("Scooper Observability Example")
    print("================================")

    await demo_successful_execution()
    await demo_permission_denied()
    await demo_approval_workflow()
    await demo_concurrent_isolation()

    print("\n✓ All demos completed successfully.")


if __name__ == "__main__":
    asyncio.run(main())
