"""Scooper streaming agent example.

Demonstrates:
- Starting an agent stream with FakeStreamingModelProvider.
- Printing text chunks as they arrive.
- Receiving execution events wrapped in ExecutionObservabilityEvent.
- Observing a tool call notification.
- Handling stream completion.
- Handling a cancelled stream.

Run with:
    python examples/streaming_agent.py
"""

import asyncio

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.models import FakeStreamingModelProvider
from scooper.models.base import ModelResponse, ToolCall
from scooper.runtime import (
    Agent,
    AgentConfig,
    AgentExecutor,
    ExecutionObservabilityEvent,
    StreamCompletionEvent,
    StreamErrorEvent,
    TextChunkEvent,
)
from scooper.tools import Tool, ToolInput, ToolRegistry, ToolResult

# ---------------------------------------------------------------------------
# Example tool
# ---------------------------------------------------------------------------


class WeatherTool(Tool):
    @property
    def name(self) -> str:
        return "get_weather"

    @property
    def description(self) -> str:
        return "Get current weather for a location"

    def validate_input(self, t: ToolInput) -> bool:  # noqa: ARG002
        return True

    async def execute(self, t: ToolInput) -> ToolResult:  # noqa: ARG002
        return ToolResult(success=True, output="Sunny, 22°C")


# ---------------------------------------------------------------------------
# Demo 1: Basic streaming
# ---------------------------------------------------------------------------


async def demo_basic_streaming() -> None:
    print("\n" + "=" * 60)
    print("DEMO 1: Basic text streaming")
    print("=" * 60)

    provider = FakeStreamingModelProvider(
        scripted_responses=[
            ModelResponse(
                response_type="text",
                content="Scooper is a Python framework for building agentic AI applications.",
                finish_reason="completed",
                token_count=14,
            )
        ]
    )
    config = ScooperConfig(log_level="ERROR")
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake",
    )
    agent = Agent(AgentConfig(name="assistant", provider_config=model_config))
    executor = AgentExecutor(config, provider)

    print("\nReceiving chunks: ", end="")
    chunk_count = 0

    async for event in executor.execute_stream(agent, "What is Scooper?"):
        if isinstance(event, TextChunkEvent):
            print(event.content, end="", flush=True)
            chunk_count += 1
        elif isinstance(event, StreamCompletionEvent):
            print(f"\n\n✓ Completed in {event.result.iterations} iteration(s)")
            print(f"  Chunks received:  {chunk_count}")
            print(f"  Execution ID:     {event.execution_id}")
        elif isinstance(event, StreamErrorEvent):
            print(f"\n✗ Error: {event.error}")


# ---------------------------------------------------------------------------
# Demo 2: Streaming with a tool call
# ---------------------------------------------------------------------------


async def demo_tool_call_streaming() -> None:
    print("\n" + "=" * 60)
    print("DEMO 2: Streaming with a tool call")
    print("=" * 60)

    # Script: first response requests a tool, second response is text
    provider = FakeStreamingModelProvider(
        scripted_responses=[
            ModelResponse(
                response_type="tool_calls",
                tool_calls=[
                    ToolCall(id="call-1", name="get_weather", arguments={"city": "London"})
                ],
                finish_reason="tool_calls",
                token_count=8,
            ),
            ModelResponse(
                response_type="text",
                content="The weather in London is sunny at 22°C.",
                finish_reason="completed",
                token_count=12,
            ),
        ]
    )

    config = ScooperConfig(log_level="ERROR")
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake",
    )
    agent = Agent(AgentConfig(name="weather-agent", provider_config=model_config))

    reg = ToolRegistry()
    reg.register(WeatherTool())
    executor = AgentExecutor(config, provider, tool_registry=reg)

    print("\nStream events:")
    async for event in executor.execute_stream(agent, "What is the weather in London?"):
        if isinstance(event, TextChunkEvent):
            print(f"  chunk: {event.content!r}")
        elif isinstance(event, ExecutionObservabilityEvent):
            et = event.event.event_type
            if et in {
                "tool.call.requested",
                "tool.call.completed",
                "execution.completed",
            }:
                print(f"  obs:   [{et}]")
        elif isinstance(event, StreamCompletionEvent):
            print(f"\n✓ Completed: tool_calls={event.result.tool_calls_made}")
        elif isinstance(event, StreamErrorEvent):
            print(f"\n✗ Error: {event.error}")


# ---------------------------------------------------------------------------
# Demo 3: Cancellation
# ---------------------------------------------------------------------------


async def demo_cancellation() -> None:
    print("\n" + "=" * 60)
    print("DEMO 3: Cancellation via context manager")
    print("=" * 60)

    # Provider that generates many words
    provider = FakeStreamingModelProvider(
        scripted_responses=[
            ModelResponse(
                response_type="text",
                content="word " * 100,
                finish_reason="completed",
                token_count=100,
            )
        ]
    )
    config = ScooperConfig(log_level="ERROR")
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake",
    )
    agent = Agent(AgentConfig(name="agent", provider_config=model_config))
    executor = AgentExecutor(config, provider)

    received = 0
    print("\nReceiving up to 5 chunks then cancelling:")
    async with executor.execute_stream(agent, "Tell me a story") as stream:
        async for event in stream:
            if isinstance(event, TextChunkEvent):
                received += 1
                print(f"  chunk {received}: {event.content!r}")
                if received >= 5:
                    print("  → cancelling stream")
                    break

    print(f"\n✓ Cancelled after {received} chunk(s)")


# ---------------------------------------------------------------------------
# Demo 4: Execution events via observability
# ---------------------------------------------------------------------------


async def demo_observability_events() -> None:
    print("\n" + "=" * 60)
    print("DEMO 4: Observability events in the stream")
    print("=" * 60)

    provider = FakeStreamingModelProvider(
        scripted_responses=[
            ModelResponse(
                response_type="text",
                content="Hello from Scooper.",
                finish_reason="completed",
                token_count=4,
            )
        ]
    )
    config = ScooperConfig(log_level="ERROR")
    model_config = ModelProviderConfig(
        provider_type="fake",
        base_url="http://localhost:8000",
        model_name="fake",
    )
    agent = Agent(AgentConfig(name="agent", provider_config=model_config))
    executor = AgentExecutor(config, provider)

    print("\nAll events (including observability):")
    async for event in executor.execute_stream(agent, "hi"):
        if isinstance(event, ExecutionObservabilityEvent):
            print(f"  obs: [{event.event.event_type}]")
        elif isinstance(event, TextChunkEvent):
            print(f"  chunk: {event.content!r}")
        elif isinstance(event, StreamCompletionEvent):
            print(f"  → completed  exec_id={event.execution_id[:8]}")
        elif isinstance(event, StreamErrorEvent):
            print(f"  → error: {event.error}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    print("Scooper Streaming Agent Example")
    print("=================================")

    await demo_basic_streaming()
    await demo_tool_call_streaming()
    await demo_cancellation()
    await demo_observability_events()

    print("\n✓ All streaming demos completed.")


if __name__ == "__main__":
    asyncio.run(main())
