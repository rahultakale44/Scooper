"""Scooper runtime reliability example.

Demonstrates:
- A recoverable model provider failure with automatic retry.
- Successful recovery after transient errors.
- Retry exhaustion and the resulting stop_reason.
- Execution-level timeout.
- Cancellation handling.
- Observability events for every reliability path.

Run with:
    python examples/runtime_reliability.py
"""

import asyncio
import contextlib
import logging

from scooper.config import ModelProviderConfig, RetryPolicy, ScooperConfig
from scooper.exceptions import ModelProviderConnectionError
from scooper.models.base import ModelProvider, ModelRequest, ModelResponse
from scooper.observability import ExecutionTracer, ScooperEvent
from scooper.runtime import Agent, AgentConfig, AgentExecutor

# ---------------------------------------------------------------------------
# Flaky provider for demonstration
# ---------------------------------------------------------------------------


class DemoFlakyProvider(ModelProvider):
    """Fails for the first `fail_count` calls, then returns a success response."""

    def __init__(self, fail_count: int, success_response: str = "Task complete.") -> None:
        self._fail_count = fail_count
        self._success_response = success_response
        self._calls = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:  # noqa: ARG002
        self._calls += 1
        if self._calls <= self._fail_count:
            raise ModelProviderConnectionError(
                f"[simulated] Connection refused (attempt {self._calls})"
            )
        return ModelResponse(
            response_type="text",
            content=self._success_response,
            finish_reason="completed",
            token_count=10,
        )

    async def health_check(self) -> bool:
        return True


class InfiniteProvider(ModelProvider):
    """Never responds — used to demonstrate timeout and cancellation."""

    async def generate(self, request: ModelRequest) -> ModelResponse:  # noqa: ARG002
        await asyncio.sleep(3600)
        return ModelResponse(  # pragma: no cover
            response_type="text", content="never", finish_reason="completed"
        )

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Event display sink
# ---------------------------------------------------------------------------


class DisplaySink:
    """Prints reliability-relevant events to stdout."""

    async def __call__(self, event: ScooperEvent) -> None:
        et = event.event_type
        eid = event.execution_id[:8]
        detail = ""

        if et == "execution.started":
            detail = f"max_iter={event.max_iterations}"  # type: ignore[union-attr]
        elif et == "execution.completed":
            detail = (
                f"iterations={event.iterations} "  # type: ignore[union-attr]
                f"duration={event.duration_ms:.1f}ms"  # type: ignore[union-attr]
            )
        elif et == "execution.failed":
            detail = f"stop={event.stop_reason} error_type={event.error_type}"  # type: ignore[union-attr]
        elif et == "execution.timed_out":
            detail = f"timeout_s={event.timeout_s}"  # type: ignore[union-attr]
        elif et == "execution.cancelled":
            detail = "execution was cancelled"
        elif et == "model.request.failed":
            detail = (
                f"attempt={event.attempt} "  # type: ignore[union-attr]
                f"will_retry={event.will_retry} "  # type: ignore[union-attr]
                f"delay={event.delay_s:.2f}s"  # type: ignore[union-attr]
            )
        elif et == "model.request.completed":
            detail = f"attempt={event.attempt} type={event.response_type}"  # type: ignore[union-attr]

        if detail:
            print(f"  [{eid}] {et:<35} {detail}")


def _make_agent(name: str = "demo-agent") -> Agent:
    return Agent(
        AgentConfig(
            name=name,
            provider_config=ModelProviderConfig(
                provider_type="demo",
                base_url="http://localhost:8000",
                model_name="demo",
            ),
        )
    )


# ---------------------------------------------------------------------------
# Demo 1: Retry success
# ---------------------------------------------------------------------------


async def demo_retry_success() -> None:
    print("\n" + "=" * 60)
    print("DEMO 1: Retry — provider fails twice, succeeds on third attempt")
    print("=" * 60)

    provider = DemoFlakyProvider(fail_count=2, success_response="Recovered successfully!")
    config = ScooperConfig(
        log_level="ERROR",
        retry_policy=RetryPolicy(
            max_attempts=3,
            base_delay_s=0.0,  # no sleep in demo
            backoff_factor=1.0,
            jitter=False,
        ),
    )

    sink = DisplaySink()
    tracer = ExecutionTracer(agent_name="demo-agent", sinks=[sink])
    executor = AgentExecutor(config, provider, tracer=tracer)

    print("\nEvents:")
    result = await executor.execute(_make_agent(), "What is Scooper?")

    print(f"\nResult: success={result.success}  stop_reason={result.stop_reason}")
    print(f"Output: {result.final_output}")
    print(f"Execution ID: {result.execution_id}")


# ---------------------------------------------------------------------------
# Demo 2: Retry exhaustion
# ---------------------------------------------------------------------------


async def demo_retry_exhausted() -> None:
    print("\n" + "=" * 60)
    print("DEMO 2: Retry exhaustion — all 3 attempts fail")
    print("=" * 60)

    provider = DemoFlakyProvider(fail_count=99)  # never succeeds
    config = ScooperConfig(
        log_level="ERROR",
        retry_policy=RetryPolicy(max_attempts=3, base_delay_s=0.0, jitter=False),
    )

    sink = DisplaySink()
    tracer = ExecutionTracer(agent_name="demo-agent", sinks=[sink])
    executor = AgentExecutor(config, provider, tracer=tracer)

    print("\nEvents:")
    result = await executor.execute(_make_agent(), "Will this work?")

    print(f"\nResult: success={result.success}  stop_reason={result.stop_reason}")
    print(f"Error:  {result.error}")


# ---------------------------------------------------------------------------
# Demo 3: Execution timeout
# ---------------------------------------------------------------------------


async def demo_timeout() -> None:
    print("\n" + "=" * 60)
    print("DEMO 3: Execution timeout — provider never responds")
    print("=" * 60)

    config = ScooperConfig(
        log_level="ERROR",
        execution_timeout_s=0.1,  # 100 ms
    )

    sink = DisplaySink()
    tracer = ExecutionTracer(agent_name="demo-agent", sinks=[sink])
    executor = AgentExecutor(config, InfiniteProvider(), tracer=tracer)

    print("\nEvents:")
    result = await executor.execute(_make_agent(), "Are you there?")

    print(f"\nResult: success={result.success}  stop_reason={result.stop_reason}")
    print(f"Error:  {result.error}")


# ---------------------------------------------------------------------------
# Demo 4: Cancellation
# ---------------------------------------------------------------------------


async def demo_cancellation() -> None:
    print("\n" + "=" * 60)
    print("DEMO 4: Cancellation — execution cancelled after 50ms")
    print("=" * 60)

    config = ScooperConfig(log_level="ERROR")
    sink = DisplaySink()
    tracer = ExecutionTracer(agent_name="demo-agent", sinks=[sink])
    executor = AgentExecutor(config, InfiniteProvider(), tracer=tracer)

    task = asyncio.get_event_loop().create_task(
        executor.execute(_make_agent(), "Long running task...")
    )

    print("\nEvents:")
    await asyncio.sleep(0.05)
    task.cancel()

    with contextlib.suppress(asyncio.CancelledError):
        await task

    print("\nTask cancelled — execution.cancelled event was emitted above.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    # Suppress internal executor error logs for cleaner output
    logging.getLogger("scooper").setLevel(logging.CRITICAL)

    print("Scooper Runtime Reliability Example")
    print("=====================================")

    await demo_retry_success()
    await demo_retry_exhausted()
    await demo_timeout()
    await demo_cancellation()

    print("\n✓ All reliability demos completed.")


if __name__ == "__main__":
    asyncio.run(main())
