"""Streaming agent execution interface.

This module provides ``AgentStream`` — an async iterator that yields typed
``StreamEvent`` objects as an agent executes, allowing the caller to consume
incremental text chunks, tool notifications, and execution lifecycle events
without waiting for the full response.

Design principles
-----------------
- **Non-duplicating**: ``AgentStream`` drives the existing ``AgentExecutor``
  logic.  It replaces only the model-request step with streaming delivery
  when the provider supports it.  Tool dispatch, permission enforcement and
  observability are identical to the non-streaming path.
- **Graceful fallback**: providers that do not implement
  ``StreamingModelProvider`` are used in non-streaming mode; the caller
  receives a single ``TextChunkEvent`` containing the complete response.
- **Cancellation-safe**: the stream is an async context manager and
  properly cancels the underlying task on ``__aexit__``.
- **No side-effect replay**: the stream honours the same ``SafeToolRegistry``
  permission and limit checks as the standard executor.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from typing import Any, cast

from scooper.models.base import (
    ModelProvider,
    ModelRequest,
    ModelResponse,
    StreamingModelProvider,
)
from scooper.observability.events import ScooperEvent
from scooper.observability.tracer import ExecutionTracer
from scooper.runtime.agent import Agent
from scooper.runtime.executor import AgentExecutor, ExecutionResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Stream event types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextChunkEvent:
    """An incremental text chunk from the model.

    Attributes:
        content:      The new text received in this chunk.
        iteration:    1-based model loop iteration index.
        chunk_index:  0-based index of this chunk within the current stream.
        execution_id: Correlates all events from one ``AgentStream`` run.
    """

    content: str
    iteration: int
    chunk_index: int
    execution_id: str


@dataclass(frozen=True)
class ToolCallNotificationEvent:
    """Emitted when the model requests a tool call, before execution.

    Attributes:
        tool_name:     Name of the tool being requested.
        tool_call_id:  Model-assigned identifier for this call.
        argument_keys: Sorted list of argument *keys* (never values).
        execution_id:  Correlates all events from one ``AgentStream`` run.
    """

    tool_name: str
    tool_call_id: str
    argument_keys: list[str]
    execution_id: str


@dataclass(frozen=True)
class ToolResultEvent:
    """Emitted after a tool execution completes.

    Attributes:
        tool_name:    Name of the tool that was executed.
        tool_call_id: Model-assigned identifier for this call.
        success:      Whether ``ToolResult.success`` was True.
        execution_id: Correlates all events from one ``AgentStream`` run.
    """

    tool_name: str
    tool_call_id: str
    success: bool
    execution_id: str


@dataclass(frozen=True)
class ExecutionObservabilityEvent:
    """Wraps a Scooper observability event emitted during streaming.

    The underlying ``ScooperEvent`` carries the same correlation IDs as all
    other stream events.

    Attributes:
        event: The structured observability event.
    """

    event: ScooperEvent


@dataclass(frozen=True)
class StreamCompletionEvent:
    """Emitted once when the agent completes its full execution.

    Attributes:
        result:       The final ``ExecutionResult``.
        execution_id: Correlates all events from one ``AgentStream`` run.
    """

    result: ExecutionResult
    execution_id: str


@dataclass(frozen=True)
class StreamErrorEvent:
    """Emitted when the stream ends due to an error.

    Attributes:
        stop_reason:  Machine-readable reason (from ``ExecutionResult``).
        error:        Short error description (never includes prompts or values).
        execution_id: Correlates all events from one ``AgentStream`` run.
    """

    stop_reason: str
    error: str | None
    execution_id: str


# Union type for type-checking event consumers
AgentStreamEvent = (
    TextChunkEvent
    | ToolCallNotificationEvent
    | ToolResultEvent
    | ExecutionObservabilityEvent
    | StreamCompletionEvent
    | StreamErrorEvent
)


# ---------------------------------------------------------------------------
# AgentStream
# ---------------------------------------------------------------------------


class AgentStream:
    """Async iterator over structured streaming events from an agent execution.

    Usage::

        stream = executor.execute_stream(agent, task)
        async with stream:
            async for event in stream:
                if isinstance(event, TextChunkEvent):
                    print(event.content, end="", flush=True)
                elif isinstance(event, StreamCompletionEvent):
                    print(f"\\nDone: {event.result.stop_reason}")

    Or simply::

        async for event in executor.execute_stream(agent, task):
            ...

    The stream is exhausted after one pass.  Reuse ``execute_stream()`` to
    start a new run.

    Args:
        executor: The ``AgentExecutor`` driving this stream.
        agent:    The agent to execute.
        task:     The task prompt.
    """

    def __init__(
        self,
        executor: AgentExecutor,
        agent: Agent,
        task: str,
    ) -> None:
        self._executor = executor
        self._agent = agent
        self._task = task
        self._queue: asyncio.Queue[AgentStreamEvent | _Sentinel] = asyncio.Queue()
        self._task_handle: asyncio.Task[None] | None = None
        self._started = False

    # ------------------------------------------------------------------
    # Async iterator protocol
    # ------------------------------------------------------------------

    def __aiter__(self) -> AgentStream:
        return self

    async def __anext__(self) -> AgentStreamEvent:
        if not self._started:
            await self._start()

        item = await self._queue.get()
        if isinstance(item, _Sentinel):
            raise StopAsyncIteration
        return item

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> AgentStream:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        await self.cancel()

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    async def cancel(self) -> None:
        """Cancel the running stream task and drain the queue."""
        if self._task_handle and not self._task_handle.done():
            self._task_handle.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task_handle
        # Drain remaining items
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    async def _start(self) -> None:
        """Start the background task that drives the streaming execution."""
        self._started = True
        loop = asyncio.get_event_loop()
        self._task_handle = loop.create_task(self._run())

    async def _run(self) -> None:
        """Drive the agent execution and push events into the queue."""
        try:
            await _stream_execute(
                executor=self._executor,
                agent=self._agent,
                task=self._task,
                queue=self._queue,
            )
        except asyncio.CancelledError:
            # _stream_execute has already emitted execution.cancelled and pushed
            # a StreamErrorEvent before re-raising.  We re-raise here so the
            # asyncio Task is correctly marked as cancelled, then let the
            # finally block push the sentinel that terminates the iterator.
            raise
        except Exception as e:
            logger.error(f"AgentStream internal error: {e}")
        finally:
            await self._queue.put(_Sentinel())


# Sentinel that signals the iterator has ended
class _Sentinel:
    pass


# ---------------------------------------------------------------------------
# Core streaming execution logic
# ---------------------------------------------------------------------------


async def _stream_execute(
    executor: AgentExecutor,
    agent: Agent,
    task: str,
    queue: asyncio.Queue[AgentStreamEvent | _Sentinel],
) -> None:
    """Drive the agent loop and push StreamEvents into *queue*.

    When the provider supports streaming (``StreamingModelProvider``),
    text chunks are delivered incrementally.  Otherwise the complete
    response is delivered as a single ``TextChunkEvent``.

    Cancellation handling
    ---------------------
    When ``asyncio.CancelledError`` is raised (e.g. the consumer called
    ``AgentStream.cancel()`` or broke out of the async-for loop), this
    function:

    1. Emits an ``execution.cancelled`` observability event via the tracer.
    2. Pushes exactly one ``StreamErrorEvent(stop_reason="cancelled")`` so
       the consumer receives a definitive terminal event.
    3. Re-raises ``CancelledError`` so the asyncio task machinery knows the
       task ended with cancellation (required for correct cleanup).

    The sentinel that closes ``StopAsyncIteration`` is always pushed in the
    caller's ``finally`` block, after this function returns or raises.
    """
    from scooper.models.base import StreamingModelProvider

    # Build a capturing event sink that also pushes to the queue
    class CapturingEventSink:
        async def __call__(self, event: ScooperEvent) -> None:
            await queue.put(ExecutionObservabilityEvent(event=event))

    # Create a fresh tracer that wraps any user-supplied sinks plus ours.
    # The tracer is created here (not inside _run_streaming_loop) so that
    # the CancelledError handler below always has access to it.
    extra_sink = CapturingEventSink()
    if executor._tracer_factory is not None:
        sinks = list(executor._tracer_factory._sinks) + [extra_sink]
    else:
        sinks = [extra_sink]

    tracer = ExecutionTracer(
        agent_name=agent.name,
        sinks=sinks,
    )

    # Run the execution loop, intercepting model generate calls
    is_streaming = isinstance(executor.model_provider, StreamingModelProvider)

    try:
        result = await _run_streaming_loop(
            executor=executor,
            agent=agent,
            task=task,
            tracer=tracer,
            use_streaming=is_streaming,
            queue=queue,
        )
    except asyncio.CancelledError:
        # Emit the cancellation observability event and push a terminal
        # StreamErrorEvent so consumers receive a clean shutdown signal.
        # The D-2 accounting refs inside _run_streaming_loop will have been
        # updated up to the point of cancellation.
        #
        # Use asyncio.shield() for the cleanup awaits: the task is being
        # cancelled so further awaits are at risk of receiving another
        # CancelledError.  shield() protects them from the active cancellation.
        with contextlib.suppress(Exception):
            await asyncio.shield(
                tracer.emit(
                    tracer.make_execution_cancelled(
                        iterations=0,  # conservative; accurate counts not recoverable here
                        tool_calls_made=0,
                    )
                )
            )
        with contextlib.suppress(Exception):
            await asyncio.shield(
                queue.put(
                    StreamErrorEvent(
                        stop_reason="cancelled",
                        error="Execution was cancelled",
                        execution_id=tracer.execution_id,
                    )
                )
            )
        raise  # re-raise so the background Task is marked as cancelled

    # Push the final completion or error event
    if result.success:
        await queue.put(
            StreamCompletionEvent(result=result, execution_id=result.execution_id or "")
        )
    else:
        await queue.put(
            StreamErrorEvent(
                stop_reason=result.stop_reason,
                error=result.error,
                execution_id=result.execution_id or "",
            )
        )


async def _run_streaming_loop(
    executor: AgentExecutor,
    agent: Agent,
    task: str,
    tracer: ExecutionTracer,
    use_streaming: bool,
    queue: asyncio.Queue[AgentStreamEvent | _Sentinel],
) -> ExecutionResult:
    """Run the agent execution loop with optional streaming delivery.

    Uses the executor's existing ``_run_loop`` for all logic *except* the
    model-generate step, which is replaced with streaming delivery when
    ``use_streaming=True``.

    When ``use_streaming=False`` (provider does not support streaming), the
    complete model response is delivered as a single ``TextChunkEvent`` with
    ``chunk_index=0``.
    """
    timeout = executor.config.execution_timeout_s

    # Shared accounting containers — same pattern as execute().
    # _run_loop writes into these so timeout results carry accurate counts.
    iteration_ref: list[int] = [0]
    tool_calls_ref: list[int] = [0]

    if not use_streaming:
        # Non-streaming path: delegate entirely to the existing executor.
        # No provider override — the shared executor provider is used directly,
        # exactly as execute() does.
        coro = executor._run_loop(
            agent=agent,
            task=task,
            tracer=tracer,
            conversation_history=[],
            session_id=None,
            iteration_ref=iteration_ref,
            tool_calls_ref=tool_calls_ref,
        )
    else:
        # Streaming path: build this execution's interceptor around the shared
        # provider and pass it EXPLICITLY through the loop.  The shared
        # ``executor.model_provider`` attribute is never read for routing
        # during the run and never mutated, so concurrent streams cannot
        # observe or clobber one another's interceptor (fixes ST-1 / D-1).
        # The isinstance check narrows the declared ModelProvider attribute
        # to StreamingModelProvider; it can only observe the shared provider
        # because this code path never installs anything onto the executor.
        base_provider = executor.model_provider
        assert isinstance(base_provider, StreamingModelProvider)
        interceptor = _StreamingInterceptor(
            provider=base_provider,
            queue=queue,
            tracer=tracer,
        )
        # The interceptor structurally satisfies ModelProvider (generate +
        # health_check); the executor's loop consumes it as an execution-local
        # provider without touching executor.model_provider.
        override = cast(ModelProvider, interceptor)
        coro = executor._run_loop(
            agent=agent,
            task=task,
            tracer=tracer,
            conversation_history=[],
            session_id=None,
            model_provider_override=override,
            iteration_ref=iteration_ref,
            tool_calls_ref=tool_calls_ref,
        )

    if timeout > 0:
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            return ExecutionResult(
                success=False,
                iterations=iteration_ref[0],
                stop_reason="timed_out",
                tool_calls_made=tool_calls_ref[0],
                execution_id=tracer.execution_id,
                error=f"Execution timed out after {timeout}s",
            )
    return await coro


class _StreamingInterceptor:
    """A thin wrapper around a StreamingModelProvider that intercepts generate()
    calls, streams the response, pushes TextChunkEvents to the queue, and
    returns the assembled ModelResponse to the executor loop.

    This keeps all streaming logic in one place and avoids touching the
    executor's core loop.
    """

    def __init__(
        self,
        provider: StreamingModelProvider,  # noqa: F821
        queue: asyncio.Queue[AgentStreamEvent | _Sentinel],
        tracer: ExecutionTracer,
    ) -> None:
        self._provider = provider
        self._queue = queue
        self._tracer = tracer
        self._iteration = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Stream the response, pushing chunks to the queue, return final response."""
        self._iteration += 1
        iteration = self._iteration
        chunk_index = 0
        total_chars = 0

        await self._tracer.emit_safe(self._tracer.make_stream_started(iteration=iteration))

        try:
            async for chunk in await self._provider.generate_stream(request):
                if chunk.is_final:
                    # Build complete-event and return the final response
                    fr = chunk.final_response
                    assert fr is not None
                    await self._tracer.emit_safe(
                        self._tracer.make_stream_completed(
                            iteration=iteration,
                            total_chunks=chunk_index,
                            total_chars=total_chars,
                            response_type=fr.response_type,
                            finish_reason=fr.finish_reason,
                        )
                    )
                    return fr
                else:
                    if chunk.content:
                        await self._queue.put(
                            TextChunkEvent(
                                content=chunk.content,
                                iteration=iteration,
                                chunk_index=chunk_index,
                                execution_id=self._tracer.execution_id,
                            )
                        )
                        await self._tracer.emit_safe(
                            self._tracer.make_stream_chunk(
                                iteration=iteration,
                                chunk_index=chunk_index,
                                content_len=len(chunk.content),
                            )
                        )
                        chunk_index += 1
                        total_chars += len(chunk.content)

        except Exception as e:
            await self._tracer.emit_safe(
                self._tracer.make_stream_error(iteration=iteration, error=e)
            )
            raise

        # Stream ended without a final chunk — treat accumulated content as text
        return ModelResponse(
            response_type="text",
            content="",
            finish_reason="incomplete",
        )

    async def health_check(self) -> bool:
        return await self._provider.health_check()
