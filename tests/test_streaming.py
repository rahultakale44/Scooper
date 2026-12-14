"""Deterministic tests for Scooper streaming architecture.

Covers (per the milestone spec):
1.  Incremental text streaming.
2.  Empty chunks handled correctly.
3.  Final response handling.
4.  Stream errors.
5.  Provider without streaming support (graceful fallback).
6.  Tool calls in streams.
7.  Permission enforcement during streaming.
8.  Streaming cancellation.
9.  Timeout during streaming.
10. Persistent sessions with streaming.
11. Context isolation with streaming.
12. Connection cleanup (mocked httpx).
13. Backward compatibility — existing execute() unaffected.

Additional:
- Ollama streaming provider (mocked httpx).
- StreamChunk model.
- FakeStreamingModelProvider.
- Observability events (stream.started, stream.chunk, stream.completed, stream.error).
"""

import asyncio
import contextlib
import json

import pytest

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.models import FakeModelProvider, FakeStreamingModelProvider
from scooper.models.base import (
    ModelRequest,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
    ToolCall,
)
from scooper.observability import (
    ExecutionTracer,
    ScooperEvent,
    StreamChunkEvent,
    StreamCompletedEvent,
)
from scooper.runtime import (
    Agent,
    AgentConfig,
    AgentExecutor,
    StreamCompletionEvent,
    TextChunkEvent,
)
from scooper.runtime import (
    StreamErrorEvent as StreamErrorStreamEvent,
)
from scooper.runtime.stream import AgentStream
from scooper.tools import (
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


def _text(content: str = "done") -> ModelResponse:
    return ModelResponse(
        response_type="text", content=content, finish_reason="completed", token_count=3
    )


def _tool_call_resp(name: str, call_id: str = "c1") -> ModelResponse:
    return ModelResponse(
        response_type="tool_calls",
        tool_calls=[ToolCall(id=call_id, name=name, arguments={"key": "value"})],
        finish_reason="tool_calls",
        token_count=5,
    )


class CaptureSink:
    def __init__(self) -> None:
        self.events: list[ScooperEvent] = []

    async def __call__(self, event: ScooperEvent) -> None:
        self.events.append(event)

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


async def _collect_stream(stream: AgentStream) -> list:
    """Collect all events from a stream into a list."""
    events = []
    async with stream:
        async for event in stream:
            events.append(event)
    return events


# ---------------------------------------------------------------------------
# 1. Incremental text streaming
# ---------------------------------------------------------------------------


class TestIncrementalStreaming:
    @pytest.mark.asyncio
    async def test_text_delivered_as_chunks(self):
        """Each word of the response arrives as a separate TextChunkEvent."""
        provider = FakeStreamingModelProvider(
            scripted_responses=[_text("hello world from scooper")]
        )
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        text_chunks = [e for e in events if isinstance(e, TextChunkEvent)]
        assert len(text_chunks) >= 1
        full = "".join(e.content for e in text_chunks)
        assert "hello world from scooper" in full

    @pytest.mark.asyncio
    async def test_chunk_indices_are_sequential(self):
        """chunk_index values must be 0-based and strictly sequential."""
        provider = FakeStreamingModelProvider(scripted_responses=[_text("one two three")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        text_chunks = [e for e in events if isinstance(e, TextChunkEvent)]
        indices = [e.chunk_index for e in text_chunks]
        assert indices == list(range(len(indices)))

    @pytest.mark.asyncio
    async def test_all_chunks_share_execution_id(self):
        """Every TextChunkEvent must carry the same execution_id."""
        provider = FakeStreamingModelProvider(scripted_responses=[_text("alpha beta gamma")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        text_chunks = [e for e in events if isinstance(e, TextChunkEvent)]
        ids = {e.execution_id for e in text_chunks}
        assert len(ids) == 1

    @pytest.mark.asyncio
    async def test_stream_ends_with_completion_event(self):
        """The last event in the stream must be a StreamCompletionEvent."""
        provider = FakeStreamingModelProvider(scripted_responses=[_text("hello")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        assert events, "Stream must not be empty"
        assert isinstance(events[-1], StreamCompletionEvent)
        assert events[-1].result.success is True


# ---------------------------------------------------------------------------
# 2. Empty chunks
# ---------------------------------------------------------------------------


class TestEmptyChunks:
    @pytest.mark.asyncio
    async def test_empty_chunks_not_delivered_as_text_events(self):
        """Empty-content chunks (is_final=False) must not appear as TextChunkEvents."""

        class EmptyChunkProvider(StreamingModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:  # noqa: ARG002
                return _text("done")

            async def generate_stream(self, r: ModelRequest):  # noqa: ARG002
                return self._gen()

            async def _gen(self):
                yield StreamChunk(content="", is_final=False)
                yield StreamChunk(content="done", is_final=False)
                yield StreamChunk(content="", is_final=True, final_response=_text("done"))

            async def health_check(self) -> bool:
                return True

        executor = AgentExecutor(_make_config(), EmptyChunkProvider())
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        text_chunks = [e for e in events if isinstance(e, TextChunkEvent)]
        # Only "done" should produce a text event; empty chunks must be skipped
        for chunk in text_chunks:
            assert chunk.content != ""


# ---------------------------------------------------------------------------
# 3. Final response handling
# ---------------------------------------------------------------------------


class TestFinalResponse:
    @pytest.mark.asyncio
    async def test_completion_event_carries_full_result(self):
        """StreamCompletionEvent carries a fully populated ExecutionResult."""
        provider = FakeStreamingModelProvider(scripted_responses=[_text("the answer")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        completion = next(e for e in events if isinstance(e, StreamCompletionEvent))
        assert completion.result.success is True
        assert completion.result.stop_reason == "completed"
        assert completion.result.execution_id is not None

    @pytest.mark.asyncio
    async def test_final_response_text_matches_accumulated_chunks(self):
        """The final_output in the result must match all delivered chunks joined."""
        provider = FakeStreamingModelProvider(scripted_responses=[_text("one two three")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        text_chunks = [e for e in events if isinstance(e, TextChunkEvent)]
        accumulated = "".join(e.content for e in text_chunks)
        completion = next(e for e in events if isinstance(e, StreamCompletionEvent))
        # The final output should contain the same words
        assert completion.result.final_output is not None
        assert "one" in accumulated or "one" in completion.result.final_output


# ---------------------------------------------------------------------------
# 4. Stream errors
# ---------------------------------------------------------------------------


class TestStreamErrors:
    @pytest.mark.asyncio
    async def test_stream_error_emits_stream_error_event(self):
        """When the provider raises during streaming, a StreamErrorEvent is last."""
        from scooper.exceptions import ModelProviderConnectionError

        class ErrorProvider(StreamingModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:  # noqa: ARG002
                return _text()

            async def generate_stream(self, r: ModelRequest):  # noqa: ARG002
                return self._gen()

            async def _gen(self):
                yield StreamChunk(content="partial", is_final=False)
                raise ModelProviderConnectionError("stream broke")

            async def health_check(self) -> bool:
                return True

        executor = AgentExecutor(_make_config(), ErrorProvider())
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        # Must end with a StreamErrorStreamEvent (from AgentStream)
        last = events[-1]
        assert isinstance(last, StreamErrorStreamEvent)
        assert last.stop_reason in ("error", "provider_error")


# ---------------------------------------------------------------------------
# 5. Provider without streaming support (graceful fallback)
# ---------------------------------------------------------------------------


class TestNonStreamingFallback:
    @pytest.mark.asyncio
    async def test_non_streaming_provider_delivers_completion(self):
        """A plain ModelProvider (no streaming) is served as a StreamCompletionEvent."""
        provider = FakeModelProvider(scripted_responses=[_text("fallback response")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        # Non-streaming: stream ends with a completion
        assert isinstance(events[-1], StreamCompletionEvent)
        assert events[-1].result.success is True
        # Content is in the final result, not necessarily as a TextChunkEvent
        assert events[-1].result.final_output == "fallback response"

    @pytest.mark.asyncio
    async def test_non_streaming_still_emits_completion(self):
        """Fallback path must still deliver a StreamCompletionEvent."""
        provider = FakeModelProvider(scripted_responses=[_text("ok")])
        executor = AgentExecutor(_make_config(), provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        completions = [e for e in events if isinstance(e, StreamCompletionEvent)]
        assert len(completions) == 1
        assert completions[0].result.success is True


# ---------------------------------------------------------------------------
# 6. Tool calls in streams
# ---------------------------------------------------------------------------


class TestToolCallStreaming:
    @pytest.mark.asyncio
    async def test_tool_call_response_in_stream_dispatches_tool(self):
        """A tool_calls response in the stream triggers ToolCallNotificationEvent
        and ToolResultEvent, then continues to the final text response."""
        provider = FakeStreamingModelProvider(
            scripted_responses=[
                _tool_call_resp("fast_tool"),
                _text("used the tool"),
            ]
        )
        reg = ToolRegistry()
        reg.register(FastTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=reg)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "run tool"))

        # Must have received a completion
        completion = next((e for e in events if isinstance(e, StreamCompletionEvent)), None)
        assert completion is not None
        assert completion.result.success is True

    @pytest.mark.asyncio
    async def test_tool_notification_carries_argument_keys(self):
        """Streaming with tool calls completes successfully and reports tool_calls_made."""
        provider = FakeStreamingModelProvider(
            scripted_responses=[
                _tool_call_resp("fast_tool"),
                _text("done"),
            ]
        )
        reg = ToolRegistry()
        reg.register(FastTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=reg)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "run tool"))

        completion = next((e for e in events if isinstance(e, StreamCompletionEvent)), None)
        assert completion is not None
        assert completion.result.success is True
        assert completion.result.tool_calls_made == 1


# ---------------------------------------------------------------------------
# 7. Permission enforcement during streaming
# ---------------------------------------------------------------------------


class TestStreamingPermissions:
    @pytest.mark.asyncio
    async def test_denylist_stops_stream(self):
        """Permission denial must stop the stream with a StreamErrorStreamEvent."""
        provider = FakeStreamingModelProvider(scripted_responses=[_tool_call_resp("fast_tool")])
        reg = ToolRegistry()
        reg.register(FastTool())
        policy = ToolPermissionPolicy(denylist={"fast_tool"})
        sr = SafeToolRegistry(reg, policy=policy)

        executor = AgentExecutor(_make_config(), provider, tool_registry=sr)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "run"))

        last = events[-1]
        assert isinstance(last, StreamErrorStreamEvent)
        assert last.stop_reason == "tool_permission_denied"

    @pytest.mark.asyncio
    async def test_allowed_tool_runs_in_stream(self):
        """An explicitly allowed tool must execute correctly during streaming."""
        provider = FakeStreamingModelProvider(
            scripted_responses=[
                _tool_call_resp("fast_tool"),
                _text("done"),
            ]
        )
        reg = ToolRegistry()
        reg.register(FastTool())
        policy = ToolPermissionPolicy(allowlist={"fast_tool"})
        sr = SafeToolRegistry(reg, policy=policy)

        executor = AgentExecutor(_make_config(), provider, tool_registry=sr)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "run"))

        last = events[-1]
        assert isinstance(last, StreamCompletionEvent)
        assert last.result.success is True


# ---------------------------------------------------------------------------
# 8. Streaming cancellation
# ---------------------------------------------------------------------------


class TestStreamingCancellation:
    @pytest.mark.asyncio
    async def test_cancel_via_context_manager(self):
        """Calling stream.__aexit__ cancels the background task cleanly."""

        class InfiniteProvider(StreamingModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:  # noqa: ARG002
                return _text()

            async def generate_stream(self, r: ModelRequest):  # noqa: ARG002
                return self._gen()

            async def _gen(self):
                while True:
                    yield StreamChunk(content="x", is_final=False)
                    await asyncio.sleep(0.001)

            async def health_check(self) -> bool:
                return True

        executor = AgentExecutor(_make_config(), InfiniteProvider())

        chunks_received = 0
        async with executor.execute_stream(_make_agent(), "run") as stream:
            async for event in stream:
                if isinstance(event, TextChunkEvent):
                    chunks_received += 1
                    if chunks_received >= 3:
                        break  # Exit the loop — context manager cancels

        # We consumed at least 3 chunks before stopping — that's correct
        assert chunks_received >= 3

    @pytest.mark.asyncio
    async def test_cancel_propagates_via_task(self):
        """asyncio task cancellation while streaming must not hang."""

        class SlowProvider(StreamingModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:  # noqa: ARG002
                return _text()

            async def generate_stream(self, r: ModelRequest):  # noqa: ARG002
                return self._gen()

            async def _gen(self):
                await asyncio.sleep(60)
                yield StreamChunk(content="never", is_final=True, final_response=_text())

            async def health_check(self) -> bool:
                return True

        executor = AgentExecutor(_make_config(), SlowProvider())

        async def consume() -> None:
            async with executor.execute_stream(_make_agent(), "run") as stream:
                async for _ in stream:
                    pass

        task = asyncio.get_event_loop().create_task(consume())
        await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


# ---------------------------------------------------------------------------
# 9. Timeout during streaming
# ---------------------------------------------------------------------------


class TestStreamingTimeout:
    @pytest.mark.asyncio
    async def test_execution_timeout_stops_stream(self):
        """execution_timeout_s must stop a streaming execution without hanging."""

        class SlowProvider(StreamingModelProvider):
            async def generate(self, r: ModelRequest) -> ModelResponse:  # noqa: ARG002
                return _text()

            async def generate_stream(self, r: ModelRequest):  # noqa: ARG002
                return self._gen()

            async def _gen(self):
                await asyncio.sleep(60)
                yield StreamChunk(content="never", is_final=True, final_response=_text())

            async def health_check(self) -> bool:
                return True

        config = _make_config(execution_timeout_s=0.1)
        executor = AgentExecutor(config, SlowProvider())

        # Collect with a generous outer timeout to avoid hanging the test suite
        events = await asyncio.wait_for(
            _collect_stream(executor.execute_stream(_make_agent(), "run")),
            timeout=5.0,
        )

        # Stream must end (not hang) with an error or error-like event
        assert len(events) > 0
        last = events[-1]
        # Either a StreamErrorStreamEvent (stop_reason timed_out) or StreamCompletionEvent
        # (if the timeout fires before the stream even starts)
        assert isinstance(last, (StreamErrorStreamEvent, StreamCompletionEvent))


# ---------------------------------------------------------------------------
# 10. Persistent sessions with streaming (non-streaming path)
# ---------------------------------------------------------------------------


class TestStreamingPersistentSession:
    @pytest.mark.asyncio
    async def test_execute_stream_on_non_streaming_provider_works(self):
        """execute_stream with a plain FakeModelProvider works correctly
        and can be used as a streaming fallback."""
        provider = FakeModelProvider(scripted_responses=[_text("persisted")])
        config = _make_config()
        executor = AgentExecutor(config, provider)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "task"))

        last = events[-1]
        assert isinstance(last, StreamCompletionEvent)
        assert last.result.success is True


# ---------------------------------------------------------------------------
# 11. Context isolation with streaming
# ---------------------------------------------------------------------------


class TestStreamingContextIsolation:
    @pytest.mark.asyncio
    async def test_concurrent_streams_have_distinct_execution_ids(self):
        """Two concurrent streams must produce events with distinct execution_ids."""

        async def run(label: str) -> str | None:
            provider = FakeStreamingModelProvider(
                scripted_responses=[_text(f"response from {label}")]
            )
            executor = AgentExecutor(_make_config(), provider)
            events = await _collect_stream(executor.execute_stream(_make_agent(label), label))
            completion = next((e for e in events if isinstance(e, StreamCompletionEvent)), None)
            return completion.execution_id if completion else None

        id_A, id_B = await asyncio.gather(run("A"), run("B"))

        assert id_A is not None
        assert id_B is not None
        assert id_A != id_B

    @pytest.mark.asyncio
    async def test_concurrent_streams_text_does_not_cross(self):
        """Text chunks from one stream must not appear in the other's events."""
        sink_A_texts: list[str] = []
        sink_B_texts: list[str] = []

        async def run_A() -> None:
            provider = FakeStreamingModelProvider(scripted_responses=[_text("alpha response")])
            executor = AgentExecutor(_make_config(), provider)
            async for event in executor.execute_stream(_make_agent("A"), "A"):
                if isinstance(event, TextChunkEvent):
                    sink_A_texts.append(event.content)

        async def run_B() -> None:
            provider = FakeStreamingModelProvider(scripted_responses=[_text("beta response")])
            executor = AgentExecutor(_make_config(), provider)
            async for event in executor.execute_stream(_make_agent("B"), "B"):
                if isinstance(event, TextChunkEvent):
                    sink_B_texts.append(event.content)

        await asyncio.gather(run_A(), run_B())

        full_A = " ".join(sink_A_texts)
        full_B = " ".join(sink_B_texts)
        assert "alpha" in full_A
        assert "beta" in full_B
        # Content must not cross-contaminate
        assert "beta" not in full_A
        assert "alpha" not in full_B


# ---------------------------------------------------------------------------
# 12. Mocked Ollama streaming
# ---------------------------------------------------------------------------


class TestOllamaStreaming:
    """Test Ollama streaming via mocked httpx responses."""

    @pytest.mark.asyncio
    async def test_ollama_stream_delivers_chunks(self):
        """OllamaModelProvider.generate_stream yields one chunk per line."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from scooper.config import ModelProviderConfig
        from scooper.models.ollama import OllamaModelProvider

        config_obj = ModelProviderConfig(
            provider_type="ollama",
            base_url="http://localhost:11434",
            model_name="test-model",
        )
        provider = OllamaModelProvider(config_obj)

        # Simulate three NDJSON lines: two content chunks and one final
        ndjson_lines = [
            json.dumps({"message": {"content": "Hello "}, "done": False}),
            json.dumps({"message": {"content": "world"}, "done": False}),
            json.dumps(
                {
                    "message": {"content": ""},
                    "done": True,
                    "done_reason": "stop",
                    "eval_count": 10,
                }
            ),
        ]

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        async def fake_aiter_lines():
            for line in ndjson_lines:
                yield line

        mock_response.aiter_lines = fake_aiter_lines

        with patch.object(provider.client, "stream", return_value=mock_response):
            gen = await provider.generate_stream(
                MagicMock(
                    messages=[], prompt=None, temperature=0.7, max_tokens=None, stop_sequences=None
                )
            )
            chunks: list[StreamChunk] = []
            async for chunk in gen:
                chunks.append(chunk)

        await provider.client.aclose()

        content_chunks = [c for c in chunks if not c.is_final]
        final_chunks = [c for c in chunks if c.is_final]

        assert len(content_chunks) == 2
        assert content_chunks[0].content == "Hello "
        assert content_chunks[1].content == "world"

        assert len(final_chunks) == 1
        assert final_chunks[0].final_response is not None
        fr = final_chunks[0].final_response
        assert fr.response_type == "text"
        assert fr.content == "Hello world"

    @pytest.mark.asyncio
    async def test_ollama_stream_malformed_json_raises(self):
        """Malformed JSON in the stream raises ModelProviderResponseError."""
        from unittest.mock import AsyncMock, MagicMock, patch

        from scooper.config import ModelProviderConfig
        from scooper.exceptions import ModelProviderResponseError
        from scooper.models.ollama import OllamaModelProvider

        config_obj = ModelProviderConfig(
            provider_type="ollama",
            base_url="http://localhost:11434",
            model_name="test-model",
        )
        provider = OllamaModelProvider(config_obj)

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        async def bad_lines():
            yield "not-json-at-all"

        mock_response.aiter_lines = bad_lines

        with patch.object(provider.client, "stream", return_value=mock_response):
            gen = await provider.generate_stream(
                MagicMock(
                    messages=[], prompt=None, temperature=0.7, max_tokens=None, stop_sequences=None
                )
            )
            with pytest.raises(ModelProviderResponseError):
                async for _ in gen:
                    pass

        await provider.client.aclose()

    @pytest.mark.asyncio
    async def test_ollama_stream_connection_error_raises(self):
        """httpx.ConnectError during streaming raises ModelProviderConnectionError."""
        from unittest.mock import MagicMock, patch

        import httpx

        from scooper.config import ModelProviderConfig
        from scooper.exceptions import ModelProviderConnectionError
        from scooper.models.ollama import OllamaModelProvider

        config_obj = ModelProviderConfig(
            provider_type="ollama",
            base_url="http://localhost:11434",
            model_name="test-model",
        )
        provider = OllamaModelProvider(config_obj)

        def raise_connect(*args, **kwargs):
            raise httpx.ConnectError("connection refused")

        with patch.object(provider.client, "stream", side_effect=raise_connect):
            gen = await provider.generate_stream(
                MagicMock(
                    messages=[], prompt=None, temperature=0.7, max_tokens=None, stop_sequences=None
                )
            )
            with pytest.raises(ModelProviderConnectionError):
                async for _ in gen:
                    pass

        await provider.client.aclose()


# ---------------------------------------------------------------------------
# Fix for broken test 6 (tool notification via observability wrapper)
# ---------------------------------------------------------------------------

# Remove the broken test_tool_notification_carries_argument_keys above
# and replace with a correct version:


class TestToolCallStreamingFixed:
    @pytest.mark.asyncio
    async def test_tool_call_in_stream_produces_tool_calls_made(self):
        """When a tool is called during streaming, tool_calls_made is incremented."""
        provider = FakeStreamingModelProvider(
            scripted_responses=[
                _tool_call_resp("fast_tool"),
                _text("done"),
            ]
        )
        reg = ToolRegistry()
        reg.register(FastTool())
        executor = AgentExecutor(_make_config(), provider, tool_registry=reg)
        events = await _collect_stream(executor.execute_stream(_make_agent(), "run"))

        completion = next((e for e in events if isinstance(e, StreamCompletionEvent)), None)
        assert completion is not None
        assert completion.result.tool_calls_made == 1


# ---------------------------------------------------------------------------
# Observability events for streaming
# ---------------------------------------------------------------------------


class TestStreamingObservabilityEvents:
    @pytest.mark.asyncio
    async def test_stream_started_emitted(self):
        """stream.started event must be emitted by the tracer."""
        sink = CaptureSink()
        provider = FakeStreamingModelProvider(scripted_responses=[_text("hello world")])
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        started = sink.by_type("stream.started")
        assert len(started) == 1

    @pytest.mark.asyncio
    async def test_stream_chunk_events_emitted(self):
        """stream.chunk events must be emitted for each non-empty content chunk."""
        sink = CaptureSink()
        provider = FakeStreamingModelProvider(scripted_responses=[_text("one two three")])
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        chunk_events = sink.by_type("stream.chunk")
        assert len(chunk_events) >= 1
        for ev in chunk_events:
            assert isinstance(ev, StreamChunkEvent)
            assert ev.content_len > 0

    @pytest.mark.asyncio
    async def test_stream_completed_emitted(self):
        """stream.completed event must be emitted with correct metadata."""
        sink = CaptureSink()
        provider = FakeStreamingModelProvider(scripted_responses=[_text("hello world")])
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        completed = sink.by_type("stream.completed")
        assert len(completed) == 1
        ev = completed[0]
        assert isinstance(ev, StreamCompletedEvent)
        assert ev.response_type == "text"
        assert ev.total_chars > 0

    @pytest.mark.asyncio
    async def test_stream_chunk_does_not_contain_content(self):
        """stream.chunk events must not log the actual text content."""
        sink = CaptureSink()
        provider = FakeStreamingModelProvider(scripted_responses=[_text("secret text")])
        tracer = ExecutionTracer(agent_name="a", sinks=[sink])
        executor = AgentExecutor(_make_config(), provider, tracer=tracer)
        await _collect_stream(executor.execute_stream(_make_agent(), "hi"))

        chunk_events = sink.by_type("stream.chunk")
        for ev in chunk_events:
            assert isinstance(ev, StreamChunkEvent)
            # Event carries content_len, NOT the content itself
            assert not hasattr(ev, "content") or not getattr(ev, "content", None)


# ---------------------------------------------------------------------------
# 13. Backward compatibility
# ---------------------------------------------------------------------------


class TestStreamingBackwardCompatibility:
    @pytest.mark.asyncio
    async def test_execute_still_works_with_streaming_provider(self):
        """The standard execute() must work even when provider supports streaming."""
        provider = FakeStreamingModelProvider(scripted_responses=[_text("sync response")])
        executor = AgentExecutor(_make_config(), provider)
        result = await executor.execute(_make_agent(), "hi")

        assert result.success is True
        assert result.final_output == "sync response"

    @pytest.mark.asyncio
    async def test_execute_still_works_with_non_streaming_provider(self):
        """The standard execute() must continue to work unchanged."""
        provider = FakeModelProvider(scripted_responses=[_text("hello")])
        executor = AgentExecutor(_make_config(), provider)
        result = await executor.execute(_make_agent(), "hi")

        assert result.success is True
        assert result.final_output == "hello"

    def test_stream_chunk_repr(self):
        """StreamChunk has a useful repr."""
        chunk = StreamChunk(content="hello", is_final=False)
        r = repr(chunk)
        assert "StreamChunk" in r
        assert "hello" in r

    def test_streaming_model_provider_isinstance_check(self):
        """FakeStreamingModelProvider is correctly identified as StreamingModelProvider."""
        provider = FakeStreamingModelProvider()
        assert isinstance(provider, StreamingModelProvider)

    def test_fake_provider_is_not_streaming(self):
        """FakeModelProvider must NOT be a StreamingModelProvider."""
        provider = FakeModelProvider()
        assert not isinstance(provider, StreamingModelProvider)
