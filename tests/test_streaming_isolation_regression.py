"""Regression tests for ST-1 / D-1: concurrent streaming provider isolation.

Baseline benchmark evidence (benchmarks/reports/st1_baseline.json): sharing one
AgentExecutor across concurrent ``execute_stream()`` calls corrupted routing —
500/2000 streams contaminated, 500 silently chunk-starved.  Root cause was
``runtime/stream.py`` mutating ``executor.model_provider`` per stream.

These tests pin the fixed invariant with deterministic ``asyncio.Event`` gates
(no timing sleeps):

  * concurrent streams on ONE shared executor receive only their own content,
  * every stream receives ALL of its expected chunks,
  * chunk execution ids are uniform per stream and match the terminal id,
  * exactly one terminal event per stream,
  * a provider error in one stream does not corrupt a concurrent stream,
  * ``executor.model_provider`` is never replaced during or after streaming.
"""

from __future__ import annotations

import asyncio
import re

import pytest

from scooper.config import ModelProviderConfig, ScooperConfig
from scooper.exceptions import ModelProviderConnectionError
from scooper.models.base import (
    ModelRequest,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
)
from scooper.runtime import (
    Agent,
    AgentConfig,
    AgentExecutor,
    StreamCompletionEvent,
    StreamErrorEvent,
    TextChunkEvent,
)

WORDS_PER_STREAM = 6


class GatedEchoProvider(StreamingModelProvider):
    """Deterministic shared provider keyed by the stream's task token.

    Token semantics (the task string itself is the token):
      * ``GATED*``  — parks after its first chunk until released (forces the
        concurrent-overlap window deterministically),
      * ``ERR*``    — raises ModelProviderConnectionError on streaming calls,
      * anything else — streams straight through.
    """

    def __init__(self, words: int = WORDS_PER_STREAM) -> None:
        self.words = words
        self._arrived: dict[str, asyncio.Event] = {}
        self._release: dict[str, asyncio.Event] = {}
        self.stream_calls: dict[str, int] = {}
        self.generate_calls: dict[str, int] = {}

    def register(self, token: str) -> None:
        self._arrived[token] = asyncio.Event()
        self._release[token] = asyncio.Event()

    def arrived(self, token: str) -> asyncio.Event:
        return self._arrived[token]

    def release(self, token: str) -> None:
        self._release[token].set()

    def _payload(self, token: str) -> list[str]:
        return [token] + [f"{token}-w{i}" for i in range(self.words - 1)]

    def _token_from(self, request: ModelRequest) -> str | None:
        texts: list[str] = []
        if request.prompt:
            texts.append(request.prompt)
        for msg in request.messages or []:
            texts.append(msg.content or "")
        for text in reversed(texts):
            m = re.search(r"\b(?:GATED|ERR|ISO)[A-Za-z0-9_-]*\b", text)
            if m:
                return m.group(0)
        return None

    async def generate(self, request: ModelRequest) -> ModelResponse:  # noqa: ARG002
        token = self._token_from(request)
        if token is None:
            return ModelResponse(response_type="text", content="", finish_reason="completed")
        self.generate_calls[token] = self.generate_calls.get(token, 0) + 1
        return ModelResponse(
            response_type="text",
            content=" ".join(self._payload(token)),
            finish_reason="completed",
            token_count=self.words,
        )

    async def generate_stream(self, request: ModelRequest):  # type: ignore[override]
        return self._stream(request)

    async def _stream(self, request: ModelRequest):  # noqa: ARG002
        token = self._token_from(request)
        if token is None:
            yield StreamChunk(
                content="",
                is_final=True,
                final_response=ModelResponse(
                    response_type="text", content="", finish_reason="completed"
                ),
            )
            return

        self.stream_calls[token] = self.stream_calls.get(token, 0) + 1

        if token.startswith("ERR"):
            raise ModelProviderConnectionError(f"simulated failure for {token}")

        words = self._payload(token)
        gated = token.startswith("GATED")
        for i, word in enumerate(words):
            yield StreamChunk(content=word, is_final=False)
            if gated and i == 0:
                self._arrived[token].set()
                await self._release[token].wait()
        yield StreamChunk(
            content="",
            is_final=True,
            final_response=ModelResponse(
                response_type="text",
                content=" ".join(words),
                finish_reason="completed",
                token_count=len(words),
            ),
        )

    async def health_check(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# Shared fixtures/helpers
# ---------------------------------------------------------------------------


def _make_config() -> ScooperConfig:
    return ScooperConfig(log_level="ERROR", max_iterations=5)


def _make_agent() -> Agent:
    return Agent(
        AgentConfig(
            name="iso-agent",
            provider_config=ModelProviderConfig(
                provider_type="fake",
                base_url="http://localhost:8000",
                model_name="iso",
            ),
        )
    )


class Collected:
    """Per-stream collection of chunks, ids and terminal events."""

    def __init__(self, token: str, expected_words: list[str]) -> None:
        self.token = token
        self.expected_words = expected_words
        self.chunk_texts: list[str] = []
        self.chunk_ids: set[str] = set()
        self.terminals: list[str] = []
        self.terminal_ids: set[str] = set()

    async def consume(self, executor: AgentExecutor, agent: Agent) -> None:
        stream = executor.execute_stream(agent, self.token)
        try:
            async for event in stream:
                if isinstance(event, TextChunkEvent):
                    self.chunk_texts.append(event.content)
                    self.chunk_ids.add(event.execution_id)
                elif isinstance(event, StreamCompletionEvent):
                    self.terminals.append("completion")
                    self.terminal_ids.add(event.execution_id)
                elif isinstance(event, StreamErrorEvent):
                    self.terminals.append("error")
                    self.terminal_ids.add(event.execution_id)
        finally:
            await stream.cancel()

    def assert_isolated(self, foreign_tokens: set[str]) -> None:
        foreign = foreign_tokens - {self.token}
        joined = " ".join(self.chunk_texts)
        for f in foreign:
            assert f not in joined, (
                f"stream {self.token} received foreign content {f!r}; chunks={self.chunk_texts}"
            )
        for w in self.expected_words:
            assert w in joined, (
                f"stream {self.token} missing its own chunk {w!r}; chunks={self.chunk_texts}"
            )
        assert self.terminals == ["completion"], f"stream {self.token} terminals={self.terminals}"
        assert len(self.chunk_ids) == 1, f"stream {self.token} chunk exec ids={self.chunk_ids}"
        assert self.chunk_ids == self.terminal_ids, (
            f"stream {self.token} chunk ids {self.chunk_ids} != terminal ids {self.terminal_ids}"
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestConcurrentStreamIsolation:
    @pytest.mark.asyncio
    async def test_two_concurrent_streams_on_shared_executor_isolated(self):
        provider = GatedEchoProvider()
        config = _make_config()
        agent = _make_agent()
        executor = AgentExecutor(config, provider)
        original_provider = executor.model_provider

        token_a = "GATED-PAIR-A"
        token_b = "GATED-PAIR-B"
        provider.register(token_a)
        provider.register(token_b)

        col_a = Collected(token_a, provider._payload(token_a))
        col_b = Collected(token_b, provider._payload(token_b))

        # Park A mid-generate_stream (concurrent-overlap window), then start B.
        task_a = asyncio.get_event_loop().create_task(col_a.consume(executor, agent))
        await provider.arrived(token_a).wait()
        assert executor.model_provider is original_provider, (
            "executor.model_provider must remain the shared provider while a stream is mid-flight"
        )

        task_b = asyncio.get_event_loop().create_task(col_b.consume(executor, agent))
        # Advance with pure yields until B has parked in its own provider call
        # or finished — identical protocol to the ST-1 benchmark.
        while not provider.arrived(token_b).is_set() and not task_b.done():
            await asyncio.sleep(0)

        provider.release(token_a)
        provider.release(token_b)
        await asyncio.gather(task_a, task_b)

        assert executor.model_provider is original_provider, (
            "executor.model_provider must be unchanged after streaming"
        )
        col_a.assert_isolated({token_a, token_b})
        col_b.assert_isolated({token_a, token_b})

    @pytest.mark.asyncio
    async def test_four_concurrent_streams_remain_isolated(self):
        provider = GatedEchoProvider()
        config = _make_config()
        agent = _make_agent()
        executor = AgentExecutor(config, provider)
        original_provider = executor.model_provider

        tokens = ["GATED-QUAD-A", "GATED-QUAD-B", "GATED-QUAD-C", "GATED-QUAD-D"]
        for t in tokens:
            provider.register(t)

        cols = {t: Collected(t, provider._payload(t)) for t in tokens}

        # Park the first stream, then launch the remaining three concurrently.
        first = asyncio.get_event_loop().create_task(cols[tokens[0]].consume(executor, agent))
        await provider.arrived(tokens[0]).wait()

        rest = [
            asyncio.get_event_loop().create_task(c.consume(executor, agent))
            for c in (cols[t] for t in tokens[1:])
        ]
        pending_arrivals = set(tokens[1:])
        while pending_arrivals:
            for t in list(pending_arrivals):
                if provider.arrived(t).is_set():
                    pending_arrivals.discard(t)
            if pending_arrivals:
                await asyncio.sleep(0)

        for t in tokens:
            provider.release(t)
        await asyncio.gather(first, *rest)

        assert executor.model_provider is original_provider
        universe = set(tokens)
        for t in tokens:
            cols[t].assert_isolated(universe)

    @pytest.mark.asyncio
    async def test_provider_error_in_one_stream_does_not_corrupt_other(self):
        provider = GatedEchoProvider()
        config = _make_config()  # no retry policy → provider_error terminal
        agent = _make_agent()
        executor = AgentExecutor(config, provider)
        original_provider = executor.model_provider

        token_err = "ERR-STREAM"
        token_ok = "GATED-OK-STREAM"
        provider.register(token_ok)

        col_err = Collected(token_err, provider._payload(token_err))
        col_ok = Collected(token_ok, provider._payload(token_ok))

        # Park the healthy stream, then run the failing stream concurrently.
        task_ok = asyncio.get_event_loop().create_task(col_ok.consume(executor, agent))
        await provider.arrived(token_ok).wait()

        task_err = asyncio.get_event_loop().create_task(col_err.consume(executor, agent))
        await task_err

        provider.release(token_ok)
        await task_ok

        # Failing stream: exactly one terminal, and it must be an error event.
        assert col_err.terminals == ["error"], f"error stream terminals={col_err.terminals}"

        # Healthy stream must be fully unaffected.
        col_ok.assert_isolated({token_err, token_ok})
        assert executor.model_provider is original_provider

    @pytest.mark.asyncio
    async def test_single_stream_leaves_executor_provider_untouched(self):
        provider = GatedEchoProvider()
        executor = AgentExecutor(_make_config(), provider)
        original_provider = executor.model_provider

        token = "ISO-SINGLE"
        col = Collected(token, provider._payload(token))
        await col.consume(executor, _make_agent())

        assert executor.model_provider is original_provider
        col.assert_isolated({token})
