"""Fake model provider for deterministic testing.

This provider returns predictable responses without making any network calls,
enabling reliable unit tests and development without external dependencies.

``FakeModelProvider`` returns complete responses (non-streaming).
``FakeStreamingModelProvider`` delivers each response as a sequence of
word-by-word chunks, then a final chunk — suitable for testing streaming paths.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from scooper.models.base import (
    ModelProvider,
    ModelRequest,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
)


class FakeModelProvider(ModelProvider):
    """A fake model provider that returns deterministic responses.

    This provider is designed for testing and does not make real API calls.
    It returns predictable responses based on the input prompt or can be
    scripted to return specific responses including tool calls.

    Attributes:
        response_content: The default content to return in text responses
        fail_health_check: If True, health_check returns False
        scripted_responses: List of responses to return in sequence (overrides response_content)
        response_index: Current index in scripted_responses
    """

    def __init__(
        self,
        response_content: str = "This is a fake response.",
        fail_health_check: bool = False,
        scripted_responses: list[ModelResponse] | None = None,
    ):
        """Initialize the fake provider.

        Args:
            response_content: Default content to return in text responses
            fail_health_check: If True, health checks will fail
            scripted_responses: Optional list of responses to return in sequence
        """
        self.response_content = response_content
        self.fail_health_check = fail_health_check
        self.scripted_responses = scripted_responses or []
        self.response_index = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a deterministic fake response.

        If scripted_responses is set, returns responses from that list in sequence.
        Otherwise, returns a text response with the configured response_content.

        Args:
            request: The model request

        Returns:
            A ModelResponse (either text or tool_calls type)
        """
        # If we have scripted responses, use them
        if self.scripted_responses and self.response_index < len(self.scripted_responses):
            response = self.scripted_responses[self.response_index]
            self.response_index += 1
            return response

        # Otherwise return default text response
        prompt_text = ""
        if request.prompt:
            prompt_text = request.prompt
        elif request.messages:
            # Get the last user message for context
            user_msgs = [m for m in request.messages if m.role == "user"]
            if user_msgs:
                prompt_text = user_msgs[-1].content or ""

        return ModelResponse(
            response_type="text",
            content=self.response_content,
            finish_reason="completed",
            token_count=len(self.response_content.split()),
            metadata={
                "provider": "fake",
                "prompt_length": len(prompt_text),
                "temperature": request.temperature,
            },
        )

    async def health_check(self) -> bool:
        """Check fake provider health.

        Returns:
            True unless fail_health_check is True
        """
        return not self.fail_health_check


class FakeStreamingModelProvider(StreamingModelProvider):
    """A fake streaming model provider for deterministic test of the streaming path.

    Delivers each scripted ``ModelResponse`` as a stream of word-by-word
    ``StreamChunk`` objects followed by a final chunk carrying the assembled
    ``ModelResponse``.  When a scripted response has ``response_type="tool_calls"``,
    it is delivered as a single empty-content chunk followed by the final chunk.

    Args:
        scripted_responses: Responses to return in sequence.
        word_delimiter: Character used to split text into chunks (default: space).
        fail_health_check: If True, ``health_check`` returns False.
    """

    def __init__(
        self,
        scripted_responses: list[ModelResponse] | None = None,
        word_delimiter: str = " ",
        fail_health_check: bool = False,
    ) -> None:
        self._scripted = scripted_responses or []
        self._delimiter = word_delimiter
        self._fail_health = fail_health_check
        self._index = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:  # noqa: ARG002
        """Return the next scripted response (non-streaming mode)."""
        if self._scripted and self._index < len(self._scripted):
            resp = self._scripted[self._index]
            self._index += 1
            return resp
        return ModelResponse(
            response_type="text",
            content="",
            finish_reason="completed",
        )

    async def generate_stream(self, request: ModelRequest) -> AsyncIterator[StreamChunk]:
        """Yield the next scripted response as a stream of word chunks."""
        return self._stream_response(request)

    async def _stream_response(self, request: ModelRequest) -> AsyncIterator[StreamChunk]:  # noqa: ARG002
        """Internal async generator that simulates token-by-token delivery."""
        if not self._scripted or self._index >= len(self._scripted):
            # No more scripted responses — yield an empty final chunk
            yield StreamChunk(
                content="",
                is_final=True,
                final_response=ModelResponse(
                    response_type="text", content="", finish_reason="completed"
                ),
            )
            return

        response = self._scripted[self._index]
        self._index += 1

        if response.response_type == "tool_calls":
            # Tool-call responses are not chunked — deliver in one final chunk
            yield StreamChunk(content="", is_final=True, final_response=response)
            return

        # Text response — deliver word by word
        content = response.content or ""
        words = content.split(self._delimiter)

        for i, word in enumerate(words):
            is_last_word = i == len(words) - 1
            chunk_text = word if is_last_word else word + self._delimiter
            if chunk_text:
                yield StreamChunk(content=chunk_text, is_final=False)

        # Final chunk with the assembled response
        yield StreamChunk(content="", is_final=True, final_response=response)

    async def health_check(self) -> bool:
        return not self._fail_health
