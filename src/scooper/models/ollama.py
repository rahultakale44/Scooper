"""Ollama model provider implementation.

This module provides integration with Ollama, allowing Scooper to use
local LLMs through the Ollama API for agent execution.

Both non-streaming (``generate``) and streaming (``generate_stream``)
modes are supported.  Streaming uses Ollama's NDJSON streaming endpoint
(``stream: true``).
"""

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from scooper.config import ModelProviderConfig
from scooper.exceptions import (
    ModelProviderConnectionError,
    ModelProviderError,
    ModelProviderResponseError,
)
from scooper.models.base import (
    Message,
    ModelRequest,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
    ToolCall,
)

logger = logging.getLogger(__name__)


class OllamaModelProvider(StreamingModelProvider):
    """Ollama model provider for local LLM execution.

    This provider connects to a local or remote Ollama instance and supports:
    - Text generation with conversation history
    - Token-by-token streaming via ``generate_stream``
    - Tool calling (if supported by the model)
    - Configurable timeouts and model selection
    - Health checking

    Attributes:
        config: Provider configuration with base_url and model_name
        client: Async HTTP client for API requests
    """

    def __init__(self, config: ModelProviderConfig):
        """Initialize the Ollama provider.

        Args:
            config: Provider configuration including base_url and model_name
        """
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=httpx.Timeout(config.timeout_seconds),
        )
        logger.info(f"Initialized OllamaModelProvider with model={config.model_name}")

    async def generate(self, request: ModelRequest) -> ModelResponse:
        """Generate a complete (non-streaming) response from Ollama.

        Args:
            request: The model request with prompt or messages

        Returns:
            ModelResponse with text or tool calls

        Raises:
            ModelProviderConnectionError: If connection to Ollama fails
            ModelProviderResponseError: If response is invalid
            ModelProviderError: For other provider errors
        """
        try:
            ollama_request = self._convert_request(request, stream=False)

            logger.debug(f"Sending request to Ollama: model={self.config.model_name}")

            response = await self.client.post("/api/chat", json=ollama_request)
            response.raise_for_status()

            response_data = response.json()

            return self._convert_response(response_data)

        except httpx.TimeoutException as e:
            error_msg = f"Request to Ollama timed out after {self.config.timeout_seconds}s"
            logger.error(error_msg)
            raise ModelProviderConnectionError(error_msg) from e

        except httpx.HTTPStatusError as e:
            error_msg = f"Ollama returned HTTP {e.response.status_code}: {e.response.text}"
            logger.error(error_msg)
            raise ModelProviderConnectionError(error_msg) from e

        except httpx.ConnectError as e:
            error_msg = f"Failed to connect to Ollama at {self.config.base_url}. Is Ollama running?"
            logger.error(error_msg)
            raise ModelProviderConnectionError(error_msg) from e

        except (json.JSONDecodeError, KeyError, ValueError) as e:
            error_msg = f"Invalid response from Ollama: {e}"
            logger.error(error_msg)
            raise ModelProviderResponseError(error_msg) from e

        except Exception as e:
            error_msg = f"Unexpected error calling Ollama: {e}"
            logger.error(error_msg)
            raise ModelProviderError(error_msg) from e

    async def generate_stream(self, request: ModelRequest) -> AsyncIterator[StreamChunk]:
        """Stream a response from Ollama token by token.

        Uses Ollama's NDJSON streaming mode (``stream: true``).  Each line of
        the response is a JSON object; the final line has ``"done": true`` and
        carries response metadata.

        Args:
            request: The model request to send.

        Yields:
            StreamChunk objects.  Content chunks have ``is_final=False``.
            The last chunk has ``is_final=True`` and carries the assembled
            ``ModelResponse`` in ``final_response``.

        Raises:
            ModelProviderConnectionError: On connection or timeout failure.
            ModelProviderResponseError: If the stream contains invalid data.
        """
        return self._stream_generator(request)

    async def _stream_generator(self, request: ModelRequest) -> AsyncIterator[StreamChunk]:
        """Internal async generator that drives the Ollama stream."""
        ollama_request = self._convert_request(request, stream=True)
        accumulated_content = ""
        final_data: dict[str, Any] | None = None

        try:
            async with self.client.stream("POST", "/api/chat", json=ollama_request) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as e:
                    raise ModelProviderConnectionError(
                        f"Ollama returned HTTP {e.response.status_code}"
                    ) from e

                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        continue

                    try:
                        chunk_data = json.loads(line)
                    except json.JSONDecodeError as e:
                        raise ModelProviderResponseError(
                            f"Invalid JSON in Ollama stream: {e}"
                        ) from e

                    done = chunk_data.get("done", False)

                    if done:
                        # Final chunk — assemble the complete ModelResponse
                        final_data = chunk_data
                        final_response = self._convert_streaming_final(
                            accumulated_content, final_data
                        )
                        yield StreamChunk(
                            content="",
                            is_final=True,
                            final_response=final_response,
                        )
                        return

                    # Content chunk
                    message = chunk_data.get("message", {})
                    content = message.get("content", "")
                    if content:
                        accumulated_content += content
                        yield StreamChunk(content=content, is_final=False)

        except httpx.TimeoutException as e:
            raise ModelProviderConnectionError(
                f"Ollama stream timed out after {self.config.timeout_seconds}s"
            ) from e

        except httpx.ConnectError as e:
            raise ModelProviderConnectionError(
                f"Failed to connect to Ollama at {self.config.base_url}. Is Ollama running?"
            ) from e

        except (ModelProviderConnectionError, ModelProviderResponseError):
            raise

        except Exception as e:
            raise ModelProviderError(f"Unexpected error during Ollama stream: {e}") from e

        # Stream ended without a done=True chunk
        if final_data is None and accumulated_content:
            final_response = ModelResponse(
                response_type="text",
                content=accumulated_content,
                finish_reason="incomplete",
            )
            yield StreamChunk(content="", is_final=True, final_response=final_response)

    async def health_check(self) -> bool:
        """Check if Ollama is available and healthy.

        Returns:
            True if Ollama is reachable and responsive, False otherwise
        """
        try:
            logger.debug("Performing Ollama health check")
            response = await self.client.get("/api/tags", timeout=5.0)
            response.raise_for_status()
            logger.debug("Ollama health check passed")
            return True
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False

    async def __aenter__(self) -> "OllamaModelProvider":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Async context manager exit - close HTTP client."""
        await self.client.aclose()

    def _convert_request(self, request: ModelRequest, stream: bool = False) -> dict[str, Any]:
        """Convert Scooper ModelRequest to Ollama chat format.

        Args:
            request: Scooper ModelRequest
            stream: Whether to request streaming mode

        Returns:
            Dict in Ollama API format
        """
        ollama_messages = []

        if request.messages:
            for msg in request.messages:
                ollama_msg = self._convert_message(msg)
                if ollama_msg:
                    ollama_messages.append(ollama_msg)
        elif request.prompt:
            ollama_messages.append({"role": "user", "content": request.prompt})

        ollama_request: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": ollama_messages,
            "stream": stream,
        }

        options: dict[str, Any] = {}
        if request.temperature is not None:
            options["temperature"] = request.temperature

        if request.max_tokens:
            options["num_predict"] = request.max_tokens

        if request.stop_sequences:
            options["stop"] = request.stop_sequences

        if options:
            ollama_request["options"] = options

        return ollama_request

    def _convert_message(self, message: Message) -> dict[str, Any] | None:
        """Convert Scooper Message to Ollama message format.

        Args:
            message: Scooper Message

        Returns:
            Ollama message dict or None if not convertible
        """
        if message.role == "user":
            return {"role": "user", "content": message.content or ""}

        elif message.role == "assistant":
            ollama_msg: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or "",
            }

            if message.tool_calls:
                tool_calls_data: list[dict[str, Any]] = []
                for tc in message.tool_calls:
                    tool_calls_data.append(
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": tc.arguments},
                        }
                    )
                ollama_msg["tool_calls"] = tool_calls_data

            return ollama_msg

        elif message.role == "tool":
            return {
                "role": "tool",
                "content": message.content or "",
                "tool_call_id": message.tool_call_id,
            }

        return None

    def _convert_response(self, response_data: dict[str, Any]) -> ModelResponse:
        """Convert a complete Ollama response to Scooper ModelResponse.

        Args:
            response_data: Ollama API response data

        Returns:
            Scooper ModelResponse

        Raises:
            ModelProviderResponseError: If response format is invalid
        """
        try:
            message = response_data["message"]

            tool_calls_data = message.get("tool_calls")
            if tool_calls_data:
                tool_calls = []
                for tc_data in tool_calls_data:
                    function = tc_data.get("function", {})
                    tool_calls.append(
                        ToolCall(
                            id=tc_data.get("id", ""),
                            name=function.get("name", ""),
                            arguments=function.get("arguments", {}),
                        )
                    )

                return ModelResponse(
                    response_type="tool_calls",
                    content=message.get("content"),
                    tool_calls=tool_calls,
                    finish_reason="tool_calls",
                    metadata={
                        "model": response_data.get("model"),
                        "created_at": response_data.get("created_at"),
                        "done": response_data.get("done"),
                    },
                )

            content = message.get("content", "")

            done = response_data.get("done", False)
            done_reason = response_data.get("done_reason", "")

            finish_reason = "completed"
            if done_reason == "length":
                finish_reason = "length"
            elif done_reason == "stop":
                finish_reason = "stop"
            elif not done:
                finish_reason = "incomplete"

            return ModelResponse(
                response_type="text",
                content=content,
                finish_reason=finish_reason,
                metadata={
                    "model": response_data.get("model"),
                    "created_at": response_data.get("created_at"),
                    "done": done,
                    "done_reason": done_reason,
                    "total_duration": response_data.get("total_duration"),
                    "prompt_eval_count": response_data.get("prompt_eval_count"),
                    "eval_count": response_data.get("eval_count"),
                },
            )

        except KeyError as e:
            raise ModelProviderResponseError(f"Missing required field in response: {e}") from e

    def _convert_streaming_final(
        self,
        accumulated_content: str,
        final_data: dict[str, Any],
    ) -> ModelResponse:
        """Assemble the final ModelResponse from accumulated stream content.

        Args:
            accumulated_content: All text content received so far.
            final_data: The terminal stream object (done=True).

        Returns:
            Assembled ModelResponse.
        """
        done_reason = final_data.get("done_reason", "")
        finish_reason = "completed"
        if done_reason == "length":
            finish_reason = "length"
        elif done_reason == "stop":
            finish_reason = "stop"

        # Streaming mode does not currently deliver tool calls incrementally
        # via NDJSON — the final message object may carry them.
        message = final_data.get("message", {})
        tool_calls_data = message.get("tool_calls")

        if tool_calls_data:
            tool_calls = []
            for tc_data in tool_calls_data:
                function = tc_data.get("function", {})
                tool_calls.append(
                    ToolCall(
                        id=tc_data.get("id", ""),
                        name=function.get("name", ""),
                        arguments=function.get("arguments", {}),
                    )
                )
            return ModelResponse(
                response_type="tool_calls",
                content=accumulated_content or message.get("content"),
                tool_calls=tool_calls,
                finish_reason="tool_calls",
                metadata={
                    "model": final_data.get("model"),
                    "done_reason": done_reason,
                    "eval_count": final_data.get("eval_count"),
                    "prompt_eval_count": final_data.get("prompt_eval_count"),
                    "streaming": True,
                },
            )

        return ModelResponse(
            response_type="text",
            content=accumulated_content,
            finish_reason=finish_reason,
            metadata={
                "model": final_data.get("model"),
                "done_reason": done_reason,
                "eval_count": final_data.get("eval_count"),
                "prompt_eval_count": final_data.get("prompt_eval_count"),
                "total_duration": final_data.get("total_duration"),
                "streaming": True,
            },
        )
