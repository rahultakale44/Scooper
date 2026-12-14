"""Model provider abstractions and implementations."""

from scooper.models.base import (
    Message,
    ModelProvider,
    ModelRequest,
    ModelResponse,
    StreamChunk,
    StreamingModelProvider,
    ToolCall,
)
from scooper.models.fake import FakeModelProvider, FakeStreamingModelProvider
from scooper.models.ollama import OllamaModelProvider

__all__ = [
    "Message",
    "ModelProvider",
    "ModelRequest",
    "ModelResponse",
    "StreamChunk",
    "StreamingModelProvider",
    "ToolCall",
    "FakeModelProvider",
    "FakeStreamingModelProvider",
    "OllamaModelProvider",
]
