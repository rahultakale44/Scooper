"""Configuration management for Scooper.

This module provides validated configuration models using Pydantic,
ensuring type safety and early validation of configuration errors.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from scooper.exceptions import ConfigurationError


class RetryPolicy(BaseModel):
    """Optional retry policy for transient model-provider failures.

    Retry applies **only** to ``model_provider.generate()`` calls that raise
    ``ModelProviderConnectionError`` or ``ModelProviderResponseError``.  These
    are considered *potentially* transient (network hiccup, provider overload).

    Retry is **never** applied to:
    - Tool execution (tools may have external side effects)
    - Permission or approval denials
    - Input validation errors
    - Any non-``ModelProviderError`` exception

    Attributes:
        max_attempts:   Total number of attempts (1 = no retry, default 1).
        base_delay_s:   Delay before the first retry, in seconds (default 1.0).
        backoff_factor: Multiplier applied to the delay after each retry
                        (1.0 = constant delay, 2.0 = exponential, default 2.0).
        max_delay_s:    Upper cap on the computed delay (default 60.0).
        jitter:         When True, adds a uniform random fraction (0–50 %) of
                        the computed delay to avoid thundering-herd effects
                        (default False for deterministic tests).
    """

    max_attempts: int = Field(
        default=1,
        ge=1,
        le=10,
        description="Total attempts including the first (1 = no retry)",
    )

    base_delay_s: float = Field(
        default=1.0,
        ge=0.0,
        description="Delay in seconds before the first retry",
    )

    backoff_factor: float = Field(
        default=2.0,
        ge=1.0,
        description="Exponential backoff multiplier (1.0 = constant delay)",
    )

    max_delay_s: float = Field(
        default=60.0,
        ge=0.0,
        description="Maximum delay between retries in seconds",
    )

    jitter: bool = Field(
        default=False,
        description="Add random jitter to retry delays to reduce thundering herd",
    )

    model_config = {
        "frozen": True,
        "extra": "forbid",
    }


class ScooperConfig(BaseModel):
    """Main configuration for Scooper.

    Attributes:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        max_iterations: Maximum number of agent execution iterations
        timeout_seconds: Maximum execution time in seconds (0 = no timeout)
        max_tool_calls_per_execution: Maximum tool calls per execution (0 = unlimited)
    """

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Logging level for Scooper operations",
    )

    max_iterations: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Maximum number of agent iterations before stopping",
    )

    timeout_seconds: int = Field(
        default=300,
        ge=0,
        description="Maximum execution time in seconds (0 = no timeout)",
    )

    max_tool_calls_per_execution: int = Field(
        default=0,
        ge=0,
        description=(
            "Maximum tool calls per execution (0 = unlimited). "
            "NOTE: This field is NOT automatically enforced by AgentExecutor or "
            "PersistentAgentExecutor. To enforce limits, pass this value explicitly "
            "to SafeToolRegistry(max_tool_calls_per_execution=...) and use that "
            "registry with the executor."
        ),
    )

    retry_policy: RetryPolicy | None = Field(
        default=None,
        description=(
            "Optional retry policy for transient model-provider failures. "
            "When None, no retries are attempted. "
            "Only ModelProviderConnectionError and ModelProviderResponseError "
            "are retried. Tool execution, permission errors and all other "
            "failures are never retried."
        ),
    )

    execution_timeout_s: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Wall-clock timeout for the entire execute() call in seconds. "
            "0.0 means no timeout (default). When exceeded, asyncio.CancelledError "
            "is raised and stop_reason is set to 'timed_out'."
        ),
    )

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Ensure log level is valid."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v not in valid_levels:
            raise ConfigurationError(
                f"Invalid log level '{v}'. Must be one of: {', '.join(valid_levels)}"
            )
        return v

    model_config = {
        "frozen": True,  # Make config immutable after creation
        "extra": "forbid",  # Reject unknown fields
    }


class ModelProviderConfig(BaseModel):
    """Configuration for a model provider.

    Attributes:
        provider_type: Type of provider (ollama, openai, anthropic, etc.)
        base_url: Base URL for the provider API
        api_key: Optional API key for authentication
        model_name: Name of the model to use
        timeout_seconds: Request timeout in seconds
    """

    provider_type: str = Field(
        description="Type of model provider (e.g., 'ollama', 'openai')",
    )

    base_url: str = Field(
        description="Base URL for the provider API",
    )

    api_key: str | None = Field(
        default=None,
        description="API key for authentication (if required)",
    )

    model_name: str = Field(
        description="Name of the model to use",
    )

    timeout_seconds: int = Field(
        default=30,
        ge=1,
        description="Request timeout in seconds",
    )

    @field_validator("provider_type")
    @classmethod
    def validate_provider_type(cls, v: str) -> str:
        """Ensure provider type is not empty."""
        if not v or not v.strip():
            raise ConfigurationError("provider_type cannot be empty")
        return v.strip()

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, v: str) -> str:
        """Ensure base URL is valid."""
        if not v or not v.strip():
            raise ConfigurationError("base_url cannot be empty")
        url = v.strip()
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ConfigurationError("base_url must start with http:// or https://")
        return url

    @field_validator("model_name")
    @classmethod
    def validate_model_name(cls, v: str) -> str:
        """Ensure model name is not empty."""
        if not v or not v.strip():
            raise ConfigurationError("model_name cannot be empty")
        return v.strip()

    model_config = {
        "frozen": True,
        "extra": "forbid",
    }
