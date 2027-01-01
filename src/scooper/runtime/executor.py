"""Agent execution engine.

This module implements the core execution loop for agents,
managing the interaction between agents, models, and tools.
"""

import asyncio
import logging
import random
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from scooper.runtime.stream import AgentStream

from pydantic import BaseModel, Field

from scooper.config import ScooperConfig
from scooper.exceptions import (
    ExecutionLimitExceededError,
    ModelProviderConnectionError,
    ModelProviderResponseError,
    ModelProviderRetryExhaustedError,
    RuntimeMaxIterationsError,
    ToolApprovalDeniedError,
    ToolApprovalRequiredError,
    ToolExecutionError,
    ToolNotFoundError,
    ToolPermissionDeniedError,
    ToolValidationError,
)
from scooper.models.base import Message, ModelProvider, ModelRequest, ModelResponse, ToolCall
from scooper.observability.tracer import ExecutionTracer, null_tracer
from scooper.runtime.agent import Agent
from scooper.tools.base import ToolInput
from scooper.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# Exceptions that may indicate a transient model-provider problem and can be
# retried safely (the request has not yet produced side effects).
_RETRYABLE_PROVIDER_ERRORS = (ModelProviderConnectionError, ModelProviderResponseError)


class ExecutionResult(BaseModel):
    """Result of agent execution.

    Attributes:
        success: Whether execution completed successfully
        final_output: The final output from the agent
        iterations: Number of iterations executed
        stop_reason: Why execution stopped (completed, max_iterations, error)
        tool_calls_made: Number of tool calls executed during the run
        execution_id: Unique identifier for this execution (from the tracer)
        error: Error message if execution failed
        metadata: Additional execution metadata
    """

    success: bool = Field(
        description="Whether execution completed successfully",
    )

    final_output: str | None = Field(
        default=None,
        description="Final output from the agent",
    )

    iterations: int = Field(
        description="Number of iterations executed",
    )

    stop_reason: str = Field(
        description="Why execution stopped (completed, max_iterations, error)",
    )

    tool_calls_made: int = Field(
        default=0,
        description="Number of tool calls executed during the run",
    )

    execution_id: str | None = Field(
        default=None,
        description="Unique identifier for this execution (correlates audit events)",
    )

    error: str | None = Field(
        default=None,
        description="Error message if execution failed",
    )

    metadata: dict[str, Any] | None = Field(
        default=None,
        description="Additional execution metadata",
    )

    model_config = {
        "frozen": True,
    }


class AgentExecutor:
    """Executes agents with configured model providers and tools.

    The executor manages the multi-step execution lifecycle, coordinating
    between the agent, model provider, and tool registry.  It enforces
    iteration limits, handles tool execution with proper error handling,
    and emits structured observability events via an optional ``ExecutionTracer``.

    **SECURITY WARNING**: This executor accepts ANY ToolRegistry instance,
    including the basic ToolRegistry which provides NO permission enforcement,
    approval workflows, or execution limits.  For production use with untrusted
    models or sensitive tools:

    1. Use SafeToolRegistry instead of ToolRegistry
    2. Configure appropriate ToolPermissionPolicy with allowlist/denylist
    3. Provide approval callbacks for sensitive operations
    4. Set max_tool_calls_per_execution limits
    5. Reset SafeToolRegistry.reset_call_count() between independent executions

    See: scooper.tools.SafeToolRegistry and examples/safe_tool_execution.py

    Attributes:
        config: Global Scooper configuration
        model_provider: Model provider for generating responses
        tool_registry: Optional tool registry for tool execution
        tracer: Optional execution tracer for structured observability events
    """

    def __init__(
        self,
        config: ScooperConfig,
        model_provider: ModelProvider,
        tool_registry: ToolRegistry | None = None,
        tracer: ExecutionTracer | None = None,
    ):
        """Initialize the executor.

        Args:
            config: Global Scooper configuration
            model_provider: Model provider for generation
            tool_registry: Optional tool registry for tool execution.
                **SECURITY**: Use SafeToolRegistry for production to enforce
                permission policies, approval workflows, and execution limits.
                A regular ToolRegistry provides NO safety controls.
            tracer: Optional ExecutionTracer for structured observability.
                When None, a null tracer (no-op) is used automatically.
                Pass an ExecutionTracer with one or more EventSinks to receive
                structured events about executions, model calls, tool calls,
                and permission decisions.
        """
        self.config = config
        self.model_provider = model_provider
        self.tool_registry = tool_registry
        self._tracer_factory = tracer  # may be None — see _make_tracer()

        # Configure logging
        logging.basicConfig(
            level=getattr(logging, config.log_level),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )

    def _make_tracer(self, agent_name: str, session_id: str | None = None) -> ExecutionTracer:
        """Return a fresh tracer for a new execution.

        When a tracer was supplied at construction time, a new tracer is
        created with the same sinks and the given agent_name/session_id so
        that every execution gets a distinct execution_id.

        When no tracer was supplied, a null tracer (no sinks) is returned.
        """
        if self._tracer_factory is not None:
            return ExecutionTracer(
                agent_name=agent_name,
                session_id=session_id,
                sinks=list(self._tracer_factory._sinks),
            )
        return null_tracer(agent_name=agent_name, session_id=session_id)

    def execute_stream(self, agent: Agent, task: str) -> "AgentStream":
        """Return a streaming interface for an agent execution.

        Returns an ``AgentStream`` that yields typed ``AgentStreamEvent``
        objects.  Text arrives incrementally when the provider supports
        streaming; otherwise the full response is delivered as a single
        ``TextChunkEvent``.

        The stream is an async context manager and an async iterator.
        It drives the same execution loop as ``execute()`` and applies
        the same permission enforcement, retries and timeouts.

        Args:
            agent: The agent to execute.
            task:  The task prompt.

        Returns:
            An ``AgentStream`` instance.

        Example::

            async for event in executor.execute_stream(agent, task):
                if isinstance(event, TextChunkEvent):
                    print(event.content, end="", flush=True)
        """
        from scooper.runtime.stream import AgentStream

        return AgentStream(executor=self, agent=agent, task=task)

    async def execute(self, agent: Agent, task: str) -> ExecutionResult:
        """Execute an agent on a given task with multi-step tool integration.

        The executor runs a bounded loop where:
        1. The model generates a response (text or tool calls)
        2. If text response, execution completes successfully
        3. If tool calls, execute them via the registry
        4. Feed tool results back to the model
        5. Repeat until completion or max iterations

        When ``config.execution_timeout_s > 0``, the entire run is wrapped in
        ``asyncio.wait_for``.  On timeout, an ``execution.timed_out`` event is
        emitted and ``ExecutionResult(stop_reason="timed_out")`` is returned
        with accurate ``iterations`` and ``tool_calls_made`` values reflecting
        work completed before the deadline.

        ``asyncio.CancelledError`` propagates correctly: an
        ``execution.cancelled`` event is emitted with accurate counters and
        the error re-raised.

        Args:
            agent: The agent to execute
            task: The task or prompt for the agent

        Returns:
            ExecutionResult with the execution outcome
        """
        tracer = self._make_tracer(agent.name)
        timeout = self.config.execution_timeout_s

        # Shared accounting containers written by _run_loop at each loop
        # boundary.  Single-element lists are the simplest mutable containers
        # that work across coroutine suspension without introducing any shared
        # executor state.  Each execute() call creates its own independent pair
        # so concurrent invocations cannot interfere with one another.
        iteration_ref: list[int] = [0]
        tool_calls_ref: list[int] = [0]

        if timeout > 0:
            try:
                return await asyncio.wait_for(
                    self._run_loop(
                        agent=agent,
                        task=task,
                        tracer=tracer,
                        conversation_history=[],
                        session_id=None,
                        iteration_ref=iteration_ref,
                        tool_calls_ref=tool_calls_ref,
                    ),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                logger.error(f"Execution timed out after {timeout}s for agent '{agent.name}'")
                await tracer.emit(
                    tracer.make_execution_timed_out(
                        timeout_s=timeout,
                        iterations=iteration_ref[0],
                        tool_calls_made=tool_calls_ref[0],
                    )
                )
                return ExecutionResult(
                    success=False,
                    iterations=iteration_ref[0],
                    stop_reason="timed_out",
                    tool_calls_made=tool_calls_ref[0],
                    execution_id=tracer.execution_id,
                    error=f"Execution timed out after {timeout}s",
                )
            except asyncio.CancelledError:
                logger.warning(f"Execution cancelled for agent '{agent.name}'")
                await tracer.emit(
                    tracer.make_execution_cancelled(
                        iterations=iteration_ref[0],
                        tool_calls_made=tool_calls_ref[0],
                    )
                )
                raise

        # No timeout — run directly but still catch CancelledError for the event
        try:
            return await self._run_loop(
                agent=agent,
                task=task,
                tracer=tracer,
                conversation_history=[],
                session_id=None,
                iteration_ref=iteration_ref,
                tool_calls_ref=tool_calls_ref,
            )
        except asyncio.CancelledError:
            logger.warning(f"Execution cancelled for agent '{agent.name}'")
            await tracer.emit(
                tracer.make_execution_cancelled(
                    iterations=iteration_ref[0],
                    tool_calls_made=tool_calls_ref[0],
                )
            )
            raise

    async def _run_loop(
        self,
        agent: Agent,
        task: str,
        tracer: ExecutionTracer,
        conversation_history: list[Message],
        session_id: str | None,
        model_provider_override: ModelProvider | None = None,
        iteration_ref: list[int] | None = None,
        tool_calls_ref: list[int] | None = None,
    ) -> ExecutionResult:
        """Core execution loop shared by all executor subclasses.

        Args:
            agent: The agent to execute
            task: The task or prompt for the agent
            tracer: Per-execution tracer (carries execution_id, session_id)
            conversation_history: Pre-existing messages for resumed sessions
            session_id: Persistent session identifier (None for stateless runs)
            model_provider_override: Optional execution-local provider used in
                place of ``self.model_provider`` for this execution only.  The
                streaming path passes a per-stream interceptor here so that
                concurrent executions never mutate or race on the shared
                ``executor.model_provider`` attribute.  When None (all
                non-streaming callers), behaviour is unchanged.
            iteration_ref: Optional single-element list; written at each
                iteration boundary so callers can read accurate counts even
                when this coroutine is cancelled mid-flight.  When None, a
                private container is used (backward compatible).
            tool_calls_ref: Optional single-element list; written after each
                tool call completes so callers see accurate counts on timeout
                or cancellation.  When None, a private container is used.

        Returns:
            ExecutionResult with the execution outcome
        """
        logger.info(f"Starting execution for agent '{agent.name}' on task: {task}")

        # Execution-local provider resolution: explicit parameter first, the
        # executor's shared provider only as the default.  Never assigned back
        # onto the executor, so concurrent executions cannot interfere.
        provider = model_provider_override or self.model_provider

        max_iterations = agent.config.max_iterations or self.config.max_iterations
        resumed = len(conversation_history) > 0

        # Use caller-supplied containers if provided, otherwise use private ones.
        # This keeps existing callers backward compatible and lets execute() and
        # session_executor read accurate counts even on timeout/cancellation.
        _iter_ref = iteration_ref if iteration_ref is not None else [0]
        _tool_ref = tool_calls_ref if tool_calls_ref is not None else [0]

        # Emit execution.started
        await tracer.emit(
            tracer.make_execution_started(max_iterations=max_iterations, resumed=resumed)
        )

        iteration_count = 0
        tool_calls_made = 0

        conversation: list[Message] = list(conversation_history)

        try:
            # Health check
            is_healthy = await provider.health_check()
            if not is_healthy:
                logger.error("Model provider health check failed")
                result = ExecutionResult(
                    success=False,
                    iterations=0,
                    stop_reason="provider_unhealthy",
                    execution_id=tracer.execution_id,
                    error="Model provider is not available",
                )
                await tracer.emit(
                    tracer.make_execution_failed(
                        stop_reason="provider_unhealthy",
                        iterations=0,
                        tool_calls_made=0,
                    )
                )
                return result

            # Build first user message
            if len(conversation) == 0:
                user_msg = Message(role="user", content=f"{agent.system_prompt}\n\nTask: {task}")
            else:
                user_msg = Message(role="user", content=task)
            conversation.append(user_msg)

            # Persist the first message if subclass needs it
            await self._on_new_message(session_id, user_msg)

            # Main loop
            for iteration in range(max_iterations):
                iteration_count = iteration + 1
                _iter_ref[0] = iteration_count  # keep caller-visible count current
                logger.debug(f"Iteration {iteration_count}/{max_iterations}")

                request = ModelRequest(
                    messages=conversation,
                    max_tokens=1024,
                    temperature=0.7,
                )

                await tracer.emit_safe(
                    tracer.make_model_request_started(
                        iteration=iteration_count,
                        messages_in_context=len(conversation),
                    )
                )

                # Use _generate_with_retry which handles retry policy internally
                # and emits model.request.completed / model.request.failed events.
                # The execution-local provider is passed explicitly so retries
                # target the same provider this execution resolved.
                response: ModelResponse = await self._generate_with_retry(
                    request, tracer, iteration_count, provider
                )

                if response.response_type == "text":
                    logger.info(
                        f"Execution completed successfully in {iteration_count} iteration(s), "
                        f"{tool_calls_made} tool call(s)"
                    )

                    # Persist assistant message if subclass needs it
                    assistant_msg = Message(role="assistant", content=response.content)
                    conversation.append(assistant_msg)
                    await self._on_new_message(session_id, assistant_msg)

                    result = ExecutionResult(
                        success=True,
                        final_output=response.content,
                        iterations=iteration_count,
                        stop_reason="completed",
                        tool_calls_made=tool_calls_made,
                        execution_id=tracer.execution_id,
                        metadata={
                            "agent_name": agent.name,
                            "finish_reason": response.finish_reason,
                            "token_count": response.token_count,
                            "resumed": resumed,
                        },
                    )
                    await tracer.emit(
                        tracer.make_execution_completed(
                            iterations=iteration_count,
                            tool_calls_made=tool_calls_made,
                            token_count=response.token_count,
                        )
                    )
                    return result

                elif response.response_type == "tool_calls" and response.tool_calls:
                    if not self.tool_registry:
                        error_msg = "Model requested tool calls but no tool registry is configured"
                        logger.error(error_msg)
                        result = ExecutionResult(
                            success=False,
                            iterations=iteration_count,
                            stop_reason="no_tool_registry",
                            tool_calls_made=tool_calls_made,
                            execution_id=tracer.execution_id,
                            error=error_msg,
                        )
                        await tracer.emit(
                            tracer.make_execution_failed(
                                stop_reason="no_tool_registry",
                                iterations=iteration_count,
                                tool_calls_made=tool_calls_made,
                            )
                        )
                        return result

                    assistant_msg = Message(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                    conversation.append(assistant_msg)
                    await self._on_new_message(session_id, assistant_msg)

                    for tool_call in response.tool_calls:
                        # Emit tool.call.requested (before any enforcement)
                        await tracer.emit_safe(
                            tracer.make_tool_call_requested(
                                tool_call_id=tool_call.id,
                                tool_name=tool_call.name,
                                argument_keys=sorted(tool_call.arguments.keys()),
                            )
                        )

                        tool_calls_made += 1
                        tool_msg = await self._execute_tool_call(tool_call, tracer, tool_calls_made)
                        _tool_ref[0] = tool_calls_made  # update after tool completes
                        conversation.append(tool_msg)
                        await self._on_new_message(session_id, tool_msg)

                    continue

                else:
                    error_msg = f"Unexpected model response format: {response.response_type}"
                    logger.error(error_msg)
                    result = ExecutionResult(
                        success=False,
                        iterations=iteration_count,
                        stop_reason="invalid_response",
                        tool_calls_made=tool_calls_made,
                        execution_id=tracer.execution_id,
                        error=error_msg,
                    )
                    await tracer.emit(
                        tracer.make_execution_failed(
                            stop_reason="invalid_response",
                            iterations=iteration_count,
                            tool_calls_made=tool_calls_made,
                        )
                    )
                    return result

            logger.error(f"Max iterations ({max_iterations}) exceeded")
            raise RuntimeMaxIterationsError(
                f"Execution exceeded maximum iterations ({max_iterations})"
            )

        except RuntimeMaxIterationsError:
            result = ExecutionResult(
                success=False,
                iterations=iteration_count,
                stop_reason="max_iterations",
                tool_calls_made=tool_calls_made,
                execution_id=tracer.execution_id,
                error=f"Maximum iterations ({max_iterations}) exceeded",
            )
            await tracer.emit(
                tracer.make_execution_failed(
                    stop_reason="max_iterations",
                    iterations=iteration_count,
                    tool_calls_made=tool_calls_made,
                )
            )
            return result

        except ExecutionLimitExceededError as e:
            logger.error(f"Execution limit exceeded: {e}")
            result = ExecutionResult(
                success=False,
                iterations=iteration_count,
                stop_reason="tool_limit_exceeded",
                tool_calls_made=tool_calls_made,
                execution_id=tracer.execution_id,
                error=str(e),
            )
            await tracer.emit(
                tracer.make_execution_failed(
                    stop_reason="tool_limit_exceeded",
                    iterations=iteration_count,
                    tool_calls_made=tool_calls_made,
                    error=e,
                )
            )
            return result

        except (ToolPermissionDeniedError, ToolApprovalRequiredError, ToolApprovalDeniedError) as e:
            logger.error(f"Tool permission or approval failure stopped execution: {e}")
            result = ExecutionResult(
                success=False,
                iterations=iteration_count,
                stop_reason="tool_permission_denied",
                tool_calls_made=tool_calls_made,
                execution_id=tracer.execution_id,
                error=str(e),
            )
            await tracer.emit(
                tracer.make_execution_failed(
                    stop_reason="tool_permission_denied",
                    iterations=iteration_count,
                    tool_calls_made=tool_calls_made,
                    error=e,
                )
            )
            return result

        except ModelProviderRetryExhaustedError as e:
            logger.error(f"Model provider retry exhausted: {e}")
            result = ExecutionResult(
                success=False,
                iterations=iteration_count,
                stop_reason="provider_error",
                tool_calls_made=tool_calls_made,
                execution_id=tracer.execution_id,
                error=str(e),
            )
            await tracer.emit(
                tracer.make_execution_failed(
                    stop_reason="provider_error",
                    iterations=iteration_count,
                    tool_calls_made=tool_calls_made,
                    error=e,
                )
            )
            return result

        except Exception as e:
            logger.error(f"Execution failed: {e}")
            result = ExecutionResult(
                success=False,
                iterations=iteration_count,
                stop_reason="error",
                tool_calls_made=tool_calls_made,
                execution_id=tracer.execution_id,
                error=str(e),
            )
            await tracer.emit(
                tracer.make_execution_failed(
                    stop_reason="error",
                    iterations=iteration_count,
                    tool_calls_made=tool_calls_made,
                    error=e,
                )
            )
            return result

    async def _on_new_message(self, session_id: str | None, message: Message) -> None:
        """Hook for subclasses to persist new messages.

        The base implementation is a no-op.  PersistentAgentExecutor overrides
        this to save messages to the SessionStore.

        Args:
            session_id: Session identifier (None in stateless executions)
            message: The new message to persist
        """

    async def _generate_with_retry(
        self,
        request: ModelRequest,
        tracer: ExecutionTracer,
        iteration: int,
        provider: ModelProvider | None = None,
    ) -> ModelResponse:
        """Call a model provider's generate() with optional retry on transient failures.

        Only ``ModelProviderConnectionError`` and ``ModelProviderResponseError``
        are retried.  All other exceptions propagate immediately.

        Tool execution is never wrapped by this method, so non-idempotent side
        effects cannot be retried accidentally.

        Args:
            request: The model request to send.
            tracer: Current execution tracer for event emission.
            iteration: 1-based iteration index for event correlation.
            provider: Optional execution-local provider to call instead of
                ``self.model_provider``.  Used by the streaming path so each
                execution resolves its own interceptor without mutating the
                shared executor attribute.  When None, the shared provider is
                used exactly as before.

        Returns:
            ModelResponse on success.

        Raises:
            ModelProviderRetryExhaustedError: When all attempts fail.
            Any non-retryable exception from the provider.
        """
        call_provider = provider or self.model_provider
        policy = self.config.retry_policy
        max_attempts = policy.max_attempts if policy else 1

        for attempt in range(1, max_attempts + 1):
            try:
                model_start = time.monotonic()
                response = await call_provider.generate(request)
                model_elapsed_ms = (time.monotonic() - model_start) * 1000.0

                tool_call_count = len(response.tool_calls) if response.tool_calls else 0
                await tracer.emit_safe(
                    tracer.make_model_request_completed(
                        iteration=iteration,
                        response_type=response.response_type,
                        finish_reason=response.finish_reason,
                        token_count=response.token_count,
                        duration_ms=model_elapsed_ms,
                        tool_call_count=tool_call_count,
                        attempt=attempt,
                    )
                )
                return response

            except _RETRYABLE_PROVIDER_ERRORS as e:
                will_retry = attempt < max_attempts

                # Compute delay with exponential backoff and optional jitter
                if will_retry and policy:
                    raw_delay = min(
                        policy.base_delay_s * (policy.backoff_factor ** (attempt - 1)),
                        policy.max_delay_s,
                    )
                    if policy.jitter:
                        raw_delay *= 1.0 + random.uniform(0, 0.5)  # noqa: S311
                    delay_s = raw_delay
                else:
                    delay_s = 0.0

                logger.warning(
                    f"Model provider failed on attempt {attempt}/{max_attempts}: {e}"
                    + (f" — retrying in {delay_s:.2f}s" if will_retry else " — no retry")
                )

                await tracer.emit_safe(
                    tracer.make_model_request_failed(
                        iteration=iteration,
                        attempt=attempt,
                        error=e,
                        will_retry=will_retry,
                        delay_s=delay_s,
                    )
                )

                if will_retry:
                    await asyncio.sleep(delay_s)
                else:
                    raise ModelProviderRetryExhaustedError(
                        f"Model provider failed after {max_attempts} attempt(s): {e}"
                    ) from e

        # This line is unreachable: the loop either returns a response or raises.
        # The explicit raise satisfies mypy's return-type checker.
        raise ModelProviderRetryExhaustedError(  # pragma: no cover
            "Model provider failed: no attempts were made"
        )

    async def _execute_tool_call(
        self,
        tool_call: ToolCall,
        tracer: ExecutionTracer,
        call_number: int,
    ) -> Message:
        """Execute a single tool call and return the result as a conversation message.

        Permission/approval errors are re-raised so the outer loop can emit
        the ``execution.failed`` event and stop cleanly.

        Args:
            tool_call: The tool call to execute
            tracer: Current execution tracer for event emission
            call_number: 1-based sequence number within this execution

        Returns:
            Message containing the tool execution result
        """
        logger.debug(f"Executing tool call: {tool_call.name} (id={tool_call.id})")
        assert self.tool_registry is not None, "Tool registry must not be None"

        tool_start = time.monotonic()

        # Inject execution context into SafeToolRegistry so it can emit
        # permission/approval events with the correct correlation IDs.
        # Uses ContextVar — safe for concurrent Tasks sharing the same registry.
        from scooper.tools.safe_registry import SafeToolRegistry as _SafeReg

        _is_safe = isinstance(self.tool_registry, _SafeReg)
        _ctx_tokens: tuple[object, object] | None = None
        if _is_safe:
            _ctx_tokens = self.tool_registry.set_execution_context(tracer, tool_call.id)  # type: ignore[attr-defined]

        try:
            tool_input = ToolInput(**tool_call.arguments)

            await tracer.emit_safe(
                tracer.make_tool_call_started(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    call_number=call_number,
                )
            )

            result = await self.tool_registry.execute(
                tool_name=tool_call.name,
                tool_input=tool_input,
            )

            elapsed = (time.monotonic() - tool_start) * 1000.0

            if result.success:
                logger.debug(f"Tool {tool_call.name} succeeded: {str(result.output)[:100]}")
                content = (
                    str(result.output)
                    if result.output is not None
                    else "Tool executed successfully"
                )
            else:
                logger.warning(f"Tool {tool_call.name} failed: {result.error}")
                content = f"Tool execution failed: {result.error}"

            await tracer.emit_safe(
                tracer.make_tool_call_completed(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    call_number=call_number,
                    success=result.success,
                    duration_ms=elapsed,
                )
            )

            return Message(
                role="tool",
                content=content,
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

        except ToolNotFoundError as e:
            elapsed = (time.monotonic() - tool_start) * 1000.0
            logger.error(f"Tool not found: {tool_call.name}")
            await tracer.emit_safe(
                tracer.make_tool_call_failed(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    call_number=call_number,
                    error=e,
                    duration_ms=elapsed,
                )
            )
            return Message(
                role="tool",
                content=f"Error: Tool '{tool_call.name}' not found. {str(e)}",
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

        except ToolValidationError as e:
            elapsed = (time.monotonic() - tool_start) * 1000.0
            logger.error(f"Tool validation failed for {tool_call.name}: {e}")
            await tracer.emit_safe(
                tracer.make_tool_call_failed(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    call_number=call_number,
                    error=e,
                    duration_ms=elapsed,
                )
            )
            return Message(
                role="tool",
                content=f"Error: Invalid arguments for tool '{tool_call.name}'. {str(e)}",
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

        except ToolExecutionError as e:
            elapsed = (time.monotonic() - tool_start) * 1000.0
            logger.error(f"Tool execution failed for {tool_call.name}: {e}")
            await tracer.emit_safe(
                tracer.make_tool_call_failed(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    call_number=call_number,
                    error=e,
                    duration_ms=elapsed,
                )
            )
            return Message(
                role="tool",
                content=f"Error: Tool execution failed. {str(e)}",
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

        except ExecutionLimitExceededError:
            # Re-raise: stops the entire execution loop
            raise

        except ToolPermissionDeniedError as e:
            logger.warning(f"Tool '{tool_call.name}' denied by permission policy: {e}")
            raise

        except ToolApprovalRequiredError as e:
            logger.error(
                f"Tool '{tool_call.name}' requires approval but no handler configured: {e}"
            )
            raise

        except ToolApprovalDeniedError as e:
            logger.warning(f"Tool '{tool_call.name}' approval denied: {e}")
            raise

        except Exception as e:
            elapsed = (time.monotonic() - tool_start) * 1000.0
            logger.error(f"Unexpected error executing tool {tool_call.name}: {e}")
            await tracer.emit_safe(
                tracer.make_tool_call_failed(
                    tool_call_id=tool_call.id,
                    tool_name=tool_call.name,
                    call_number=call_number,
                    error=e,
                    duration_ms=elapsed,
                )
            )
            return Message(
                role="tool",
                content=f"Error: Unexpected error during tool execution. {str(e)}",
                tool_call_id=tool_call.id,
                name=tool_call.name,
            )

        finally:
            # Always clear execution context from SafeToolRegistry.
            # Pass the reset tokens so nested/concurrent calls are handled correctly.
            if _is_safe:
                self.tool_registry.clear_execution_context(_ctx_tokens)  # type: ignore[attr-defined]
