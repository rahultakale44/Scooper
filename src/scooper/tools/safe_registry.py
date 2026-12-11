"""Safe tool registry with permission enforcement and observability.

This module provides a wrapper around ToolRegistry that enforces
permission policies and approval workflows before tool execution,
and emits structured observability events at each enforcement step.

Concurrency model
-----------------
Execution context (tracer + tool_call_id) is stored in ``contextvars.ContextVar``
objects rather than plain instance attributes.  Each asyncio Task runs inside
its own ``Context`` copy, so ``ContextVar.set()`` inside Task A is invisible to
Task B — even when both Tasks share the same ``SafeToolRegistry`` instance.

This eliminates the race condition where two concurrent tasks could overwrite
each other's tracer reference between the ``set_execution_context`` call and the
first ``await`` inside ``execute()``.

Thread safety
-------------
``ContextVar`` isolation is *per-asyncio-Task*, not per OS-thread.  If multiple
OS threads share the same event loop (unusual but possible), they also share the
same ``Context`` copy and the race reappears.  Scooper is designed for a single
event loop per process; thread-based concurrency is not supported.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import TYPE_CHECKING

from scooper.exceptions import ExecutionLimitExceededError
from scooper.tools.base import ToolInput, ToolResult
from scooper.tools.permissions import (
    ToolPermissionLevel,
    ToolPermissionPolicy,
)
from scooper.tools.registry import ToolRegistry

if TYPE_CHECKING:
    from scooper.observability.tracer import ExecutionTracer

logger = logging.getLogger(__name__)

# Module-level ContextVars — one value per asyncio Task.
# SafeToolRegistry reads these; AgentExecutor sets/clears them.
_ctx_tracer: ContextVar[ExecutionTracer | None] = ContextVar("scooper_exec_tracer", default=None)
_ctx_tool_call_id: ContextVar[str | None] = ContextVar("scooper_exec_tool_call_id", default=None)


class SafeToolRegistry:
    """Tool registry with safety and permission enforcement.

    This registry wraps a standard ToolRegistry and enforces:
    - Permission policies (allowlist/denylist)
    - Approval workflows for sensitive tools
    - Per-execution tool call limits
    - All safety checks before tool execution

    The model never has authority to grant itself permissions.
    All checks are enforced in Python before tool functions execute.

    Observability and concurrency
    ------------------------------
    Execution context (tracer, tool_call_id) is stored in module-level
    ``ContextVar`` objects (``_ctx_tracer``, ``_ctx_tool_call_id``).  Each
    asyncio Task has its own independent copy of these variables, so two
    concurrent Tasks sharing the same ``SafeToolRegistry`` instance cannot
    overwrite each other's context — even at ``await`` points inside
    ``execute()``.

    ``set_execution_context()`` sets the ContextVars for the *current* Task
    and returns token objects so ``clear_execution_context()`` can restore
    the previous values exactly (important for nested calls or re-entrance).

    **IMPORTANT**: The tool call counter (_tool_calls_made) persists across
    executions when reusing the same SafeToolRegistry instance.  Call
    reset_call_count() before starting a new independent execution to ensure
    limits are enforced correctly.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        policy: ToolPermissionPolicy | None = None,
        max_tool_calls_per_execution: int | None = None,
        session_id: str | None = None,
    ):
        """Initialize the safe tool registry.

        Args:
            registry: Underlying tool registry
            policy: Optional permission policy
            max_tool_calls_per_execution: Maximum tool calls allowed per execution.
                **IMPORTANT**: This limit persists across multiple execute() calls.
                Call reset_call_count() between independent executions.
            session_id: Optional session identifier for approval context
        """
        self._registry = registry
        self._policy = policy
        self._max_tool_calls = max_tool_calls_per_execution
        self._session_id = session_id
        self._tool_calls_made = 0

        logger.info(
            f"Initialized SafeToolRegistry: "
            f"policy={'configured' if policy else 'none'}, "
            f"max_calls={max_tool_calls_per_execution or 'unlimited'}, "
            f"session={session_id or 'none'}"
        )

    def set_execution_context(
        self,
        tracer: ExecutionTracer | None,
        tool_call_id: str | None,
    ) -> tuple[object, object]:
        """Set per-call execution context for the current asyncio Task.

        Uses ContextVar so concurrent Tasks sharing this registry cannot
        overwrite each other's context.  Returns the reset tokens so the
        caller can restore previous values via ``clear_execution_context()``.

        Args:
            tracer: The active ExecutionTracer for this execution.
            tool_call_id: The model-assigned identifier for the current tool call.

        Returns:
            Tuple of (tracer_token, call_id_token) for restoration.
        """
        tracer_token = _ctx_tracer.set(tracer)
        call_id_token = _ctx_tool_call_id.set(tool_call_id)
        return tracer_token, call_id_token

    def clear_execution_context(
        self,
        tokens: tuple[object, object] | None = None,
    ) -> None:
        """Restore execution context to its previous value.

        Args:
            tokens: The (tracer_token, call_id_token) returned by
                    ``set_execution_context()``.  When provided, the ContextVar
                    is reset to its exact previous value (safe for nested calls).
                    When None, the ContextVar is reset to its default (None).
        """
        if tokens is not None:
            tracer_token, call_id_token = tokens
            _ctx_tracer.reset(tracer_token)  # type: ignore[arg-type]
            _ctx_tool_call_id.reset(call_id_token)  # type: ignore[arg-type]
        else:
            _ctx_tracer.set(None)
            _ctx_tool_call_id.set(None)

    async def execute(
        self,
        tool_name: str,
        tool_input: ToolInput,
        timeout: float | None = None,
    ) -> ToolResult:
        """Execute a tool with full safety enforcement.

        Enforcement order:
        1. Check tool call limits
        2. Lookup tool (fails if not registered)
        3. Check permission policy
        4. Request approval if required
        5. Execute tool via underlying registry

        Args:
            tool_name: Name of the tool to execute
            tool_input: Input parameters for the tool
            timeout: Execution timeout in seconds

        Returns:
            ToolResult with execution outcome

        Raises:
            ExecutionLimitExceededError: If tool call limit exceeded
            ToolPermissionDeniedError: If tool is denied by policy
            ToolApprovalRequiredError: If approval required but not configured
            ToolApprovalDeniedError: If approval is denied
            ToolNotFoundError: If tool is not found
            ToolValidationError: If input validation fails
            ToolExecutionError: If execution fails
        """
        tracer = _ctx_tracer.get()
        call_id = _ctx_tool_call_id.get() or "unknown"

        # 1. Check execution limits
        if self._max_tool_calls is not None and self._tool_calls_made >= self._max_tool_calls:
            logger.error(
                f"Tool call limit exceeded: {self._tool_calls_made}/{self._max_tool_calls}"
            )
            # Emit permission.denied before raising — guaranteed audit record
            if tracer:
                await tracer.emit(
                    tracer.make_tool_permission_denied(
                        tool_call_id=call_id,
                        tool_name=tool_name,
                        denial_reason="execution_limit_exceeded",
                    )
                )
            raise ExecutionLimitExceededError(
                f"Maximum tool calls per execution ({self._max_tool_calls}) exceeded"
            )

        # 2. Lookup tool (validates registration)
        tool = self._registry.get(tool_name)

        # 3. Check permission policy
        if self._policy:
            try:
                self._policy.check_permission(tool_name)
            except Exception as exc:
                # Determine denial reason from exception message for the event
                msg = str(exc).lower()
                denial_reason = "denylist" if "denylist" in msg else "not_in_allowlist"
                if tracer:
                    await tracer.emit(
                        tracer.make_tool_permission_denied(
                            tool_call_id=call_id,
                            tool_name=tool_name,
                            denial_reason=denial_reason,
                        )
                    )
                raise  # re-raise the original ToolPermissionDeniedError

        # 4. Request approval if required
        if tool.permission_level == ToolPermissionLevel.REQUIRES_APPROVAL:
            if self._policy:
                # Emit approval.requested before calling the callback
                if tracer:
                    await tracer.emit(
                        tracer.make_tool_approval_requested(
                            tool_call_id=call_id,
                            tool_name=tool_name,
                        )
                    )
                try:
                    await self._policy.request_approval(tool_name, tool_input, self._session_id)
                except Exception as exc:
                    # Determine whether this was an explicit denial or callback error
                    from scooper.exceptions import ToolApprovalRequiredError

                    if isinstance(exc, ToolApprovalRequiredError):
                        denial_reason = "approval_required_no_handler"
                    else:
                        # Both explicit denial and callback exception arrive as
                        # ToolApprovalDeniedError (the latter is wrapped by policy)
                        exc_msg = str(exc).lower()
                        denial_reason = (
                            "approval_callback_error"
                            if "approval failed due to error" in exc_msg
                            else "approval_denied"
                        )
                    if tracer:
                        await tracer.emit(
                            tracer.make_tool_approval_denied(
                                tool_call_id=call_id,
                                tool_name=tool_name,
                                denial_reason=denial_reason,
                            )
                        )
                    raise
                # Approval granted
                if tracer:
                    await tracer.emit(
                        tracer.make_tool_approval_granted(
                            tool_call_id=call_id,
                            tool_name=tool_name,
                        )
                    )
            else:
                # No policy means no approval mechanism — fail closed
                from scooper.exceptions import ToolApprovalRequiredError

                if tracer:
                    await tracer.emit(
                        tracer.make_tool_permission_denied(
                            tool_call_id=call_id,
                            tool_name=tool_name,
                            denial_reason="approval_required_no_handler",
                        )
                    )
                raise ToolApprovalRequiredError(
                    f"Tool '{tool_name}' requires approval but no policy is configured"
                )
        else:
            # Permission checks passed and no approval needed → granted
            if tracer and self._policy:
                await tracer.emit_safe(
                    tracer.make_tool_permission_granted(
                        tool_call_id=call_id,
                        tool_name=tool_name,
                    )
                )

        # 5. Execute via underlying registry
        logger.info(f"Executing tool '{tool_name}' (call {self._tool_calls_made + 1})")
        self._tool_calls_made += 1

        return await self._registry.execute(tool_name, tool_input, timeout)

    def reset_call_count(self) -> None:
        """Reset the tool call counter.

        Used when starting a new execution with the same registry.
        """
        logger.debug(f"Resetting tool call count (was {self._tool_calls_made})")
        self._tool_calls_made = 0

    @property
    def tool_calls_made(self) -> int:
        """Get the number of tool calls made."""
        return self._tool_calls_made

    @property
    def registry(self) -> ToolRegistry:
        """Get the underlying tool registry."""
        return self._registry

    @property
    def policy(self) -> ToolPermissionPolicy | None:
        """Get the permission policy."""
        return self._policy

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"SafeToolRegistry("
            f"tools={len(self._registry)}, "
            f"policy={'yes' if self._policy else 'no'}, "
            f"calls={self._tool_calls_made}/{self._max_tool_calls or '∞'}"
            f")"
        )
