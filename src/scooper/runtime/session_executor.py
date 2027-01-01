"""Session-aware agent execution with resumable conversations.

This module extends AgentExecutor with session persistence capabilities,
enabling conversations to be saved, loaded, and resumed across program runs.

The execution loop itself lives entirely in AgentExecutor._run_loop().
PersistentAgentExecutor only adds:

1. Session creation / resumption.
2. Message persistence via _on_new_message().
3. Execution-result persistence.
4. Session-aware tracer construction (passes session_id for correlation).
"""

import logging

from scooper.config import ScooperConfig
from scooper.exceptions import SessionError
from scooper.models.base import Message, ModelProvider
from scooper.observability.tracer import ExecutionTracer
from scooper.persistence.session_store import Session, SessionStore
from scooper.runtime.agent import Agent
from scooper.runtime.executor import AgentExecutor, ExecutionResult
from scooper.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class PersistentAgentExecutor(AgentExecutor):
    """Agent executor with session persistence and resumable conversations.

    This executor extends AgentExecutor to automatically persist conversation
    history and execution results to a SessionStore.  It supports:
    - Creating new persisted sessions
    - Resuming from existing session history
    - Automatic message and execution persistence
    - Optional persistence (can be disabled)
    - Full observability via the shared execution tracer

    The executor maintains backward compatibility: it can be used without
    a session_store, in which case it behaves exactly like AgentExecutor.

    **SECURITY WARNING**: Like AgentExecutor, this class accepts ANY ToolRegistry.
    For production use, wrap tools in SafeToolRegistry with appropriate policies.
    See AgentExecutor docstring for security considerations.

    Attributes:
        config: Global Scooper configuration
        model_provider: Model provider for generating responses
        tool_registry: Optional tool registry for tool execution
        session_store: Optional session store for persistence
        tracer: Optional execution tracer for structured observability
    """

    def __init__(
        self,
        config: ScooperConfig,
        model_provider: ModelProvider,
        tool_registry: ToolRegistry | None = None,
        session_store: SessionStore | None = None,
        tracer: ExecutionTracer | None = None,
    ):
        """Initialize the persistent executor.

        Args:
            config: Global Scooper configuration
            model_provider: Model provider for generation
            tool_registry: Optional tool registry for tool execution.
                **SECURITY**: Use SafeToolRegistry for production to enforce
                permission policies and limits.
            session_store: Optional session store for persistence
            tracer: Optional ExecutionTracer for structured observability.
        """
        super().__init__(config, model_provider, tool_registry, tracer)
        self.session_store = session_store
        self._active_session_id: str | None = None

    async def execute_with_session(
        self,
        agent: Agent,
        task: str,
        session_id: str,
        resume: bool = False,
    ) -> tuple[ExecutionResult, Session]:
        """Execute an agent task with session persistence.

        This method creates or resumes a session, executes the agent,
        and persists all messages and execution results.

        Args:
            agent: The agent to execute
            task: The task or prompt for the agent
            session_id: Unique identifier for the session
            resume: If True, resume from existing session history

        Returns:
            Tuple of (ExecutionResult, Session)

        Raises:
            SessionError: If session_store is not configured
            SessionNotFoundError: If resume=True but session doesn't exist
        """
        if not self.session_store:
            raise SessionError("SessionStore is required for execute_with_session")

        if resume:
            session = await self.session_store.get_session(session_id)
            logger.info(f"Resuming session {session_id} for agent '{agent.name}'")

            if session.agent_name != agent.name:
                logger.warning(
                    f"Session agent '{session.agent_name}' != current agent '{agent.name}'"
                )

            conversation_history = await self.session_store.load_messages(session_id)
            logger.info(f"Loaded {len(conversation_history)} messages from session")
        else:
            session = await self.session_store.create_session(
                session_id=session_id,
                agent_name=agent.name,
                metadata={"description": agent.description},
            )
            logger.info(f"Created new session {session_id} for agent '{agent.name}'")
            conversation_history = []

        # Set the active session so _on_new_message can persist messages
        self._active_session_id = session_id

        # Build a session-aware tracer (carries session_id in every event)
        tracer = self._make_tracer(agent.name, session_id=session_id)

        import asyncio as _asyncio

        # Shared accounting containers — same pattern as execute().
        # _run_loop writes into these at each loop boundary so timeout and
        # cancellation handlers can report accurate progress.
        iteration_ref: list[int] = [0]
        tool_calls_ref: list[int] = [0]

        timeout = self.config.execution_timeout_s
        result: ExecutionResult | None = None
        try:
            coro = self._run_loop(
                agent=agent,
                task=task,
                tracer=tracer,
                conversation_history=conversation_history,
                session_id=session_id,
                iteration_ref=iteration_ref,
                tool_calls_ref=tool_calls_ref,
            )
            if timeout > 0:
                try:
                    result = await _asyncio.wait_for(coro, timeout=timeout)
                except _asyncio.TimeoutError:
                    logger.error(
                        f"Session execution timed out after {timeout}s (session={session_id})"
                    )
                    result = ExecutionResult(
                        success=False,
                        iterations=iteration_ref[0],
                        stop_reason="timed_out",
                        tool_calls_made=tool_calls_ref[0],
                        execution_id=tracer.execution_id,
                        error=f"Execution timed out after {timeout}s",
                    )
                    await tracer.emit(
                        tracer.make_execution_timed_out(
                            timeout_s=timeout,
                            iterations=iteration_ref[0],
                            tool_calls_made=tool_calls_ref[0],
                        )
                    )
            else:
                result = await coro

        except _asyncio.CancelledError:
            # Build a synthetic cancelled result so the session record is accurate.
            # The CancelledError is re-raised after persisting.
            result = ExecutionResult(
                success=False,
                iterations=iteration_ref[0],
                stop_reason="cancelled",
                tool_calls_made=tool_calls_ref[0],
                execution_id=tracer.execution_id,
                error="Execution was cancelled",
            )
            raise
        finally:
            self._active_session_id = None
            if result is not None and self.session_store:
                try:
                    await self.session_store.save_execution(session_id, result)
                    logger.debug(f"Saved execution result to session {session_id}")
                except Exception as persist_err:
                    logger.warning(
                        f"Failed to persist execution result for session "
                        f"{session_id}: {persist_err}"
                    )

        return result, session

    async def _on_new_message(self, session_id: str | None, message: Message) -> None:
        """Persist a new message to the session store.

        Called by the shared _run_loop for every new message added to the
        conversation.  Persistence failures are logged but do not stop execution.

        Args:
            session_id: Session identifier
            message: The new message to persist
        """
        if not self.session_store or session_id is None:
            return

        try:
            await self.session_store.save_message(session_id, message)
        except Exception as e:
            logger.warning(f"Failed to persist message: {e}")
