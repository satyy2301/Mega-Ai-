"""
Base agent class — all agents inherit from this.
Provides: budget declaration, tool calling with retry, structured logging.
"""
from __future__ import annotations

import hashlib
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Callable

from app.context.budget_manager import BudgetManager
from app.context.schema import PolicyViolation, SharedContext, StreamEvent

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    agent_id: str = "base"
    max_context_budget: int = 2000

    def __init__(self, emit: Callable | None = None):
        """
        emit: async callable(StreamEvent) for real-time SSE streaming.
              If None, events are only logged.
        """
        self._emit = emit

    async def emit(self, event: StreamEvent) -> None:
        if self._emit:
            try:
                await self._emit(event)
            except Exception as exc:
                logger.warning("Emit failed: %s", exc)

    @abstractmethod
    async def execute(self, ctx: SharedContext, budget: BudgetManager) -> SharedContext:
        """Run the agent. Must update ctx and return it."""
        ...

    # ── Tool calling with retry ───────────────────────────────────────────────

    async def call_tool_with_retry(
        self,
        tool,
        ctx: SharedContext,
        agent_id: str,
        **kwargs,
    ):
        """
        Calls a tool up to TOOL_MAX_RETRIES times if the result is insufficient.
        Each attempt is logged separately. Agent decides acceptance after each call.
        """
        from app.config import settings

        last_result = None
        last_record = None

        for attempt in range(1, settings.TOOL_MAX_RETRIES + 2):  # +1 for initial attempt
            result, record = await tool.run(
                agent_id=agent_id,
                job_id=ctx.job_id,
                attempt=attempt,
                **kwargs,
            )
            ctx.tool_calls.append(record)

            # Agent decides acceptance
            accepted = result.success and self._accept_tool_result(result, attempt)
            record.accepted = accepted

            if accepted:
                logger.info("Agent %s accepted tool %s on attempt %d", agent_id, tool.name, attempt)
                return result, record

            if attempt <= settings.TOOL_MAX_RETRIES:
                logger.info(
                    "Agent %s rejected tool %s result (attempt %d) — will retry",
                    agent_id, tool.name, attempt,
                )
                record.rejection_reason = self._rejection_reason(result)
                kwargs = self._modify_kwargs_for_retry(kwargs, result, attempt)
            else:
                record.rejection_reason = "Max retries reached"

            last_result = result
            last_record = record

        return last_result, last_record

    def _accept_tool_result(self, result, attempt: int) -> bool:
        """Override to define acceptance criteria per agent."""
        return result.success

    def _rejection_reason(self, result) -> str:
        return result.error or "Result deemed insufficient"

    def _modify_kwargs_for_retry(self, kwargs: dict, result, attempt: int) -> dict:
        """Override to modify tool inputs on retry."""
        return kwargs

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _hash(text: str) -> str:
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    def _log(self, msg: str, **extra) -> None:
        logger.info("[%s] %s %s", self.agent_id, msg, extra or "")
