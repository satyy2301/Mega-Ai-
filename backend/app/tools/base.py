"""
Base tool class — defines failure contracts, retry logic, and structured logging.
All tools must inherit from BaseTool and implement _execute().
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from app.config import settings
from app.context.schema import ToolCallRecord

logger = logging.getLogger(__name__)


class ToolResult:
    """Wrapper for tool outputs with a consistent failure contract."""

    def __init__(
        self,
        success: bool,
        data: Any = None,
        error: str = "",
        failure_mode: str = "",  # timeout|empty|malformed|unknown
        latency_ms: int = 0,
    ):
        self.success = success
        self.data = data
        self.error = error
        self.failure_mode = failure_mode
        self.latency_ms = latency_ms

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "failure_mode": self.failure_mode,
            "latency_ms": self.latency_ms,
        }


class BaseTool(ABC):
    name: str = "base_tool"
    description: str = ""
    max_retries: int = settings.TOOL_MAX_RETRIES
    timeout_seconds: int = settings.TOOL_TIMEOUT_SECONDS

    # Failure contracts ───────────────────────────────────────────────────────
    EMPTY_RESULT: dict = {"results": [], "reason": "empty"}
    TIMEOUT_RESULT: dict = {"error": "tool_timeout", "reason": "Operation exceeded time limit"}
    MALFORMED_RESULT: dict = {"error": "malformed_input", "reason": "Input did not match expected schema"}

    @abstractmethod
    async def _execute(self, **kwargs) -> ToolResult:
        """Core tool logic — must be implemented by subclass."""
        ...

    async def run(
        self,
        agent_id: str,
        job_id: str,
        attempt: int = 1,
        **kwargs,
    ) -> tuple[ToolResult, ToolCallRecord]:
        """
        Runs the tool with timeout enforcement and logs the call.
        Returns (result, log_record).
        """
        start = time.time()
        record = ToolCallRecord(
            agent_id=agent_id,
            tool_name=self.name,
            attempt=attempt,
            input_data=kwargs,
        )

        try:
            result = await asyncio.wait_for(
                self._execute(**kwargs),
                timeout=self.timeout_seconds,
            )
        except asyncio.TimeoutError:
            result = ToolResult(
                success=False,
                data=self.TIMEOUT_RESULT,
                error="Timeout exceeded",
                failure_mode="timeout",
            )
        except ValueError as exc:
            result = ToolResult(
                success=False,
                data=self.MALFORMED_RESULT,
                error=str(exc),
                failure_mode="malformed",
            )
        except Exception as exc:
            logger.exception("Tool %s failed: %s", self.name, exc)
            result = ToolResult(
                success=False,
                data={"error": str(exc)},
                error=str(exc),
                failure_mode="unknown",
            )

        elapsed = int((time.time() - start) * 1000)
        result.latency_ms = elapsed
        record.output_data = result.to_dict()
        record.latency_ms = elapsed
        record.error = result.error or None

        logger.info(
            "Tool %s | attempt=%d | latency=%dms | success=%s | failure_mode=%s",
            self.name, attempt, elapsed, result.success, result.failure_mode,
        )
        return result, record
