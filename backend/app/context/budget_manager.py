"""
Context Budget Manager — tracks token consumption per agent per turn.

Rules
─────
• Each agent declares its max budget before execution.
• Any agent can call `check_remaining(agent_id)` before adding context.
• If assembled context exceeds budget, the compression agent is triggered.
• Agents that overflow are caught and logged as PolicyViolation (not silently truncated).
"""
from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import tiktoken

from app.config import settings
from app.context.schema import PolicyViolation, SharedContext

if TYPE_CHECKING:
    pass

# Default budgets per agent (in tokens)
DEFAULT_BUDGETS: dict[str, int] = {
    "orchestrator": settings.ORCHESTRATOR_BUDGET,
    "decomposition": settings.DECOMPOSITION_BUDGET,
    "retrieval": settings.RETRIEVAL_BUDGET,
    "critique": settings.CRITIQUE_BUDGET,
    "synthesis": settings.SYNTHESIS_BUDGET,
    "compression": settings.COMPRESSION_BUDGET,
    "meta": settings.META_BUDGET,
}

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return token count for a string."""
    return len(_encoder.encode(text))


def hash_content(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class BudgetManager:
    """
    Attached to a SharedContext instance.  Provides per-agent token accounting.
    """

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx
        # Register default budgets
        for agent_id, limit in DEFAULT_BUDGETS.items():
            if agent_id not in ctx.budget_limits:
                ctx.budget_limits[agent_id] = limit
            if agent_id not in ctx.budget_usage:
                ctx.budget_usage[agent_id] = 0

    # ── Public API ────────────────────────────────────────────────────────────

    def declare_budget(self, agent_id: str, max_tokens: int) -> None:
        """Agent declares its context budget before execution."""
        self.ctx.budget_limits[agent_id] = max_tokens
        if agent_id not in self.ctx.budget_usage:
            self.ctx.budget_usage[agent_id] = 0

    def check_remaining(self, agent_id: str) -> int:
        """Returns remaining token budget for the agent."""
        limit = self.ctx.budget_limits.get(agent_id, DEFAULT_BUDGETS.get(agent_id, 2000))
        used = self.ctx.budget_usage.get(agent_id, 0)
        return max(0, limit - used)

    def consume(self, agent_id: str, text: str) -> tuple[int, bool]:
        """
        Record token consumption.
        Returns (tokens_consumed, within_budget).
        Logs a PolicyViolation if the agent overflows.
        """
        tokens = count_tokens(text)
        remaining = self.check_remaining(agent_id)

        if agent_id not in self.ctx.budget_usage:
            self.ctx.budget_usage[agent_id] = 0

        self.ctx.budget_usage[agent_id] += tokens
        within_budget = tokens <= remaining

        if not within_budget:
            violation = PolicyViolation(
                agent_id=agent_id,
                violation_type="budget_overflow",
                detail=(
                    f"Agent '{agent_id}' consumed {tokens} tokens but only "
                    f"{remaining} remained. Total used: {self.ctx.budget_usage[agent_id]}/"
                    f"{self.ctx.budget_limits.get(agent_id, '?')}."
                ),
            )
            self.ctx.policy_violations.append(violation)

        return tokens, within_budget

    def needs_compression(self, agent_id: str) -> bool:
        """True when the agent has less than 15% budget remaining."""
        limit = self.ctx.budget_limits.get(agent_id, DEFAULT_BUDGETS.get(agent_id, 2000))
        remaining = self.check_remaining(agent_id)
        return remaining < limit * 0.15

    def get_usage_report(self) -> dict[str, dict]:
        report = {}
        for agent_id in self.ctx.budget_limits:
            limit = self.ctx.budget_limits[agent_id]
            used = self.ctx.budget_usage.get(agent_id, 0)
            remaining = max(0, limit - used)
            report[agent_id] = {
                "limit": limit,
                "used": used,
                "remaining": remaining,
                "utilization_pct": round(used / limit * 100, 1) if limit else 0,
            }
        return report
