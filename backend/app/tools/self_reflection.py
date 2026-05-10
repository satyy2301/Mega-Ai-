"""
Self-Reflection Tool — allows an agent to re-read its own previous outputs
within the session and identify contradictions or inconsistencies.
"""
from __future__ import annotations

from app.context.schema import SharedContext
from app.tools.base import BaseTool, ToolResult


class SelfReflectionTool(BaseTool):
    name = "self_reflection"
    description = (
        "Re-read the agent's own previous outputs within this session and identify "
        "contradictions, gaps, or inconsistencies."
    )
    timeout_seconds = 15

    def __init__(self, ctx: SharedContext):
        self.ctx = ctx

    async def _execute(self, agent_id: str = "", focus: str = "") -> ToolResult:
        if not self.ctx.session_history:
            return ToolResult(
                success=False,
                data=self.EMPTY_RESULT,
                error="No session history to reflect on",
                failure_mode="empty",
            )

        # Gather agent's own outputs
        own_entries = [
            e for e in self.ctx.session_history
            if not agent_id or e.get("agent_id") == agent_id
        ]

        if not own_entries:
            return ToolResult(
                success=False,
                data=self.EMPTY_RESULT,
                error=f"No outputs found for agent '{agent_id}'",
                failure_mode="empty",
            )

        # Compose reflection prompt
        history_text = "\n\n---\n\n".join(
            f"[{e['agent_id']} @ {e['timestamp']}]\n{e['content']}"
            for e in own_entries[-5:]  # last 5 entries to stay within budget
        )

        from app.llm_client import llm

        system = (
            "You are a self-reflection assistant. Review the agent's previous outputs "
            "and identify: (1) factual contradictions between statements, "
            "(2) logical inconsistencies, (3) claims made without sufficient evidence, "
            "(4) gaps in reasoning. "
            "Be specific — cite exact phrases that contradict each other."
        )
        user = (
            f"Agent session history:\n\n{history_text}\n\n"
            f"Focus area: {focus or 'All outputs'}\n\n"
            "Identify any contradictions, inconsistencies, or unsupported claims."
        )

        try:
            reflection, _ = await llm.complete(system=system, user=user, max_tokens=800)
        except Exception as exc:
            reflection = f"[Reflection unavailable: {exc}]"

        # Check for contradictions
        contradiction_keywords = ["contradict", "inconsistent", "conflict", "disagree", "however", "but earlier"]
        has_contradictions = any(kw in reflection.lower() for kw in contradiction_keywords)

        return ToolResult(
            success=True,
            data={
                "agent_id": agent_id,
                "entries_reviewed": len(own_entries),
                "reflection": reflection,
                "contradictions_detected": has_contradictions,
                "focus": focus,
            },
        )
