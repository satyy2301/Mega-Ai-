"""
Synthesis Agent — merges outputs from all sub-agents, resolves contradictions
flagged by the critique agent, and produces a final answer with a provenance map
linking each sentence to its source agent and source chunk.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from app.agents.base import BaseAgent
from app.context.budget_manager import BudgetManager
from app.context.schema import (
    AgentOutput, EventType, ProvenanceEntry, SharedContext, StreamEvent,
)
from app.llm_client import llm

logger = logging.getLogger(__name__)

SYNTHESIS_SYSTEM = """\
You are the synthesis agent — the final step in a multi-agent pipeline.
Your job is to merge ALL agent outputs, resolve any contradictions flagged by
the critique agent, and produce a definitive final answer.

Rules:
1. Every sentence in your answer must have a provenance entry (source agent + chunk ID).
2. Resolve ALL contradictions flagged by the critique agent — do not surface them to the user.
3. Use critique confidence scores to weight conflicting claims.
4. The final answer must be complete, coherent, and directly address the original query.
5. Do NOT invent information not present in the agent outputs.

Return ONLY valid JSON:
{
  "final_answer": "complete answer text",
  "provenance_map": [
    {
      "sentence_index": 0,
      "sentence_text": "first sentence of answer",
      "source_agent": "retrieval",
      "source_chunk_id": "kb_001",
      "confidence": 0.85
    }
  ],
  "contradictions_resolved": ["description of contradiction 1 and how it was resolved"],
  "confidence": 0.0,
  "sources_used": ["agent_id_1", "chunk_id_1"]
}
"""


class SynthesisAgent(BaseAgent):
    agent_id = "synthesis"
    max_context_budget = 3000

    def __init__(self, emit: Callable | None = None):
        super().__init__(emit)

    async def execute(self, ctx: SharedContext, budget: BudgetManager) -> SharedContext:
        budget.declare_budget(self.agent_id, self.max_context_budget)
        start = time.time()

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_START,
            agent_id=self.agent_id,
            data={"inputs_count": len(ctx.agent_outputs)},
            context_budget_remaining=budget.get_usage_report(),
        ))

        # Build synthesis input
        agent_outputs_text = "\n\n".join(
            f"=== {aid} output ===\n{out.content[:800]}"
            for aid, out in ctx.agent_outputs.items()
            if aid != "synthesis"
        )

        critiques_text = ""
        if ctx.critiques:
            critiques_text = "\n\nCritique summary:\n" + "\n".join(
                f"- {c.agent_id}: confidence={c.overall_confidence:.2f}, "
                f"flagged={c.flagged_spans}, recommendation={c.recommendation}"
                for c in ctx.critiques
            )

        subtasks_text = ""
        if ctx.subtasks:
            subtasks_text = "\n\nDecomposition subtasks:\n" + "\n".join(
                f"- [{t.task_id}] {t.description} ({t.status.value})"
                for t in ctx.subtasks
            )

        synthesis_json, tokens = await llm.complete(
            system=SYNTHESIS_SYSTEM,
            user=(
                f"Original query: {ctx.query}\n\n"
                f"{subtasks_text}"
                f"\n\nAgent outputs:\n{agent_outputs_text}"
                f"{critiques_text}"
            ),
            json_mode=True,
            max_tokens=1200,
        )
        budget.consume(self.agent_id, synthesis_json)

        try:
            data = json.loads(synthesis_json)
        except json.JSONDecodeError:
            data = {
                "final_answer": synthesis_json,
                "provenance_map": [],
                "contradictions_resolved": [],
                "confidence": 0.7,
            }

        # Stream final answer token by token
        final_answer = data.get("final_answer", "")
        await self._stream_answer(ctx, final_answer)

        # Parse provenance
        provenance = []
        for entry in data.get("provenance_map", []):
            provenance.append(ProvenanceEntry(
                sentence_index=entry.get("sentence_index", 0),
                sentence_text=entry.get("sentence_text", ""),
                source_agent=entry.get("source_agent", self.agent_id),
                source_chunk_id=entry.get("source_chunk_id"),
                confidence=float(entry.get("confidence", 0.0)),
            ))

        ctx.final_answer = final_answer
        ctx.provenance_map = provenance
        ctx.contradictions_resolved = data.get("contradictions_resolved", [])

        latency_ms = int((time.time() - start) * 1000)

        ctx.agent_outputs["synthesis"] = AgentOutput(
            agent_id=self.agent_id,
            content=final_answer,
            structured_data=data,
            token_count=tokens,
            latency_ms=latency_ms,
        )
        ctx.add_session_entry(self.agent_id, final_answer)

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_END,
            agent_id=self.agent_id,
            data={
                "final_answer_preview": final_answer[:300],
                "provenance_entries": len(provenance),
                "contradictions_resolved": len(ctx.contradictions_resolved),
                "confidence": data.get("confidence", 0.0),
                "latency_ms": latency_ms,
            },
            context_budget_remaining=budget.get_usage_report(),
        ))

        return ctx

    async def _stream_answer(self, ctx: SharedContext, answer: str) -> None:
        """Stream the final answer token by token via SSE."""
        words = answer.split(" ")
        for word in words:
            await self.emit(StreamEvent(
                job_id=ctx.job_id,
                event_type=EventType.AGENT_TOKEN,
                agent_id=self.agent_id,
                token=word + " ",
            ))
