"""
Compression Agent — triggered when an agent's context budget is nearly exhausted.
Lossless for structured data (tool outputs, JSON, citations).
Lossy only for conversational filler.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from app.agents.base import BaseAgent
from app.context.budget_manager import BudgetManager
from app.context.schema import AgentOutput, EventType, SharedContext, StreamEvent
from app.llm_client import llm

logger = logging.getLogger(__name__)

COMPRESSION_SYSTEM = """\
You are a context compression specialist. Your task is to compress natural language
content while preserving all structured data, citations, and key facts.

Rules:
1. NEVER compress or modify: JSON objects, chunk IDs, citation markers [kb_xxx], 
   numbers, proper nouns, or structured tool outputs.
2. Compress: conversational phrases, redundant explanations, filler text.
3. Aim for 40-60% reduction in length while preserving all information.
4. Output the compressed version only — no explanation.

Return ONLY valid JSON:
{
  "compressed": "the compressed content",
  "compression_ratio": 0.5,
  "preserved_structured": ["list of preserved structured elements"]
}
"""


class CompressionAgent(BaseAgent):
    agent_id = "compression"
    max_context_budget = 1500

    def __init__(self, emit: Callable | None = None):
        super().__init__(emit)

    async def execute(self, ctx: SharedContext, budget: BudgetManager) -> SharedContext:
        budget.declare_budget(self.agent_id, self.max_context_budget)
        start = time.time()

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_START,
            agent_id=self.agent_id,
            data={"reason": "context_budget_near_exhausted"},
            context_budget_remaining=budget.get_usage_report(),
        ))

        # Compress each agent's conversational output (not structured data)
        compressed_count = 0
        for agent_id, output in ctx.agent_outputs.items():
            if len(output.content) < 200:
                continue  # Nothing to compress

            comp_json, _ = await llm.complete(
                system=COMPRESSION_SYSTEM,
                user=f"Content to compress:\n{output.content[:2000]}",
                json_mode=True,
                max_tokens=600,
            )
            budget.consume(self.agent_id, comp_json)

            try:
                data = json.loads(comp_json)
                compressed = data.get("compressed", "")
                if compressed and len(compressed) < len(output.content):
                    # Only replace if actually shorter
                    ctx.agent_outputs[agent_id] = AgentOutput(
                        agent_id=output.agent_id,
                        content=compressed,
                        structured_data=output.structured_data,  # Preserve structured data losslessly
                        token_count=output.token_count,
                        latency_ms=output.latency_ms,
                    )
                    compressed_count += 1
                    logger.info(
                        "Compressed %s output: %d → %d chars (ratio=%.2f)",
                        agent_id, len(output.content), len(compressed),
                        data.get("compression_ratio", 0)
                    )
            except json.JSONDecodeError:
                pass

        latency_ms = int((time.time() - start) * 1000)

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_END,
            agent_id=self.agent_id,
            data={
                "agents_compressed": compressed_count,
                "latency_ms": latency_ms,
            },
            context_budget_remaining=budget.get_usage_report(),
        ))

        return ctx
