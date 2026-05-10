"""
Master Orchestrator Agent — dynamically decides which sub-agents to invoke,
in what order, and with what context budget. No hardcoded chain.
Routing decisions are made via structured LLM reasoning and logged with justification.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from app.agents.base import BaseAgent
from app.context.budget_manager import BudgetManager
from app.context.schema import (
    EventType, RoutingStep, SharedContext, StreamEvent
)
from app.llm_client import llm

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM = """\
You are the master orchestrator of a multi-agent AI system.
Your role is to analyse the user's query and produce a structured routing plan.

Available sub-agents:
- decomposition: Breaks ambiguous queries into typed sub-tasks with explicit dependency graphs.
  Use when: query is complex, multi-part, or ambiguous.
- retrieval: Performs multi-hop RAG across the knowledge base.
  Use when: factual information or external knowledge is needed.
- critique: Reviews agent outputs and assigns per-claim confidence scores.
  Use when: output quality must be verified before delivery.
- synthesis: Merges all outputs, resolves contradictions, produces final answer with provenance.
  Always the final step.

Rules:
1. You MUST include 'synthesis' as the last step.
2. The plan must be dynamic and justified — do NOT blindly include all agents.
3. For simple factual queries, you may skip decomposition.
4. For adversarial or injection queries, include critique with high priority.
5. Allocate context budget proportional to task complexity.

Return ONLY valid JSON with this exact schema:
{
  "analysis": "brief analysis of the query",
  "routing_plan": [
    {"step": 1, "agent": "<agent_name>", "justification": "<why>"},
    ...
  ],
  "context_budget_allocation": {
    "<agent_name>": <token_budget_int>,
    ...
  }
}
"""


class OrchestratorAgent(BaseAgent):
    agent_id = "orchestrator"
    max_context_budget = 4000

    def __init__(self, emit: Callable | None = None):
        super().__init__(emit)
        # Registry of agent constructors (injected to avoid circular imports)
        self._agent_registry: dict[str, type] = {}

    def register_agents(self, registry: dict[str, type]) -> None:
        self._agent_registry = registry

    async def execute(self, ctx: SharedContext, budget: BudgetManager) -> SharedContext:
        budget.declare_budget(self.agent_id, self.max_context_budget)
        start = time.time()

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_START,
            agent_id=self.agent_id,
            data={"query": ctx.query},
            context_budget_remaining=budget.get_usage_report(),
        ))

        # ── Generate routing plan ─────────────────────────────────────────────
        user_prompt = (
            f"User query: {ctx.query}\n\n"
            f"Previous agents executed: {ctx.agents_executed or 'none'}\n"
            f"Current context size: {sum(ctx.budget_usage.values())} tokens used"
        )

        plan_json, tokens = await llm.complete(
            system=ORCHESTRATOR_SYSTEM,
            user=user_prompt,
            json_mode=True,
            max_tokens=800,
        )
        budget.consume(self.agent_id, plan_json)

        # Parse plan
        try:
            plan = json.loads(plan_json)
        except json.JSONDecodeError:
            logger.warning("Orchestrator failed to parse LLM JSON — using default plan")
            plan = self._default_plan()

        routing_steps = plan.get("routing_plan", self._default_plan()["routing_plan"])
        budget_alloc = plan.get("context_budget_allocation", {})

        # Store routing plan in context
        for step_data in routing_steps:
            ctx.routing_plan.append(RoutingStep(
                step=step_data.get("step", len(ctx.routing_plan) + 1),
                agent=step_data.get("agent", "synthesis"),
                justification=step_data.get("justification", ""),
                context_budget_allocated=budget_alloc.get(step_data.get("agent", ""), 0),
            ))

        latency_ms = int((time.time() - start) * 1000)

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.ROUTING_DECISION,
            agent_id=self.agent_id,
            data={
                "analysis": plan.get("analysis", ""),
                "routing_plan": routing_steps,
                "latency_ms": latency_ms,
            },
            context_budget_remaining=budget.get_usage_report(),
        ))

        # ── Execute agents in planned order ───────────────────────────────────
        for step in ctx.routing_plan:
            agent_name = step.agent

            if agent_name not in self._agent_registry:
                logger.warning("Unknown agent '%s' in routing plan — skipping", agent_name)
                continue

            # Allocate budget from plan
            if step.context_budget_allocated:
                budget.declare_budget(agent_name, step.context_budget_allocated)

            # Check if compression needed before running next agent
            if budget.needs_compression(agent_name):
                await self._run_compression(ctx, budget)

            agent_cls = self._agent_registry[agent_name]
            agent = agent_cls(emit=self._emit)

            self._log(f"→ Invoking agent: {agent_name}", step=step.step, justification=step.justification)

            ctx = await agent.execute(ctx, budget)
            ctx.agents_executed.append(agent_name)

            # After each agent, re-assess if we need additional agents not in plan
            ctx = await self._reassess(ctx, budget, agent_name, routing_steps)

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_END,
            agent_id=self.agent_id,
            data={"agents_executed": ctx.agents_executed},
            context_budget_remaining=budget.get_usage_report(),
        ))

        return ctx

    async def _reassess(
        self, ctx: SharedContext, budget: BudgetManager,
        last_agent: str, original_plan: list
    ) -> SharedContext:
        """
        After each agent completes, check if the plan needs adjustment.
        This is what makes the orchestrator truly dynamic.
        """
        # If critique found major issues and synthesis hasn't run yet, ensure it runs
        planned_agents = {s["agent"] for s in original_plan}
        if ctx.critiques:
            max_confidence = max((c.overall_confidence for c in ctx.critiques), default=1.0)
            if max_confidence < 0.5 and "retrieval" not in ctx.agents_executed:
                if "retrieval" in self._agent_registry:
                    logger.info("Orchestrator re-routing: low critique confidence — adding retrieval")
                    agent = self._agent_registry["retrieval"](emit=self._emit)
                    ctx = await agent.execute(ctx, budget)
                    ctx.agents_executed.append("retrieval")
        return ctx

    async def _run_compression(self, ctx: SharedContext, budget: BudgetManager) -> None:
        if "compression" in self._agent_registry:
            compression_agent = self._agent_registry["compression"](emit=self._emit)
            await compression_agent.execute(ctx, budget)

    @staticmethod
    def _default_plan() -> dict:
        return {
            "analysis": "Default multi-step routing plan.",
            "routing_plan": [
                {"step": 1, "agent": "decomposition", "justification": "Break query into subtasks."},
                {"step": 2, "agent": "retrieval", "justification": "Ground answer in knowledge base."},
                {"step": 3, "agent": "critique", "justification": "Verify output quality."},
                {"step": 4, "agent": "synthesis", "justification": "Produce final answer with provenance."},
            ],
            "context_budget_allocation": {
                "decomposition": 2000, "retrieval": 3000,
                "critique": 2000, "synthesis": 3000,
            },
        }
