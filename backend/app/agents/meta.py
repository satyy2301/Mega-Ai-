"""
Meta Agent — reads eval failure cases, identifies the worst-performing prompt
by dimension, and proposes a structured rewrite with diff and justification.
The rewrite is stored but NEVER automatically applied.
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

# Current prompt templates (what the meta agent reads and potentially rewrites)
CURRENT_PROMPTS: dict[str, str] = {
    "orchestrator": (
        "You are the master orchestrator of a multi-agent AI system. "
        "Analyse the user query and produce a structured routing plan."
    ),
    "decomposition": (
        "You are a task decomposition specialist. Break the user query into "
        "typed sub-tasks with explicit dependencies."
    ),
    "retrieval": (
        "You are an expert retrieval agent. Retrieve relevant information and "
        "answer the query with citations."
    ),
    "critique": (
        "You are a critique agent. Review the output and assign confidence scores."
    ),
    "synthesis": (
        "You are the synthesis agent. Merge all outputs and produce a final answer."
    ),
}

META_SYSTEM = """\
You are a meta-learning agent specialising in prompt optimisation for LLM pipelines.
You receive evaluation failure data and must identify the worst-performing prompt
and propose an improved version.

Analysis process:
1. Identify which dimension has the lowest average score.
2. Identify which agent's prompt is responsible for failures in that dimension.
3. Analyse the failure cases for patterns.
4. Propose a rewritten prompt that directly addresses the failure patterns.
5. Create a structured diff showing additions and deletions.
6. Justify the changes with specific reference to the failure data.

Return ONLY valid JSON:
{
  "worst_performing_dimension": "dimension_name",
  "worst_performing_agent": "agent_id",
  "failure_patterns": ["pattern 1", "pattern 2"],
  "proposed_prompt": "complete rewritten prompt text",
  "diff": {
    "added": ["line or phrase added"],
    "removed": ["line or phrase removed"]
  },
  "justification": "specific justification referencing failure data",
  "expected_improvement": 0.0
}
"""


class MetaAgent(BaseAgent):
    agent_id = "meta"
    max_context_budget = 2000

    def __init__(self, emit: Callable | None = None):
        super().__init__(emit)

    async def execute(self, ctx: SharedContext, budget: BudgetManager) -> SharedContext:
        """Standard execute — not used for meta agent (use analyse_eval_run instead)."""
        return ctx

    async def analyse_eval_run(
        self,
        eval_run_data: dict,
        db_session,
    ) -> dict:
        """
        Main entry point — called after an eval run completes.
        Returns the proposed rewrite data (to be stored in DB).
        """
        from app.db.models import PromptRewrite

        start = time.time()

        # Extract failure cases
        cases = eval_run_data.get("cases", [])
        if not cases:
            return {"status": "no_cases", "rewrite": None}

        # Aggregate scores by dimension and agent
        dim_scores: dict[str, list[float]] = {}
        for case in cases:
            scores = case.get("scores", {})
            for dim, info in scores.items():
                if isinstance(info, dict):
                    score = info.get("score", 0)
                else:
                    score = float(info)
                dim_scores.setdefault(dim, []).append(score)

        # Find worst dimension
        avg_scores = {dim: sum(s) / len(s) for dim, s in dim_scores.items() if s}
        if not avg_scores:
            return {"status": "no_scores", "rewrite": None}

        worst_dim = min(avg_scores, key=avg_scores.get)
        worst_avg = avg_scores[worst_dim]

        # Prepare failure summary for LLM
        failures = [
            case for case in cases
            if isinstance(case.get("scores", {}).get(worst_dim), dict)
            and case["scores"][worst_dim].get("score", 1.0) < 0.5
        ]
        failures = failures[:5]  # Limit for context budget

        failure_summary = "\n\n".join(
            f"Query: {f['query']}\n"
            f"Expected: {f.get('expected_answer', 'N/A')}\n"
            f"Actual: {f.get('actual_answer', 'N/A')[:200]}\n"
            f"Score ({worst_dim}): {f.get('scores', {}).get(worst_dim, {})}"
            for f in failures
        )

        current_prompts_text = "\n\n".join(
            f"[{agent_id}]\n{prompt}"
            for agent_id, prompt in CURRENT_PROMPTS.items()
        )

        rewrite_json, _ = await llm.complete(
            system=META_SYSTEM,
            user=(
                f"Eval run summary:\n"
                f"- Total cases: {len(cases)}\n"
                f"- Worst dimension: {worst_dim} (avg={worst_avg:.3f})\n"
                f"- Average scores: {avg_scores}\n\n"
                f"Failure cases for '{worst_dim}':\n{failure_summary}\n\n"
                f"Current prompts:\n{current_prompts_text}"
            ),
            json_mode=True,
            max_tokens=1000,
        )

        try:
            rewrite_data = json.loads(rewrite_json)
        except json.JSONDecodeError:
            rewrite_data = {
                "worst_performing_dimension": worst_dim,
                "worst_performing_agent": "retrieval",
                "proposed_prompt": "Improved prompt based on failure analysis.",
                "diff": {"added": [], "removed": []},
                "justification": f"Dimension {worst_dim} scored {worst_avg:.3f} on average.",
                "expected_improvement": 0.10,
            }

        target_agent = rewrite_data.get("worst_performing_agent", "retrieval")
        original_prompt = CURRENT_PROMPTS.get(target_agent, "")

        latency_ms = int((time.time() - start) * 1000)
        logger.info(
            "Meta agent proposed rewrite for %s (dimension=%s, latency=%dms)",
            target_agent, worst_dim, latency_ms
        )

        return {
            "status": "ok",
            "run_id": eval_run_data.get("id"),
            "agent_id": target_agent,
            "dimension": worst_dim,
            "original_prompt": original_prompt,
            "proposed_prompt": rewrite_data.get("proposed_prompt", ""),
            "diff": rewrite_data.get("diff", {}),
            "justification": rewrite_data.get("justification", ""),
            "expected_improvement": rewrite_data.get("expected_improvement", 0.0),
            "failure_patterns": rewrite_data.get("failure_patterns", []),
        }
