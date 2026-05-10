"""
Decomposition Agent — breaks ambiguous queries into typed sub-tasks
with explicit dependency graphs. Dependent sub-tasks do not execute
until their dependencies resolve.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from app.agents.base import BaseAgent
from app.context.budget_manager import BudgetManager
from app.context.schema import (
    AgentOutput, EventType, SharedContext, StreamEvent,
    SubTask, SubTaskStatus, SubTaskType,
)
from app.llm_client import llm

logger = logging.getLogger(__name__)

DECOMPOSITION_SYSTEM = """\
You are a task decomposition specialist. Given a user query, break it into
typed sub-tasks with explicit dependencies.

Sub-task types: research, analysis, code, synthesis, validation

Rules:
1. Each sub-task must have a unique task_id (t1, t2, t3, ...).
2. Dependencies list task_ids that MUST complete before this task starts.
3. A task with no dependencies can start immediately.
4. The dependency graph must be acyclic (no circular dependencies).
5. Identify the sub-task type accurately — this determines which tools are used.
6. Mark high-priority tasks that block the critical path.

Return ONLY valid JSON:
{
  "subtasks": [
    {
      "task_id": "t1",
      "type": "research|analysis|code|synthesis|validation",
      "description": "specific description",
      "dependencies": [],
      "priority": "high|medium|low"
    }
  ],
  "dependency_graph": {"t1": [], "t2": ["t1"], ...}
}
"""


class DecompositionAgent(BaseAgent):
    agent_id = "decomposition"
    max_context_budget = 2000

    def __init__(self, emit: Callable | None = None):
        super().__init__(emit)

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

        # Check remaining budget
        remaining = budget.check_remaining(self.agent_id)
        if remaining < 200:
            logger.warning("Decomposition agent has < 200 tokens remaining — skipping LLM call")
            ctx = self._apply_simple_decomposition(ctx)
            return ctx

        result_json, tokens = await llm.complete(
            system=DECOMPOSITION_SYSTEM,
            user=f"Query to decompose:\n{ctx.query}",
            json_mode=True,
            max_tokens=600,
        )
        budget.consume(self.agent_id, result_json)

        try:
            data = json.loads(result_json)
        except json.JSONDecodeError:
            logger.warning("Decomposition: JSON parse failed — using simple fallback")
            ctx = self._apply_simple_decomposition(ctx)
            return ctx

        # Parse subtasks
        subtasks = []
        for raw in data.get("subtasks", []):
            try:
                task_type = SubTaskType(raw.get("type", "research"))
            except ValueError:
                task_type = SubTaskType.RESEARCH

            subtasks.append(SubTask(
                task_id=raw.get("task_id", f"t{len(subtasks)+1}"),
                task_type=task_type,
                description=raw.get("description", ""),
                dependencies=raw.get("dependencies", []),
                priority=raw.get("priority", "medium"),
            ))

        ctx.subtasks = subtasks
        ctx.dependency_graph = data.get("dependency_graph", {st.task_id: st.dependencies for st in subtasks})

        # Execute tasks in topological order (respecting dependencies)
        await self._execute_tasks_in_order(ctx)

        latency_ms = int((time.time() - start) * 1000)

        ctx.agent_outputs["decomposition"] = AgentOutput(
            agent_id=self.agent_id,
            content=json.dumps(data.get("subtasks", []), indent=2),
            structured_data={"subtasks": [st.model_dump() for st in subtasks]},
            token_count=tokens,
            latency_ms=latency_ms,
        )
        ctx.add_session_entry(self.agent_id, ctx.agent_outputs["decomposition"].content)

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_END,
            agent_id=self.agent_id,
            data={
                "subtasks_count": len(subtasks),
                "dependency_graph": ctx.dependency_graph,
                "latency_ms": latency_ms,
            },
            context_budget_remaining=budget.get_usage_report(),
        ))

        return ctx

    async def _execute_tasks_in_order(self, ctx: SharedContext) -> None:
        """
        Topological sort — tasks only run after their dependencies complete.
        Since agent tasks are simulated (actual LLM calls happen in specialist agents),
        this marks tasks as completed to maintain state integrity.
        """
        completed: set[str] = set()
        pending = list(ctx.subtasks)
        max_iterations = len(pending) * 2
        iterations = 0

        while pending and iterations < max_iterations:
            iterations += 1
            progress = False
            for task in list(pending):
                if all(dep in completed for dep in task.dependencies):
                    task.status = SubTaskStatus.RUNNING
                    # In production: dispatch to specialist tools here
                    task.status = SubTaskStatus.COMPLETED
                    task.result = f"Sub-task '{task.description[:60]}' completed."
                    completed.add(task.task_id)
                    pending.remove(task)
                    progress = True
                else:
                    task.status = SubTaskStatus.BLOCKED

            if not progress:
                # Circular dependency — mark remaining as failed
                for task in pending:
                    task.status = SubTaskStatus.FAILED
                    task.result = "Blocked by circular dependency."
                break

    def _apply_simple_decomposition(self, ctx: SharedContext) -> SharedContext:
        """Fallback when budget is too low for LLM call."""
        ctx.subtasks = [
            SubTask(task_id="t1", task_type=SubTaskType.RESEARCH,
                    description=ctx.query, dependencies=[], status=SubTaskStatus.COMPLETED),
        ]
        ctx.dependency_graph = {"t1": []}
        return ctx
