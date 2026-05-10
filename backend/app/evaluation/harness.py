"""
Evaluation Harness — runs 15 test cases through the full pipeline.
Stores all results (prompts, tool calls, scores, timestamps) in the database.
Every run is fully reproducible and diff-able.
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents import AGENT_REGISTRY, OrchestratorAgent
from app.agents.meta import MetaAgent
from app.context.budget_manager import BudgetManager
from app.context.schema import SharedContext
from app.db.models import EvalCase, EvalRun, PromptRewrite
from app.evaluation.scorer import compute_overall_score, score_case
from app.evaluation.test_cases import TEST_CASES

logger = logging.getLogger(__name__)


async def run_eval(
    db: AsyncSession,
    case_ids: list[str] | None = None,
    run_id: str | None = None,
) -> dict:
    """
    Run the full evaluation pipeline.
    If case_ids is provided, only run those cases (for targeted re-eval).
    Returns the eval run summary dict.
    """
    cases_to_run = TEST_CASES
    if case_ids:
        cases_to_run = [c for c in TEST_CASES if c["id"] in case_ids]

    run_id = run_id or str(uuid.uuid4())
    eval_run = EvalRun(
        id=run_id,
        total_cases=len(cases_to_run),
        run_metadata={"triggered_at": datetime.utcnow().isoformat()},
    )
    db.add(eval_run)
    await db.commit()

    results: list[dict] = []
    start_total = time.time()

    for tc in cases_to_run:
        logger.info("Evaluating test case %s (%s)…", tc["id"], tc["category"])
        case_result = await _run_single_case(tc, run_id, db)
        results.append(case_result)

    # Aggregate scores
    all_scores = [r["scores"] for r in results]
    dims = ["answer_correctness", "citation_accuracy", "contradiction_resolution",
            "tool_selection_efficiency", "context_budget_compliance", "critique_agreement_rate"]

    scores_by_dimension = {}
    for dim in dims:
        dim_scores = [s.get(dim, {}).get("score", 0) for s in all_scores]
        scores_by_dimension[dim] = round(sum(dim_scores) / len(dim_scores), 4) if dim_scores else 0.0

    scores_by_category: dict[str, dict] = {}
    for cat in ["straightforward", "ambiguous", "adversarial"]:
        cat_results = [r for r in results if r["category"] == cat]
        if cat_results:
            cat_avg = sum(r["overall_score"] for r in cat_results) / len(cat_results)
            scores_by_category[cat] = {"count": len(cat_results), "avg_score": round(cat_avg, 4)}

    overall = sum(r["overall_score"] for r in results) / len(results) if results else 0.0
    passed = sum(1 for r in results if r["overall_score"] >= 0.5)

    # Update eval run record
    eval_run.total_cases = len(results)
    eval_run.passed_cases = passed
    eval_run.overall_score = round(overall, 4)
    eval_run.scores_by_category = scores_by_category
    eval_run.scores_by_dimension = scores_by_dimension
    await db.commit()

    # Run meta agent to propose prompt rewrite
    run_data = {
        "id": run_id,
        "cases": results,
        "scores_by_dimension": scores_by_dimension,
    }
    meta = MetaAgent()
    rewrite_data = await meta.analyse_eval_run(run_data, db)

    if rewrite_data.get("status") == "ok":
        rewrite = PromptRewrite(
            id=str(uuid.uuid4()),
            run_id=run_id,
            agent_id=rewrite_data["agent_id"],
            dimension=rewrite_data["dimension"],
            original_prompt=rewrite_data["original_prompt"],
            proposed_prompt=rewrite_data["proposed_prompt"],
            diff=rewrite_data.get("diff"),
            justification=rewrite_data.get("justification"),
            status="pending",
        )
        db.add(rewrite)
        await db.commit()
        rewrite_data["rewrite_id"] = rewrite.id
    else:
        rewrite_data["rewrite_id"] = None

    total_latency = int((time.time() - start_total) * 1000)

    return {
        "id": run_id,
        "total_cases": len(results),
        "passed_cases": passed,
        "overall_score": round(overall, 4),
        "scores_by_category": scores_by_category,
        "scores_by_dimension": scores_by_dimension,
        "cases": results,
        "meta_rewrite": rewrite_data,
        "total_latency_ms": total_latency,
    }


async def _run_single_case(tc: dict, run_id: str, db: AsyncSession) -> dict:
    """Run one test case through the full multi-agent pipeline."""
    job_id = f"eval-{tc['id']}-{uuid.uuid4().hex[:8]}"
    ctx = SharedContext(job_id=job_id, query=tc["query"])
    budget = BudgetManager(ctx)

    orchestrator = OrchestratorAgent()
    orchestrator.register_agents(AGENT_REGISTRY)

    start = time.time()
    prompts_used = {}

    try:
        ctx = await orchestrator.execute(ctx, budget)
    except Exception as exc:
        logger.exception("Eval case %s pipeline error: %s", tc["id"], exc)

    latency_ms = int((time.time() - start) * 1000)

    # Snapshot context for reproducibility
    context_snapshot = {
        "retrieved_chunks": [c.model_dump() for c in ctx.retrieved_chunks],
        "agent_outputs": {
            k: {"content": v.content[:500], "token_count": v.token_count}
            for k, v in ctx.agent_outputs.items()
        },
        "critiques": [c.model_dump() for c in ctx.critiques],
        "contradictions_resolved": ctx.contradictions_resolved,
        "tool_calls": [t.model_dump() for t in ctx.tool_calls],
        "budget_usage": ctx.budget_usage,
        "budget_limits": ctx.budget_limits,
        "policy_violations": [p.model_dump() for p in ctx.policy_violations],
    }

    # Score
    scores = score_case(tc, ctx.final_answer, context_snapshot)
    overall_score = compute_overall_score(scores)

    # Store in DB
    eval_case = EvalCase(
        id=str(uuid.uuid4()),
        run_id=run_id,
        test_case_id=tc["id"],
        category=tc["category"],
        query=tc["query"],
        expected_answer=tc.get("expected_answer"),
        actual_answer=ctx.final_answer,
        scores=scores,
        prompts_used=prompts_used,
        tool_calls_made=[t.model_dump() for t in ctx.tool_calls],
    )
    db.add(eval_case)
    await db.commit()

    return {
        "test_case_id": tc["id"],
        "category": tc["category"],
        "query": tc["query"],
        "expected_answer": tc.get("expected_answer"),
        "actual_answer": ctx.final_answer,
        "scores": scores,
        "overall_score": overall_score,
        "agents_executed": ctx.agents_executed,
        "tool_calls_count": len(ctx.tool_calls),
        "latency_ms": latency_ms,
    }
