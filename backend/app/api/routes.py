"""
API Routes — exactly 5 endpoints as specified:
1. POST /api/query          — Submit query, receive SSE stream
2. GET  /api/jobs/{id}/trace — Full execution trace
3. GET  /api/eval/latest    — Latest eval run summary
4. POST /api/eval/rewrites/{id}/review — Approve/reject prompt rewrite
5. POST /api/eval/rerun     — Trigger targeted re-eval on failed cases
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import get_db
from app.db.models import EvalCase, EvalRun, ExecutionLog, Job, PromptRewrite
from app.streaming.sse import event_stream

router = APIRouter(prefix="/api", tags=["mega-ai"])


# ── Request / Response schemas ────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str

    class Config:
        json_schema_extra = {"example": {"query": "What is the capital of France?"}}


class ReviewRequest(BaseModel):
    decision: str  # "approved" | "rejected"
    reviewer_note: str = ""


class RerunRequest(BaseModel):
    failed_case_ids: list[str] | None = None  # None = auto-detect from latest run


# ── Error helpers ─────────────────────────────────────────────────────────────

def api_error(status: int, code: str, message: str, job_id: str | None = None):
    detail = {"error_code": code, "message": message}
    if job_id:
        detail["job_id"] = job_id
    raise HTTPException(status_code=status, detail=detail)


# ── Endpoint 1: Submit query — SSE stream ────────────────────────────────────

@router.post(
    "/query",
    summary="Submit a query and receive a real-time SSE stream of agent activity",
    response_description="Server-Sent Events stream with token-by-token agent output",
)
async def submit_query(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
):
    if not request.query.strip():
        api_error(400, "EMPTY_QUERY", "Query cannot be empty.")

    job_id = str(uuid.uuid4())

    # Create job record
    job = Job(id=job_id, query=request.query, status="pending")
    db.add(job)
    await db.commit()

    # Dispatch Celery task
    from worker.celery_app import celery_app
    celery_app.send_task("worker.tasks.process_job", args=[job_id, request.query])

    # Return SSE stream
    return StreamingResponse(
        event_stream(job_id),
        media_type="text/event-stream",
        headers={
            "X-Job-ID": job_id,
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ── Endpoint 2: Full execution trace ─────────────────────────────────────────

@router.get(
    "/jobs/{job_id}/trace",
    summary="Retrieve the full execution trace for a completed job",
)
async def get_job_trace(
    job_id: str,
    db: AsyncSession = Depends(get_db),
):
    # Fetch job
    result = await db.execute(select(Job).where(Job.id == job_id))
    job = result.scalar_one_or_none()
    if not job:
        api_error(404, "JOB_NOT_FOUND", f"No job found with id '{job_id}'.", job_id)

    # Fetch logs in order
    logs_result = await db.execute(
        select(ExecutionLog)
        .where(ExecutionLog.job_id == job_id)
        .order_by(ExecutionLog.timestamp)
    )
    logs = logs_result.scalars().all()

    # Fetch tool calls
    from app.db.models import ToolCallLog
    tools_result = await db.execute(
        select(ToolCallLog)
        .where(ToolCallLog.job_id == job_id)
        .order_by(ToolCallLog.created_at)
    )
    tool_calls = tools_result.scalars().all()

    return {
        "job_id": job_id,
        "query": job.query,
        "status": job.status,
        "created_at": job.created_at.isoformat() if job.created_at else None,
        "completed_at": job.completed_at.isoformat() if job.completed_at else None,
        "final_answer": job.final_answer,
        "execution_trace": [
            {
                "id": log.id,
                "timestamp": log.timestamp.isoformat(),
                "agent_id": log.agent_id,
                "event_type": log.event_type,
                "input_hash": log.input_hash,
                "output_hash": log.output_hash,
                "latency_ms": log.latency_ms,
                "token_count": log.token_count,
                "data": log.data,
                "policy_violations": log.policy_violations,
            }
            for log in logs
        ],
        "tool_calls": [
            {
                "id": tc.id,
                "agent_id": tc.agent_id,
                "tool_name": tc.tool_name,
                "attempt": tc.attempt,
                "input": tc.input_data,
                "output": tc.output_data,
                "latency_ms": tc.latency_ms,
                "accepted": tc.accepted,
                "rejection_reason": tc.rejection_reason,
                "created_at": tc.created_at.isoformat() if tc.created_at else None,
            }
            for tc in tool_calls
        ],
        "context_snapshot": job.context_snapshot,
    }


# ── Endpoint 3: Latest eval run summary ──────────────────────────────────────

@router.get(
    "/eval/latest",
    summary="Retrieve the latest evaluation run summary broken down by category and dimension",
)
async def get_latest_eval(db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(EvalRun).order_by(desc(EvalRun.created_at)).limit(1)
    )
    run = result.scalar_one_or_none()
    if not run:
        api_error(404, "NO_EVAL_RUN", "No evaluation runs found. Trigger one via POST /api/eval/rerun.")

    # Fetch cases
    cases_result = await db.execute(
        select(EvalCase).where(EvalCase.run_id == run.id).order_by(EvalCase.created_at)
    )
    cases = cases_result.scalars().all()

    # Fetch pending rewrites
    rewrites_result = await db.execute(
        select(PromptRewrite)
        .where(PromptRewrite.run_id == run.id)
        .order_by(desc(PromptRewrite.created_at))
    )
    rewrites = rewrites_result.scalars().all()

    return {
        "run_id": run.id,
        "created_at": run.created_at.isoformat(),
        "total_cases": run.total_cases,
        "passed_cases": run.passed_cases,
        "overall_score": run.overall_score,
        "scores_by_category": run.scores_by_category,
        "scores_by_dimension": run.scores_by_dimension,
        "cases": [
            {
                "test_case_id": c.test_case_id,
                "category": c.category,
                "query": c.query,
                "actual_answer": c.actual_answer[:300] if c.actual_answer else None,
                "scores": c.scores,
            }
            for c in cases
        ],
        "pending_rewrites": [
            {
                "id": r.id,
                "agent_id": r.agent_id,
                "dimension": r.dimension,
                "status": r.status,
                "justification": r.justification,
                "expected_improvement": r.performance_delta,
            }
            for r in rewrites
        ],
    }


# ── Endpoint 4: Approve / reject prompt rewrite ───────────────────────────────

@router.post(
    "/eval/rewrites/{rewrite_id}/review",
    summary="Submit a human approval or rejection for a pending prompt rewrite",
)
async def review_rewrite(
    rewrite_id: str,
    request: ReviewRequest,
    db: AsyncSession = Depends(get_db),
):
    if request.decision not in ("approved", "rejected"):
        api_error(400, "INVALID_DECISION", "Decision must be 'approved' or 'rejected'.")

    result = await db.execute(
        select(PromptRewrite).where(PromptRewrite.id == rewrite_id)
    )
    rewrite = result.scalar_one_or_none()
    if not rewrite:
        api_error(404, "REWRITE_NOT_FOUND", f"No rewrite found with id '{rewrite_id}'.")

    if rewrite.status != "pending":
        api_error(409, "ALREADY_REVIEWED",
                  f"Rewrite '{rewrite_id}' has already been {rewrite.status}.")

    rewrite.status = request.decision
    rewrite.reviewed_at = datetime.utcnow()
    rewrite.reviewer_note = request.reviewer_note
    await db.commit()

    response = {
        "rewrite_id": rewrite_id,
        "decision": request.decision,
        "agent_id": rewrite.agent_id,
        "dimension": rewrite.dimension,
        "reviewed_at": rewrite.reviewed_at.isoformat(),
        "message": f"Rewrite {request.decision}.",
    }

    # If approved, trigger re-eval on previously failed cases
    if request.decision == "approved":
        from worker.celery_app import celery_app
        rerun_job_id = str(uuid.uuid4())
        celery_app.send_task(
            "worker.tasks.run_eval_task",
            args=[rerun_job_id, None],  # None = re-use failed cases from latest run
            kwargs={"rewrite_id": rewrite_id},
        )
        response["rerun_job_id"] = rerun_job_id
        response["message"] += " Re-evaluation triggered automatically."

    return response


# ── Endpoint 5: Trigger targeted re-eval ─────────────────────────────────────

@router.post(
    "/eval/rerun",
    summary="Trigger a targeted re-evaluation on previously failed cases using the latest approved prompts",
)
async def trigger_rerun(
    request: RerunRequest,
    db: AsyncSession = Depends(get_db),
):
    case_ids = request.failed_case_ids

    # Auto-detect failed cases from latest run
    if not case_ids:
        latest_result = await db.execute(
            select(EvalRun).order_by(desc(EvalRun.created_at)).limit(1)
        )
        latest_run = latest_result.scalar_one_or_none()
        if not latest_run:
            api_error(404, "NO_EVAL_RUN", "No previous eval run found.")

        failed_result = await db.execute(
            select(EvalCase)
            .where(EvalCase.run_id == latest_run.id)
        )
        failed_cases = failed_result.scalars().all()
        case_ids = [
            c.test_case_id for c in failed_cases
            if _get_overall_from_scores(c.scores) < 0.5
        ]

    if not case_ids:
        return {"message": "No failed cases found to re-evaluate.", "case_ids": []}

    from worker.celery_app import celery_app
    rerun_id = str(uuid.uuid4())
    celery_app.send_task("worker.tasks.run_eval_task", args=[rerun_id, case_ids])

    return {
        "rerun_id": rerun_id,
        "case_ids": case_ids,
        "message": f"Re-evaluation triggered for {len(case_ids)} cases.",
        "status": "queued",
    }


# ── Bonus: Logs endpoint ──────────────────────────────────────────────────────

@router.get("/logs", summary="Query execution logs")
async def query_logs(
    job_id: str | None = None,
    agent_id: str | None = None,
    event_type: str | None = None,
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
):
    q = select(ExecutionLog).order_by(desc(ExecutionLog.timestamp)).limit(limit)
    if job_id:
        q = q.where(ExecutionLog.job_id == job_id)
    if agent_id:
        q = q.where(ExecutionLog.agent_id == agent_id)
    if event_type:
        q = q.where(ExecutionLog.event_type == event_type)

    result = await db.execute(q)
    logs = result.scalars().all()

    return {
        "count": len(logs),
        "logs": [
            {
                "id": log.id,
                "job_id": log.job_id,
                "timestamp": log.timestamp.isoformat(),
                "agent_id": log.agent_id,
                "event_type": log.event_type,
                "latency_ms": log.latency_ms,
                "token_count": log.token_count,
                "data": log.data,
            }
            for log in logs
        ],
    }


def _get_overall_from_scores(scores: dict | None) -> float:
    if not scores:
        return 0.0
    total = sum(v.get("score", 0) if isinstance(v, dict) else v for v in scores.values())
    return total / len(scores) if scores else 0.0
