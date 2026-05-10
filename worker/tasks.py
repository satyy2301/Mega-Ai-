"""
Celery tasks:
  - process_job(job_id, query)       — runs the full multi-agent pipeline
  - run_eval_task(run_id, case_ids)  — runs the evaluation harness
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Optional

from worker.celery_app import celery_app

logger = logging.getLogger(__name__)


def _run_async(coro):
    """Run an async coroutine from a sync Celery task."""
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


# ── Task 1: Run the full multi-agent pipeline ──────────────────────────────────

@celery_app.task(name="worker.tasks.process_job", bind=True, max_retries=1)
def process_job(self, job_id: str, query: str):
    """Execute the full agent pipeline and stream events back via Redis pub/sub."""
    try:
        _run_async(_async_process_job(job_id, query))
    except Exception as exc:
        logger.exception("process_job failed for job_id=%s", job_id)
        _run_async(_mark_job_failed(job_id, str(exc)))
        raise


async def _async_process_job(job_id: str, query: str):
    from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
    from app.config import settings
    from app.db.models import Job
    from app.context.schema import SharedContext
    from app.context.budget_manager import BudgetManager
    from app.agents.orchestrator import OrchestratorAgent
    from app.agents import AGENT_REGISTRY
    from app.streaming.sse import publish_event_sync
    from sqlalchemy import select

    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    async_session = async_sessionmaker(engine, expire_on_commit=False)

    async with async_session() as db:
        # Mark job as running
        result = await db.execute(select(Job).where(Job.id == job_id))
        job = result.scalar_one_or_none()
        if not job:
            logger.error("Job %s not found in DB", job_id)
            return
        job.status = "running"
        await db.commit()

        # Build shared context
        ctx = SharedContext(job_id=job_id, original_query=query)
        budget_manager = BudgetManager()

        # Emit callback for SSE
        def emit(event):
            publish_event_sync(event)

        # Run orchestrator
        orchestrator = OrchestratorAgent(job_id=job_id, emit=emit)
        orchestrator.register_agents(AGENT_REGISTRY)

        from app.context.schema import StreamEvent, EventType
        try:
            ctx = await orchestrator.execute(ctx, budget_manager)

            # Persist results
            job.status = "completed"
            job.final_answer = ctx.final_answer
            job.completed_at = datetime.utcnow()
            job.context_snapshot = _build_snapshot(ctx, budget_manager)
            await db.commit()

            # Emit completion event
            emit(StreamEvent(
                job_id=job_id,
                event_type=EventType.COMPLETE,
                agent_id="system",
                data={"final_answer": ctx.final_answer},
            ))

        except Exception as exc:
            logger.exception("Pipeline error for job_id=%s", job_id)
            job.status = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.utcnow()
            await db.commit()
            emit(StreamEvent(
                job_id=job_id,
                event_type=EventType.ERROR,
                agent_id="system",
                data={"error": str(exc)},
            ))

    await engine.dispose()


def _build_snapshot(ctx, budget_manager) -> dict:
    """Serialize context for storage."""
    try:
        return {
            "retrieved_chunks": [c.dict() for c in ctx.retrieved_chunks],
            "agent_outputs": {k: v.dict() for k, v in ctx.agent_outputs.items()},
            "critiques": [c.dict() for c in ctx.critiques],
            "tool_calls": [t.dict() for t in ctx.tool_calls],
            "policy_violations": [p.dict() for p in ctx.policy_violations],
            "routing_steps": [r.dict() for r in ctx.routing_steps],
            "provenance_map": [p.dict() for p in ctx.provenance_map],
            "subtasks": [s.dict() for s in ctx.subtasks],
            "budget_usage": budget_manager.get_usage_report(),
            "contradictions_resolved": ctx.contradictions_resolved,
        }
    except Exception:
        return {}


async def _mark_job_failed(job_id: str, error: str):
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    from app.config import settings
    from app.db.models import Job
    from sqlalchemy import select

    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    async_session = async_sessionmaker(engine, expire_on_commit=False)
    async with async_session() as db:
        result = await db.execute(select(Job).where(Job.id == job_id))
        job = result.scalar_one_or_none()
        if job:
            job.status = "failed"
            job.error_message = error
            job.completed_at = datetime.utcnow()
            await db.commit()
    await engine.dispose()


# ── Task 2: Run evaluation harness ────────────────────────────────────────────

@celery_app.task(name="worker.tasks.run_eval_task", bind=True, max_retries=0)
def run_eval_task(self, run_id: str, case_ids: Optional[list[str]], rewrite_id: Optional[str] = None):
    """Run the evaluation harness (optionally on a subset of cases)."""
    try:
        _run_async(_async_run_eval(run_id, case_ids, rewrite_id))
    except Exception:
        logger.exception("run_eval_task failed for run_id=%s", run_id)
        raise


async def _async_run_eval(run_id: str, case_ids: Optional[list[str]], rewrite_id: Optional[str]):
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    from app.config import settings
    from app.evaluation.harness import run_eval

    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    async_session = async_sessionmaker(engine, expire_on_commit=False)

    async with async_session() as db:
        await run_eval(db, case_ids=case_ids, run_id=run_id)

    await engine.dispose()
    logger.info("Eval run %s complete (rewrite_id=%s)", run_id, rewrite_id)
