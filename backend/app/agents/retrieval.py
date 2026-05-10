"""
Retrieval Agent — performs multi-hop reasoning across at least two retrieved
chunks before forming an answer. Cites which chunk contributed to which part.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Callable

from app.agents.base import BaseAgent
from app.config import settings
from app.context.budget_manager import BudgetManager
from app.context.schema import (
    AgentOutput, EventType, RetrievedChunk, SharedContext, StreamEvent,
)
from app.llm_client import llm
from app.tools.web_search import WebSearchTool
from app.tools.code_executor import CodeExecutorTool
from app.tools.sql_lookup import SQLLookupTool

logger = logging.getLogger(__name__)

RETRIEVAL_SYSTEM = """\
You are an expert retrieval and reasoning agent. Your job is to answer questions
using multi-hop retrieval — you MUST retrieve from at least TWO different sources
before forming your answer.

For each hop:
1. Formulate a specific retrieval query based on what you know so far.
2. Analyse the retrieved chunks.
3. Identify what information is still missing.
4. If needed, formulate a follow-up query for the next hop.

Citation rules:
- EVERY claim in your answer must be followed by [chunk_id] e.g. [kb_001].
- Explain HOW each chunk contributes to your answer.
- If a chunk contradicts another, flag it explicitly.

Return ONLY valid JSON:
{
  "answer": "your full answer with inline citations [chunk_id]",
  "follow_up_query": "query for next retrieval hop (null if no more hops needed)",
  "chunks_used": ["chunk_id_1", "chunk_id_2"],
  "citation_map": {
    "claim_text": {"chunk_id": "kb_001", "contribution": "how this chunk supports this claim"}
  },
  "confidence": 0.0
}
"""

HOP_ANALYSIS_SYSTEM = """\
You are a retrieval analyst. Given retrieved chunks and a query,
determine what additional information is needed for a complete answer.
Formulate a precise follow-up query for the next retrieval hop.

Return ONLY valid JSON:
{
  "sufficient": true/false,
  "missing_information": "what is still needed",
  "follow_up_query": "specific query for next hop (null if sufficient)"
}
"""


class RetrievalAgent(BaseAgent):
    agent_id = "retrieval"
    max_context_budget = 3000

    def __init__(self, emit: Callable | None = None):
        super().__init__(emit)
        self._web_tool = WebSearchTool()
        self._sql_tool = SQLLookupTool()
        self._code_tool = CodeExecutorTool()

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

        from app.knowledge.index import rag_index

        all_chunks: list[RetrievedChunk] = []
        current_query = ctx.query
        hop_summaries: list[str] = []

        # ── Multi-hop retrieval ───────────────────────────────────────────────
        for hop in range(1, settings.RAG_MULTI_HOP_ROUNDS + 1):
            if budget.check_remaining(self.agent_id) < 300:
                logger.warning("Retrieval agent budget too low for hop %d", hop)
                break

            # RAG retrieval
            raw_chunks = rag_index.search(current_query, k=settings.RAG_TOP_K)
            hop_chunks = [
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    content=c["content"],
                    source=c["source"],
                    relevance_score=c["relevance_score"],
                    hop=hop,
                    follow_up_query=current_query if hop > 1 else None,
                )
                for c in raw_chunks
            ]
            all_chunks.extend(hop_chunks)

            await self.emit(StreamEvent(
                job_id=ctx.job_id,
                event_type=EventType.CONTEXT_UPDATE,
                agent_id=self.agent_id,
                data={
                    "hop": hop,
                    "query": current_query,
                    "chunks_retrieved": len(hop_chunks),
                    "top_chunk": raw_chunks[0]["chunk_id"] if raw_chunks else None,
                },
                context_budget_remaining=budget.get_usage_report(),
            ))

            # Web search as additional source
            web_result, web_record = await self.call_tool_with_retry(
                self._web_tool, ctx, self.agent_id, query=current_query, max_results=3
            )
            hop_summaries.append(
                f"Hop {hop} [{current_query[:50]}]: Retrieved {len(hop_chunks)} KB chunks"
                + (f" + {len(web_result.data.get('results', []))} web results" if web_result.success else "")
            )
            budget.consume(self.agent_id, "\n".join(c.content[:200] for c in hop_chunks))

            # Decide if more hops needed
            if hop < settings.RAG_MULTI_HOP_ROUNDS:
                chunk_context = "\n\n".join(
                    f"[{c.chunk_id}] {c.content[:300]}" for c in hop_chunks[:3]
                )
                hop_json, _ = await llm.complete(
                    system=HOP_ANALYSIS_SYSTEM,
                    user=f"Query: {current_query}\n\nRetrieved chunks:\n{chunk_context}",
                    json_mode=True,
                    max_tokens=200,
                )
                try:
                    hop_data = json.loads(hop_json)
                    if hop_data.get("sufficient", True):
                        break
                    follow_up = hop_data.get("follow_up_query")
                    if follow_up:
                        current_query = follow_up
                except json.JSONDecodeError:
                    pass  # Continue with original query

        ctx.retrieved_chunks = all_chunks

        # ── Generate answer with citations ────────────────────────────────────
        chunk_context = "\n\n".join(
            f"[{c.chunk_id}] (hop={c.hop}, relevance={c.relevance_score:.3f})\n"
            f"Title: {c.chunk_id}\n{c.content[:500]}"
            for c in all_chunks[:8]
        )

        # Also use SQL lookup for structured data
        sql_result, sql_record = await self.call_tool_with_retry(
            self._sql_tool, ctx, self.agent_id,
            natural_language_query=ctx.query
        )
        sql_context = ""
        if sql_result.success:
            sql_context = f"\nDatabase results:\n{json.dumps(sql_result.data.get('rows', [])[:5], indent=2)}"

        answer_json, answer_tokens = await llm.complete(
            system=RETRIEVAL_SYSTEM,
            user=(
                f"Query: {ctx.query}\n\n"
                f"Retrieval summary:\n" + "\n".join(hop_summaries) + "\n\n"
                f"Retrieved chunks:\n{chunk_context}"
                f"{sql_context}"
            ),
            json_mode=True,
            max_tokens=1000,
        )
        budget.consume(self.agent_id, answer_json)

        try:
            answer_data = json.loads(answer_json)
        except json.JSONDecodeError:
            answer_data = {"answer": answer_json, "confidence": 0.7, "chunks_used": []}

        latency_ms = int((time.time() - start) * 1000)

        ctx.agent_outputs["retrieval"] = AgentOutput(
            agent_id=self.agent_id,
            content=answer_data.get("answer", ""),
            structured_data=answer_data,
            token_count=answer_tokens,
            latency_ms=latency_ms,
        )
        ctx.add_session_entry(self.agent_id, answer_data.get("answer", ""))

        await self.emit(StreamEvent(
            job_id=ctx.job_id,
            event_type=EventType.AGENT_END,
            agent_id=self.agent_id,
            data={
                "answer_preview": answer_data.get("answer", "")[:200],
                "chunks_used": answer_data.get("chunks_used", []),
                "hops": len(hop_summaries),
                "confidence": answer_data.get("confidence", 0.0),
                "latency_ms": latency_ms,
            },
            context_budget_remaining=budget.get_usage_report(),
        ))

        return ctx

    def _accept_tool_result(self, result, attempt: int) -> bool:
        if not result.success:
            return False
        data = result.data or {}
        if result.failure_mode == "empty":
            return False
        return True

    def _modification_kwargs_for_retry(self, kwargs: dict, result, attempt: int) -> dict:
        # Broaden the query on retry
        query = kwargs.get("query", "")
        if query and attempt == 2:
            kwargs["query"] = query.split()[0] if " " in query else query
        return kwargs
