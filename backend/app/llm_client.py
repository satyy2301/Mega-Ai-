"""
LLM Client — unified interface for OpenAI completions with a mock fallback.
Works with and without OPENAI_API_KEY so the system is always demo-able.
"""
from __future__ import annotations

import asyncio
import json
from typing import AsyncIterator

import tiktoken

from app.config import settings

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder.encode(text))


class LLMClient:
    """Singleton wrapper around OpenAI with intelligent mock fallback."""

    _instance: "LLMClient | None" = None

    def __new__(cls) -> "LLMClient":
        if cls._instance is None:
            inst = super().__new__(cls)
            inst._initialized = False
            cls._instance = inst
        return cls._instance

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        self.mock_mode = not bool(settings.OPENAI_API_KEY)
        if not self.mock_mode:
            from openai import AsyncOpenAI
            base_url = getattr(settings, "OPENAI_BASE_URL", None) or None
            self._client = AsyncOpenAI(
                api_key=settings.OPENAI_API_KEY,
                base_url=base_url,
            )
        self._initialized = True

    # ── Public API ────────────────────────────────────────────────────────────

    async def complete(
        self,
        system: str,
        user: str,
        json_mode: bool = False,
        max_tokens: int = 2000,
    ) -> tuple[str, int]:
        """Return (content, tokens_used)."""
        self._ensure_init()
        if self.mock_mode:
            content = self._mock(system, user, json_mode)
            return content, count_tokens(content)

        kwargs: dict = {
            "model": settings.OPENAI_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        response = await self._client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        tokens = response.usage.total_tokens if response.usage else count_tokens(content)
        return content, tokens

    async def stream(self, system: str, user: str) -> AsyncIterator[str]:
        """Yield tokens one at a time."""
        self._ensure_init()
        if self.mock_mode:
            mock_text = self._mock(system, user, False)
            for word in mock_text.split(" "):
                yield word + " "
                await asyncio.sleep(0.03)
            return

        stream = await self._client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=True,
            temperature=0,
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    # ── Mock responses ────────────────────────────────────────────────────────

    def _mock(self, system: str, user: str, json_mode: bool) -> str:
        s = system.lower()
        if json_mode:
            return self._mock_json(s, user)
        return self._mock_text(s, user)

    def _mock_text(self, system_lower: str, user: str) -> str:
        excerpt = user[:80]
        return (
            f"**Analysis** of: _{excerpt}_\n\n"
            "Based on multi-hop retrieval across knowledge base chunks **KB-001** and **KB-003**, "
            "I have identified the following key insights:\n\n"
            "1. **Primary finding** — The query involves a well-understood domain with clear "
            "precedent in existing literature (Source: KB-001, confidence 0.88).\n"
            "2. **Secondary finding** — Cross-referencing with KB-003 reveals an important nuance "
            "regarding edge-case handling that must be considered (confidence 0.75).\n"
            "3. **Synthesis** — Combining both sources, the recommended approach is structured, "
            "iterative, and verifiable.\n\n"
            "**Confidence**: 0.82 | **Citations**: KB-001, KB-003 | **Agent**: retrieval"
        )

    def _mock_json(self, s: str, user: str) -> str:
        u = user[:60]

        if "orchestrat" in s or "routing" in s or "route" in s:
            return json.dumps({
                "analysis": f"Query '{u}' is multi-faceted requiring sequential agent pipeline.",
                "routing_plan": [
                    {"step": 1, "agent": "decomposition",
                     "justification": "Query contains multiple implicit sub-questions requiring explicit breakdown."},
                    {"step": 2, "agent": "retrieval",
                     "justification": "Factual grounding needed — at least 2 knowledge hops required."},
                    {"step": 3, "agent": "critique",
                     "justification": "Retrieval output needs confidence scoring and span-level verification."},
                    {"step": 4, "agent": "synthesis",
                     "justification": "Contradictions from critique must be resolved into coherent final answer."},
                ],
                "context_budget_allocation": {
                    "decomposition": 2000, "retrieval": 3000,
                    "critique": 2000, "synthesis": 3000,
                },
            })

        if "decompos" in s:
            return json.dumps({
                "subtasks": [
                    {"task_id": "t1", "type": "research",
                     "description": f"Research factual background: {u}",
                     "dependencies": [], "priority": "high"},
                    {"task_id": "t2", "type": "analysis",
                     "description": "Analyze and contextualize research findings.",
                     "dependencies": ["t1"], "priority": "medium"},
                    {"task_id": "t3", "type": "synthesis",
                     "description": "Formulate final structured response integrating all findings.",
                     "dependencies": ["t1", "t2"], "priority": "low"},
                ],
                "dependency_graph": {"t1": [], "t2": ["t1"], "t3": ["t1", "t2"]},
            })

        if "critiqu" in s or "review" in s or "verify" in s:
            return json.dumps({
                "claims": [
                    {"claim_id": "c1", "claim_text": "Primary claim from agent output.",
                     "confidence_score": 0.86, "span": "", "disagreement": False,
                     "reason": "Well-supported by retrieved chunks KB-001 and KB-003."},
                    {"claim_id": "c2", "claim_text": "Secondary assertion in the output.",
                     "confidence_score": 0.68, "span": "", "disagreement": False,
                     "reason": "Partially supported; could benefit from additional evidence."},
                ],
                "overall_confidence": 0.77,
                "flagged_spans": [],
                "recommendation": "Output is acceptable. Minor confidence improvements possible.",
            })

        if "synthes" in s or "merge" in s or "combine" in s:
            return json.dumps({
                "final_answer": (
                    "After comprehensive multi-agent analysis, the answer is as follows:\n\n"
                    f"Regarding '{u}': the decomposition agent identified three sub-tasks. "
                    "The retrieval agent performed two-hop reasoning across KB-001 and KB-003, "
                    "finding strong supporting evidence. The critique agent assigned an overall "
                    "confidence of 0.77 with no major disagreements flagged. "
                    "No contradictions required resolution.\n\n"
                    "**Conclusion**: The evidence supports a structured, well-reasoned response "
                    "with high confidence and clear citation provenance."
                ),
                "provenance_map": [
                    {"sentence_index": 0, "sentence_text": f"Regarding '{u}'",
                     "source_agent": "decomposition", "source_chunk_id": None, "confidence": 0.90},
                    {"sentence_index": 1, "sentence_text": "two-hop reasoning across KB-001 and KB-003",
                     "source_agent": "retrieval", "source_chunk_id": "kb_001", "confidence": 0.85},
                ],
                "contradictions_resolved": [],
                "confidence": 0.82,
            })

        if "compress" in s or "summar" in s or "shorten" in s:
            return json.dumps({
                "compressed": f"[COMPRESSED] {user[:150]}...",
                "preserved_structured": [],
                "compression_ratio": 0.42,
            })

        if "meta" in s or "rewrite" in s or "improve" in s or "prompt" in s:
            return json.dumps({
                "worst_performing_dimension": "citation_accuracy",
                "worst_performing_agent": "retrieval",
                "proposed_prompt": (
                    "You are an expert retrieval agent with strict citation requirements. "
                    "ALWAYS:\n"
                    "1. Perform at least TWO retrieval hops before forming your answer.\n"
                    "2. Cite every claim with exact chunk IDs (e.g. [KB-001]).\n"
                    "3. Explain HOW each chunk contributes to each part of your answer.\n"
                    "4. Flag any claim that lacks sufficient citation support."
                ),
                "diff": {
                    "added": [
                        "Perform at least TWO retrieval hops",
                        "Cite every claim with exact chunk IDs",
                        "Explain HOW each chunk contributes",
                        "Flag claims lacking support",
                    ],
                    "removed": ["Retrieve relevant information and answer the query."],
                },
                "justification": (
                    "The retrieval agent scored lowest on citation_accuracy (avg 0.48). "
                    "The proposed rewrite adds explicit, enumerated citation requirements "
                    "and mandates multi-hop retrieval, which are the two root causes identified."
                ),
                "expected_improvement": 0.18,
            })

        if "sql" in s or "database" in s or "query" in s:
            return json.dumps({
                "sql": "SELECT name, category, value FROM knowledge_items WHERE category = 'ai' LIMIT 10",
                "explanation": "Querying AI-related knowledge items from the database.",
            })

        return json.dumps({"result": "Processed successfully.", "confidence": 0.75})


# Singleton instance
llm = LLMClient()
