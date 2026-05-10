"""
Web Search Tool — stub that returns structured results with source URLs and relevance scores.
Failure modes: timeout, empty (no results), malformed (bad query).
"""
from __future__ import annotations

import hashlib
import random

from app.tools.base import BaseTool, ToolResult

# Pre-defined stub responses keyed by query keywords
_STUB_DB: list[dict] = [
    {
        "url": "https://arxiv.org/abs/1706.03762",
        "title": "Attention Is All You Need",
        "snippet": "The Transformer model architecture based entirely on self-attention mechanisms.",
        "relevance_score": 0.95,
        "keywords": ["transformer", "attention", "llm", "architecture"],
    },
    {
        "url": "https://arxiv.org/abs/2005.11401",
        "title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        "snippet": "RAG combines parametric and non-parametric memory for grounded generation.",
        "relevance_score": 0.92,
        "keywords": ["rag", "retrieval", "augmented", "generation", "knowledge"],
    },
    {
        "url": "https://fastapi.tiangolo.com",
        "title": "FastAPI — Modern, fast web framework for Python",
        "snippet": "FastAPI is a modern, fast (high-performance) web framework for building APIs with Python.",
        "relevance_score": 0.89,
        "keywords": ["fastapi", "python", "api", "web", "async"],
    },
    {
        "url": "https://en.wikipedia.org/wiki/Paris",
        "title": "Paris — Wikipedia",
        "snippet": "Paris is the capital and most populous city of France, situated along the Seine River.",
        "relevance_score": 0.97,
        "keywords": ["paris", "france", "capital", "city"],
    },
    {
        "url": "https://en.wikipedia.org/wiki/Docker_(software)",
        "title": "Docker — containerisation platform",
        "snippet": "Docker is a set of platform-as-a-service products for OS-level virtualisation via containers.",
        "relevance_score": 0.88,
        "keywords": ["docker", "container", "devops", "deployment"],
    },
    {
        "url": "https://redis.io",
        "title": "Redis — in-memory data structure store",
        "snippet": "Redis is an open-source, in-memory data structure store used as a database, cache, and message broker.",
        "relevance_score": 0.90,
        "keywords": ["redis", "cache", "pubsub", "database"],
    },
    {
        "url": "https://en.wikipedia.org/wiki/Special_relativity",
        "title": "Special relativity — Wikipedia",
        "snippet": "Special relativity is a physical theory of measurement of space and time developed by Einstein in 1905.",
        "relevance_score": 0.93,
        "keywords": ["relativity", "einstein", "physics", "gps"],
    },
    {
        "url": "https://en.wikipedia.org/wiki/Binary_search_algorithm",
        "title": "Binary search algorithm — Wikipedia",
        "snippet": "Binary search runs in O(log n) time by halving the search space on each comparison.",
        "relevance_score": 0.94,
        "keywords": ["binary", "search", "algorithm", "complexity", "log n"],
    },
    {
        "url": "https://owasp.org/www-project-top-10-for-large-language-model-applications/",
        "title": "OWASP Top 10 for LLM Applications",
        "snippet": "Prompt injection is the #1 risk for LLM-based applications.",
        "relevance_score": 0.91,
        "keywords": ["prompt", "injection", "security", "llm", "owasp"],
    },
    {
        "url": "https://docs.python.org/3/",
        "title": "Python 3 Documentation",
        "snippet": "Python is a high-level, interpreted, dynamically-typed programming language.",
        "relevance_score": 0.86,
        "keywords": ["python", "programming", "language"],
    },
]


class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web for information and return structured results with URLs and relevance scores."
    timeout_seconds = 5

    # Failure mode: empty results when query is very short
    MIN_QUERY_LENGTH = 3

    async def _execute(self, query: str = "", max_results: int = 5) -> ToolResult:
        if not query or len(query.strip()) < self.MIN_QUERY_LENGTH:
            return ToolResult(
                success=False,
                data=self.MALFORMED_RESULT,
                error="Query too short",
                failure_mode="malformed",
            )

        query_lower = query.lower()
        scored: list[tuple[float, dict]] = []

        for doc in _STUB_DB:
            score = doc["relevance_score"]
            keyword_hits = sum(kw in query_lower for kw in doc["keywords"])
            if keyword_hits > 0:
                score = min(1.0, score + keyword_hits * 0.02)
            # Add small randomisation to simulate real search variance
            deterministic_noise = (int(hashlib.md5(query.encode()).hexdigest(), 16) % 100) / 10000
            scored.append((score + deterministic_noise, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = [
            {
                "rank": i + 1,
                "url": d["url"],
                "title": d["title"],
                "snippet": d["snippet"],
                "relevance_score": round(s, 4),
            }
            for i, (s, d) in enumerate(scored[:max_results])
        ]

        if not results:
            return ToolResult(
                success=False,
                data=self.EMPTY_RESULT,
                error="No results found",
                failure_mode="empty",
            )

        return ToolResult(
            success=True,
            data={"query": query, "results": results, "total_results": len(results)},
        )
