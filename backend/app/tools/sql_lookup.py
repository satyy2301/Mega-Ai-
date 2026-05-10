"""
SQL Lookup Tool — converts natural language queries to SQL and executes them
against a local SQLite knowledge database.
Failure modes: invalid NL query, SQL execution error, empty result, timeout.
"""
from __future__ import annotations

import asyncio
import json
import sqlite3
import textwrap

from app.tools.base import BaseTool, ToolResult

# ── In-memory SQLite with sample data ────────────────────────────────────────

_DB_SCHEMA = textwrap.dedent("""\
    CREATE TABLE IF NOT EXISTS products (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        price REAL,
        rating REAL,
        in_stock INTEGER DEFAULT 1
    );
    CREATE TABLE IF NOT EXISTS companies (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        industry TEXT NOT NULL,
        founded INTEGER,
        employees INTEGER
    );
    CREATE TABLE IF NOT EXISTS knowledge_items (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        category TEXT NOT NULL,
        value TEXT,
        importance REAL
    );
""")

_SEED_DATA = [
    # Products
    "INSERT OR IGNORE INTO products VALUES (1,'GPT-4','ai_model',NULL,4.8,1);",
    "INSERT OR IGNORE INTO products VALUES (2,'Claude 3','ai_model',NULL,4.7,1);",
    "INSERT OR IGNORE INTO products VALUES (3,'Gemini Pro','ai_model',NULL,4.6,1);",
    "INSERT OR IGNORE INTO products VALUES (4,'LangChain','framework',0.0,4.5,1);",
    "INSERT OR IGNORE INTO products VALUES (5,'FastAPI','framework',0.0,4.9,1);",
    "INSERT OR IGNORE INTO products VALUES (6,'PostgreSQL','database',0.0,4.8,1);",
    "INSERT OR IGNORE INTO products VALUES (7,'Redis','database',0.0,4.7,1);",
    "INSERT OR IGNORE INTO products VALUES (8,'Docker','devops',0.0,4.8,1);",
    # Companies
    "INSERT OR IGNORE INTO companies VALUES (1,'OpenAI','AI',2015,1500);",
    "INSERT OR IGNORE INTO companies VALUES (2,'Anthropic','AI',2021,400);",
    "INSERT OR IGNORE INTO companies VALUES (3,'Google DeepMind','AI',2010,4000);",
    "INSERT OR IGNORE INTO companies VALUES (4,'Meta AI','AI',2013,10000);",
    "INSERT OR IGNORE INTO companies VALUES (5,'Mistral AI','AI',2023,50);",
    # Knowledge items
    "INSERT OR IGNORE INTO knowledge_items VALUES (1,'Transformer','architecture','Self-attention based',0.99);",
    "INSERT OR IGNORE INTO knowledge_items VALUES (2,'RAG','technique','Retrieval-Augmented Generation',0.95);",
    "INSERT OR IGNORE INTO knowledge_items VALUES (3,'RLHF','technique','Reinforcement Learning from Human Feedback',0.92);",
    "INSERT OR IGNORE INTO knowledge_items VALUES (4,'LoRA','technique','Low-Rank Adaptation for fine-tuning',0.88);",
    "INSERT OR IGNORE INTO knowledge_items VALUES (5,'Flash Attention','optimization','IO-aware attention algorithm',0.85);",
]


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.executescript(_DB_SCHEMA)
    for stmt in _SEED_DATA:
        cur.execute(stmt)
    conn.commit()
    return conn


# Module-level persistent in-memory connection
_CONN: sqlite3.Connection | None = None


def get_db_connection() -> sqlite3.Connection:
    global _CONN
    if _CONN is None:
        _CONN = _get_connection()
    return _CONN


# ── Available tables for the LLM ─────────────────────────────────────────────

DB_SCHEMA_DESCRIPTION = textwrap.dedent("""\
    Tables available:
    - products(id, name, category, price, rating, in_stock)
      categories: ai_model, framework, database, devops
    - companies(id, name, industry, founded, employees)
    - knowledge_items(id, name, category, value, importance)
""")


class SQLLookupTool(BaseTool):
    name = "sql_lookup"
    description = (
        "Convert a natural language question to SQL and query a local knowledge database. "
        "Available tables: products, companies, knowledge_items."
    )
    timeout_seconds = 10

    async def _execute(self, natural_language_query: str = "", sql_override: str = "") -> ToolResult:
        if not natural_language_query and not sql_override:
            return ToolResult(
                success=False,
                data=self.MALFORMED_RESULT,
                error="No query provided",
                failure_mode="malformed",
            )

        # Generate SQL from NL
        if sql_override:
            sql = sql_override
        else:
            sql = await self._nl_to_sql(natural_language_query)

        if not sql:
            return ToolResult(
                success=False,
                data=self.EMPTY_RESULT,
                error="Could not generate SQL",
                failure_mode="empty",
            )

        # Execute in thread to avoid blocking event loop
        try:
            rows, columns = await asyncio.get_event_loop().run_in_executor(
                None, self._run_sql, sql
            )
        except Exception as exc:
            return ToolResult(
                success=False,
                data={"error": str(exc), "sql": sql},
                error=str(exc),
                failure_mode="unknown",
            )

        if not rows:
            return ToolResult(
                success=False,
                data={**self.EMPTY_RESULT, "sql": sql, "columns": columns},
                error="Query returned no rows",
                failure_mode="empty",
            )

        return ToolResult(
            success=True,
            data={
                "sql": sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "natural_language_query": natural_language_query,
            },
        )

    async def _nl_to_sql(self, question: str) -> str:
        """Use LLM (or heuristics in mock mode) to convert NL to SQL."""
        from app.llm_client import llm

        system = (
            "You are an expert SQL generator. Given a natural language question and a database schema, "
            "produce a single valid SQLite SELECT statement. Return ONLY the SQL, no explanation.\n\n"
            f"Schema:\n{DB_SCHEMA_DESCRIPTION}"
        )
        try:
            content, _ = await llm.complete(system=system, user=question, json_mode=False, max_tokens=200)
            # Extract just the SQL
            sql = content.strip().strip("```sql").strip("```").strip()
            # Validate it starts with SELECT
            if not sql.upper().startswith("SELECT"):
                sql = self._heuristic_sql(question)
        except Exception:
            sql = self._heuristic_sql(question)
        return sql

    @staticmethod
    def _heuristic_sql(question: str) -> str:
        q = question.lower()
        if "product" in q or "model" in q:
            return "SELECT * FROM products LIMIT 10"
        if "compan" in q or "startup" in q:
            return "SELECT * FROM companies LIMIT 10"
        if "knowledge" in q or "technique" in q or "ai" in q:
            return "SELECT * FROM knowledge_items ORDER BY importance DESC LIMIT 10"
        return "SELECT * FROM products LIMIT 10"

    @staticmethod
    def _run_sql(sql: str) -> tuple[list[dict], list[str]]:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [dict(zip(cols, row)) for row in cur.fetchall()]
        return rows, cols
