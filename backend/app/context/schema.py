"""
Shared context schema — the single source of truth passed between all agents.
Agents NEVER call each other directly; they read/write this object only.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ── Enumerations ──────────────────────────────────────────────────────────────

class SubTaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"  # waiting for dependencies


class SubTaskType(str, Enum):
    RESEARCH = "research"
    ANALYSIS = "analysis"
    CODE = "code"
    SYNTHESIS = "synthesis"
    VALIDATION = "validation"


class EventType(str, Enum):
    AGENT_START = "agent_start"
    AGENT_TOKEN = "agent_token"
    AGENT_END = "agent_end"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    CONTEXT_UPDATE = "context_update"
    BUDGET_WARNING = "budget_warning"
    POLICY_VIOLATION = "policy_violation"
    ROUTING_DECISION = "routing_decision"
    COMPLETE = "complete"
    ERROR = "error"


# ── Sub-models ────────────────────────────────────────────────────────────────

class SubTask(BaseModel):
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    task_type: SubTaskType
    description: str
    dependencies: list[str] = Field(default_factory=list)
    status: SubTaskStatus = SubTaskStatus.PENDING
    result: Optional[str] = None
    priority: str = "medium"  # high|medium|low


class RetrievedChunk(BaseModel):
    chunk_id: str
    content: str
    source: str
    relevance_score: float
    hop: int = 1  # which retrieval hop produced this chunk
    follow_up_query: Optional[str] = None  # the query used in hop > 1


class ClaimCritique(BaseModel):
    claim_id: str
    claim_text: str
    confidence_score: float  # 0-1
    span: str = ""  # exact text span being flagged
    disagreement: bool = False
    reason: str = ""


class Critique(BaseModel):
    agent_id: str  # which agent's output was critiqued
    claims: list[ClaimCritique] = Field(default_factory=list)
    overall_confidence: float = 0.0
    flagged_spans: list[str] = Field(default_factory=list)
    recommendation: str = ""


class ProvenanceEntry(BaseModel):
    sentence_index: int
    sentence_text: str
    source_agent: str
    source_chunk_id: Optional[str] = None
    confidence: float = 0.0


class AgentOutput(BaseModel):
    agent_id: str
    content: str
    structured_data: dict[str, Any] = Field(default_factory=dict)
    token_count: int = 0
    latency_ms: int = 0
    completed_at: Optional[datetime] = None


class ToolCallRecord(BaseModel):
    call_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    agent_id: str
    tool_name: str
    attempt: int = 1
    input_data: dict[str, Any] = Field(default_factory=dict)
    output_data: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = 0
    accepted: Optional[bool] = None
    rejection_reason: str = ""
    error: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class PolicyViolation(BaseModel):
    agent_id: str
    violation_type: str  # budget_overflow|schema_error|unauthorized_call
    detail: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class RoutingStep(BaseModel):
    step: int
    agent: str
    justification: str
    context_budget_allocated: int = 0


class StreamEvent(BaseModel):
    job_id: str
    event_type: EventType
    agent_id: str = ""
    data: Any = None
    token: str = ""
    context_budget_remaining: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ── Master shared context ─────────────────────────────────────────────────────

class SharedContext(BaseModel):
    job_id: str
    query: str
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Agent outputs — keyed by agent_id
    agent_outputs: dict[str, AgentOutput] = Field(default_factory=dict)

    # Decomposition
    subtasks: list[SubTask] = Field(default_factory=list)
    dependency_graph: dict[str, list[str]] = Field(default_factory=dict)

    # Retrieval
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)

    # Critique
    critiques: list[Critique] = Field(default_factory=list)

    # Synthesis
    final_answer: Optional[str] = None
    provenance_map: list[ProvenanceEntry] = Field(default_factory=list)
    contradictions_resolved: list[str] = Field(default_factory=list)

    # Orchestration trace
    routing_plan: list[RoutingStep] = Field(default_factory=list)
    agents_executed: list[str] = Field(default_factory=list)

    # Tools
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)

    # Budget tracking — keyed by agent_id
    budget_usage: dict[str, int] = Field(default_factory=dict)
    budget_limits: dict[str, int] = Field(default_factory=dict)

    # Violations
    policy_violations: list[PolicyViolation] = Field(default_factory=list)

    # Session history (for self-reflection tool)
    session_history: list[dict[str, Any]] = Field(default_factory=list)

    def add_session_entry(self, agent_id: str, content: str) -> None:
        self.session_history.append({
            "agent_id": agent_id,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
        })
