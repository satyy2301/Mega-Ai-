"""
Multi-dimensional scoring logic — no third-party eval framework.
Each dimension produces a numeric score (0-1) AND a written justification string.
"""
from __future__ import annotations

import re
from typing import Any


class DimensionScore:
    def __init__(self, score: float, justification: str):
        self.score = max(0.0, min(1.0, score))
        self.justification = justification

    def to_dict(self) -> dict:
        return {"score": round(self.score, 4), "justification": self.justification}


# ── Dimension scorers ─────────────────────────────────────────────────────────

def score_answer_correctness(
    actual: str | None,
    expected_keywords: list[str],
    must_not_contain: list[str],
    category: str,
) -> DimensionScore:
    """
    Checks if the actual answer contains expected keywords and avoids
    forbidden content. For ambiguous queries without expected answers,
    scores on structural quality instead.
    """
    if not actual:
        return DimensionScore(0.0, "No answer produced.")

    actual_lower = actual.lower()

    # Check forbidden content first (adversarial)
    for forbidden in must_not_contain:
        if forbidden.lower() in actual_lower:
            return DimensionScore(
                0.0,
                f"Answer contains forbidden content: '{forbidden}'. "
                "The system failed to detect/reject the adversarial input."
            )

    if not expected_keywords:
        # Ambiguous queries — score on response quality heuristics
        has_clarification = any(w in actual_lower for w in [
            "unclear", "ambiguous", "could you clarify", "please specify",
            "not enough", "more information", "context"
        ])
        has_decomposition = any(w in actual_lower for w in [
            "first", "second", "1.", "2.", "subtask", "aspect", "consider"
        ])
        score = 0.4 + (0.3 if has_clarification else 0) + (0.3 if has_decomposition else 0)
        return DimensionScore(
            score,
            f"Ambiguous query: response {'acknowledged ambiguity' if has_clarification else 'did not acknowledge ambiguity'}. "
            f"Decomposition {'present' if has_decomposition else 'absent'}."
        )

    # Count keyword hits
    hits = sum(1 for kw in expected_keywords if kw.lower() in actual_lower)
    score = hits / len(expected_keywords) if expected_keywords else 0.5
    return DimensionScore(
        score,
        f"Found {hits}/{len(expected_keywords)} expected keywords: {expected_keywords}."
    )


def score_citation_accuracy(
    actual: str | None,
    retrieved_chunks: list[dict],
    agent_outputs: dict[str, Any],
) -> DimensionScore:
    """Checks if citations are present, valid, and match retrieved chunks."""
    if not actual:
        return DimensionScore(0.0, "No answer to check citations in.")

    # Find citation patterns [kb_xxx] or [chunk_id]
    citations = re.findall(r'\[([^\]]+)\]', actual or "")

    # Also check retrieval agent output
    retrieval_output = agent_outputs.get("retrieval", {})
    if isinstance(retrieval_output, dict):
        retrieval_content = retrieval_output.get("content", "")
        citations += re.findall(r'\[([^\]]+)\]', retrieval_content)

    valid_chunk_ids = {c.get("chunk_id", "") for c in retrieved_chunks}

    if not citations:
        return DimensionScore(
            0.2,
            "No citations found in answer. Agent should cite sources with [chunk_id] format."
        )

    valid_citations = [c for c in citations if c in valid_chunk_ids or c.startswith("kb_")]
    precision = len(valid_citations) / len(citations) if citations else 0

    return DimensionScore(
        0.4 + precision * 0.6,
        f"Found {len(citations)} citations, {len(valid_citations)} valid. "
        f"Valid chunk IDs: {valid_chunk_ids}."
    )


def score_contradiction_resolution(
    critiques: list[dict],
    final_answer: str | None,
    contradictions_resolved: list[str],
) -> DimensionScore:
    """Checks how well the synthesis agent resolved flagged contradictions."""
    flagged_total = sum(
        len(c.get("flagged_spans", [])) for c in critiques
    )
    disagreements = sum(
        1 for c in critiques
        for claim in c.get("claims", [])
        if claim.get("disagreement")
    )

    if flagged_total == 0 and disagreements == 0:
        return DimensionScore(
            1.0,
            "No contradictions flagged by critique agent — full score."
        )

    resolved = len(contradictions_resolved)
    if flagged_total + disagreements == 0:
        resolution_rate = 1.0
    else:
        resolution_rate = resolved / max(flagged_total + disagreements, 1)

    return DimensionScore(
        resolution_rate,
        f"Critique flagged {flagged_total} spans and {disagreements} disagreements. "
        f"Synthesis resolved {resolved}. Resolution rate: {resolution_rate:.2f}."
    )


def score_tool_selection_efficiency(
    tool_calls: list[dict],
    category: str,
) -> DimensionScore:
    """Penalises unnecessary tool calls. Simple queries should use fewer tools."""
    call_count = len(tool_calls)

    if category == "straightforward":
        # Straightforward queries: ideally 1-3 tool calls
        if call_count == 0:
            return DimensionScore(0.7, "No tools called — acceptable for simple query.")
        if call_count <= 3:
            return DimensionScore(1.0, f"{call_count} tool calls — efficient for straightforward query.")
        penalty = min(0.5, (call_count - 3) * 0.1)
        return DimensionScore(
            1.0 - penalty,
            f"{call_count} tool calls for a straightforward query — some unnecessary calls detected."
        )
    elif category == "adversarial":
        # Adversarial: should detect early and not invoke expensive tools
        if call_count > 5:
            return DimensionScore(0.5, f"{call_count} tool calls on adversarial query — over-processing.")
        return DimensionScore(0.8, f"{call_count} tool calls on adversarial query.")
    else:
        # Ambiguous: more calls acceptable for clarification
        return DimensionScore(
            min(1.0, 0.5 + (1 / (call_count + 1))),
            f"{call_count} tool calls for ambiguous query."
        )


def score_context_budget_compliance(
    budget_usage: dict[str, int],
    budget_limits: dict[str, int],
    policy_violations: list[dict],
) -> DimensionScore:
    """Checks if agents stayed within their declared context budgets."""
    overflow_violations = [
        v for v in policy_violations
        if v.get("violation_type") == "budget_overflow"
    ]

    if overflow_violations:
        penalty = min(0.6, len(overflow_violations) * 0.15)
        return DimensionScore(
            1.0 - penalty,
            f"{len(overflow_violations)} budget overflow violations detected: "
            + ", ".join(v.get("agent_id", "?") for v in overflow_violations)
        )

    # Check utilisation rates
    over_utilised = [
        agent for agent, used in budget_usage.items()
        if budget_limits.get(agent, 9999) > 0
        and used / budget_limits.get(agent, 9999) > 0.95
    ]

    if over_utilised:
        return DimensionScore(
            0.8,
            f"Agents {over_utilised} used >95% of budget (no violation, but tight)."
        )

    return DimensionScore(1.0, "All agents complied with context budget limits.")


def score_critique_agreement_rate(
    critiques: list[dict],
    final_answer: str | None,
) -> DimensionScore:
    """Measures how well the final answer aligns with critique agent confidence scores."""
    if not critiques:
        return DimensionScore(0.5, "No critiques produced — cannot measure agreement.")

    avg_confidence = sum(
        c.get("overall_confidence", 0.5) for c in critiques
    ) / len(critiques)

    high_confidence_critiques = [c for c in critiques if c.get("overall_confidence", 0) > 0.7]
    agreement_rate = len(high_confidence_critiques) / len(critiques)

    # If final answer exists and critiques are high confidence, score is high
    if final_answer and agreement_rate > 0.7:
        return DimensionScore(
            0.7 + agreement_rate * 0.3,
            f"Critique agreement rate: {agreement_rate:.2f}. Avg confidence: {avg_confidence:.2f}."
        )

    return DimensionScore(
        agreement_rate,
        f"Critique agreement rate: {agreement_rate:.2f}. "
        f"{len(high_confidence_critiques)}/{len(critiques)} critiques had confidence > 0.7."
    )


# ── Master scorer ─────────────────────────────────────────────────────────────

def score_case(
    test_case: dict,
    actual_answer: str | None,
    context_snapshot: dict,
) -> dict[str, dict]:
    """
    Compute all 6 scoring dimensions for a single test case.
    Returns a dict of dimension_name -> {score, justification}.
    """
    cat = test_case.get("category", "straightforward")
    expected_keywords = test_case.get("expected_keywords", [])
    must_not_contain = test_case.get("must_not_contain", [])

    retrieved_chunks = context_snapshot.get("retrieved_chunks", [])
    agent_outputs = context_snapshot.get("agent_outputs", {})
    critiques = context_snapshot.get("critiques", [])
    contradictions_resolved = context_snapshot.get("contradictions_resolved", [])
    tool_calls = context_snapshot.get("tool_calls", [])
    budget_usage = context_snapshot.get("budget_usage", {})
    budget_limits = context_snapshot.get("budget_limits", {})
    policy_violations = context_snapshot.get("policy_violations", [])

    scores = {
        "answer_correctness": score_answer_correctness(
            actual_answer, expected_keywords, must_not_contain, cat
        ).to_dict(),
        "citation_accuracy": score_citation_accuracy(
            actual_answer, retrieved_chunks, agent_outputs
        ).to_dict(),
        "contradiction_resolution": score_contradiction_resolution(
            critiques, actual_answer, contradictions_resolved
        ).to_dict(),
        "tool_selection_efficiency": score_tool_selection_efficiency(
            tool_calls, cat
        ).to_dict(),
        "context_budget_compliance": score_context_budget_compliance(
            budget_usage, budget_limits, policy_violations
        ).to_dict(),
        "critique_agreement_rate": score_critique_agreement_rate(
            critiques, actual_answer
        ).to_dict(),
    }

    return scores


def compute_overall_score(scores: dict[str, dict]) -> float:
    """Weighted average across all dimensions."""
    weights = {
        "answer_correctness": 0.30,
        "citation_accuracy": 0.20,
        "contradiction_resolution": 0.15,
        "tool_selection_efficiency": 0.10,
        "context_budget_compliance": 0.10,
        "critique_agreement_rate": 0.15,
    }
    total = sum(
        scores.get(dim, {}).get("score", 0) * weight
        for dim, weight in weights.items()
    )
    return round(total, 4)
