"""Critique (Phase 4)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from agents.prompts_loader import load_prompt
from llm.groq_client import GroqClient, get_groq_client
from memory.store import MemoryStore
from schemas.conflict import Claim, ConflictCandidate, ConflictResolution


class CritiqueLLMOutput(BaseModel):
    winner: Literal["a", "b", "tie"]
    reasoning: str = Field(..., min_length=1)
    criteria_scores: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(..., ge=0.0, le=1.0)


def resolve_conflict(
    candidate: ConflictCandidate,
    conflict_id: str,
    *,
    run_id: str,
    llm: GroqClient | None = None,
    memory: MemoryStore | None = None,
) -> ConflictResolution:
    """Score and resolve one conflict candidate; optionally persist resolution."""
    from streaming.progress import log

    log(f"Critique resolving {conflict_id} (winner scoring)...")
    client = llm or get_groq_client(run_id=run_id, agent_name="critique")
    system = load_prompt("critique")
    user = _format_conflict_user(candidate)

    llm_out = client.complete_json(system, user, CritiqueLLMOutput)
    resolution = ConflictResolution(
        conflict_id=conflict_id,
        claim_a=candidate.claim_a,
        claim_b=candidate.claim_b,
        winner=llm_out.winner,
        reasoning=llm_out.reasoning,
        criteria_scores=_normalize_criteria_scores(llm_out.criteria_scores),
        confidence=llm_out.confidence,
    )

    if memory is not None:
        memory.save_resolution(run_id, resolution)

    log(f"Critique {conflict_id}: winner={resolution.winner} conf={resolution.confidence:.2f}")
    return resolution


def resolve_all_conflicts(
    candidates: list[ConflictCandidate],
    *,
    run_id: str,
    llm: GroqClient | None = None,
    memory: MemoryStore | None = None,
    id_prefix: str = "c",
) -> list[ConflictResolution]:
    """Resolve each candidate sequentially (rate-limit friendly)."""
    from streaming.progress import log

    log(f"Resolving {len(candidates)} conflict(s) with critique agent...")
    resolutions: list[ConflictResolution] = []
    for idx, candidate in enumerate(candidates, start=1):
        conflict_id = f"{id_prefix}{idx:04d}"
        resolutions.append(
            resolve_conflict(
                candidate,
                conflict_id,
                run_id=run_id,
                llm=llm,
                memory=memory,
            )
        )
    return resolutions


def _normalize_criteria_scores(scores: dict[str, float]) -> dict[str, float]:
    """Clamp A-minus-B deltas to [-10, 10] so minor LLM overshoots do not fail validation."""
    return {k: max(-10.0, min(10.0, float(v))) for k, v in scores.items() if k.strip()}


def _format_conflict_user(candidate: ConflictCandidate) -> str:
    a, b = candidate.claim_a, candidate.claim_b
    return (
        f"Overlap context: {candidate.similarity_reason}\n\n"
        f"Claim A ({a.source_title or a.source_url}):\n{a.text}\n"
        f"Source: {a.source_url}\nTask: {a.task_id}\n\n"
        f"Claim B ({b.source_title or b.source_url}):\n{b.text}\n"
        f"Source: {b.source_url}\nTask: {b.task_id}\n\n"
        "Return winner, criteria_scores (A minus B per criterion), reasoning, confidence."
    )
