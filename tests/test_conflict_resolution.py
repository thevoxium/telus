"""Conflict resolution tests (Phase 7) structured critique and synthesis ties."""

from __future__ import annotations

import pytest

from agents.critique import CritiqueLLMOutput, resolve_conflict
from agents.synthesis import _format_synthesis_user
from memory.sqlite_store import SQLiteMemoryStore
from schemas.conflict import Claim, ConflictCandidate, ConflictResolution
from schemas.retrieval import EvidenceChunk
from schemas.task import Task
from tests.test_agents import MockGroqClient


def _claim(
    text: str,
    url: str,
    *,
    chunk_id: str = "c1",
    task_id: str = "t1",
) -> Claim:
    return Claim(
        text=text,
        source_url=url,
        source_title="Source",
        task_id=task_id,
        evidence_chunk_id=chunk_id,
    )


def test_critique_returns_structured_winner_with_criteria_scores() -> None:
    """Fixed conflicting claims must yield winner + explicit criteria_scores."""
    claim_a = _claim(
        "Models support 1M token context without quality loss.",
        "https://arxiv.org/paper-a",
        chunk_id="c1",
    )
    claim_b = _claim(
        "Quality degrades sharply beyond 128k tokens in practice.",
        "https://arxiv.org/paper-b",
        chunk_id="c2",
        task_id="t2",
    )
    candidate = ConflictCandidate(
        claim_a=claim_a,
        claim_b=claim_b,
        similarity_reason="Both discuss effective long-context limits.",
    )
    llm = MockGroqClient(
        json_responses={
            CritiqueLLMOutput: CritiqueLLMOutput(
                winner="b",
                reasoning=(
                    "Peer-reviewed benchmark on held-out tasks favors the 128k limit; "
                    "venue tier and reproducibility scores are higher."
                ),
                criteria_scores={
                    "venue_tier": -1.5,
                    "recency": 0.5,
                    "benchmark_quality": -2.0,
                    "reproducibility": -1.0,
                },
                confidence=0.82,
            )
        }
    )
    resolution = resolve_conflict(candidate, "conf0001", run_id="run-conf", llm=llm)

    assert resolution.winner == "b"
    assert resolution.confidence == pytest.approx(0.82)
    assert "venue_tier" in resolution.criteria_scores
    assert resolution.criteria_scores["benchmark_quality"] == -2.0
    assert len(resolution.reasoning) > 20


def test_synthesis_prompt_includes_both_claims_on_tie() -> None:
    """Tie resolutions must surface both viewpoints in the synthesis user prompt."""
    claim_a = _claim("Sparse attention is linear-time.", "https://a.example")
    claim_b = _claim(
        "Sparse attention can be quadratic in worst case.",
        "https://b.example",
        chunk_id="c2",
        task_id="t2",
    )
    tie_resolution = ConflictResolution(
        conflict_id="conf-tie",
        claim_a=claim_a,
        claim_b=claim_b,
        winner="tie",
        reasoning="Evidence quality is comparable; neither claim is clearly stronger.",
        criteria_scores={"venue_tier": 0.0, "methodology": 0.1},
        confidence=0.55,
    )
    task = Task(id="t1", title="Architectures", description="Compare attention variants.")
    chunk = EvidenceChunk(
        task_id="t1",
        chunk_id="c1",
        text="Hybrid sparse-dense models trade off memory and accuracy.",
        source_url="https://a.example",
        source_title="Survey",
        retrieval_confidence=8.0,
    )

    user_prompt = _format_synthesis_user(task, [chunk], [tie_resolution], ["https://a.example"])

    assert "winner=tie" in user_prompt
    assert claim_a.text in user_prompt
    assert claim_b.text in user_prompt
    assert tie_resolution.reasoning in user_prompt


def test_critique_persists_resolution_to_memory(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "critique.db")
    store.create_run("run-cr", "q")
    candidate = ConflictCandidate(
        claim_a=_claim("Claim A says X.", "https://a.com"),
        claim_b=_claim("Claim B says not X.", "https://b.com", chunk_id="c2", task_id="t2"),
        similarity_reason="Direct contradiction on X.",
    )
    llm = MockGroqClient(
        json_responses={
            CritiqueLLMOutput: CritiqueLLMOutput(
                winner="a",
                reasoning="Source A is primary literature with stronger methodology.",
                criteria_scores={"methodology": 1.5},
                confidence=0.7,
            )
        }
    )
    resolve_conflict(candidate, "c0001", run_id="run-cr", llm=llm, memory=store)
    stored = store.get_resolutions("run-cr")
    assert len(stored) == 1
    assert stored[0].winner == "a"
    store.close()
