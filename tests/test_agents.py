"""Phase 4 agent tests — mocked Groq and retrieval (no API keys)."""

from __future__ import annotations

import json
from typing import TypeVar

import numpy as np
import pytest

from agents.citation_verify import verify_citation, verify_section_citations
from agents.conflict import (
    ChunkClaimsOutput,
    ConflictClassification,
    detect_conflicts,
    extract_claims_from_chunk,
)
from agents.context_budget import allocate_budget, apply_budget_to_tasks
from agents.critique import CritiqueLLMOutput, resolve_conflict
from agents.evaluator import EvaluatorLLMOutput, evaluate_sections
from agents.planner import PlannerLLMOutput, PlannerTaskDraft, run_planner
from agents.retrieval import retrieval_query_hash, run_retrieval_with_memory
from agents.synthesis import synthesize_section
from memory.sqlite_store import SQLiteMemoryStore
from pydantic import BaseModel
from schemas.conflict import Claim, ConflictCandidate
from schemas.evaluation import SectionScore
from schemas.report import ReportSection
from schemas.retrieval import EvidenceChunk, RetrievalRequest, RetrievalResult
from schemas.task import Task, TaskDAG, TaskStatus

T = TypeVar("T", bound=BaseModel)


class MockGroqClient:
    """Stand-in for GroqClient — no API key or network required."""

    def __init__(
        self,
        *,
        json_responses: dict[type[BaseModel], BaseModel] | None = None,
        text_responses: dict[str, str] | None = None,
    ) -> None:
        self._json_responses = json_responses or {}
        self._text_responses = text_responses or {}
        self.run_id = "test-run"
        self.agent_name = "mock"

    def complete_json(self, system: str, user: str, schema: type[T], **kwargs) -> T:
        if schema in self._json_responses:
            return self._json_responses[schema]  # type: ignore[return-value]
        raise KeyError(f"No mock JSON for {schema.__name__}")

    def complete_text(self, system: str, user: str, **kwargs) -> str:
        key = user[:80]
        if key in self._text_responses:
            return self._text_responses[key]
        return self._text_responses.get("default", "Synthesized section with [^1] citation.")


def _sample_planner_output(query: str) -> PlannerLLMOutput:
    return PlannerLLMOutput(
        reasoning="Decomposed into parallel and dependent tasks.",
        tasks=[
            PlannerTaskDraft(
                id="t1",
                title="Context limits",
                description="Survey transformer long-context limitations.",
                dependencies=[],
            ),
            PlannerTaskDraft(
                id="t2",
                title="Attention cost",
                description="Analyze quadratic attention bottlenecks.",
                dependencies=[],
            ),
            PlannerTaskDraft(
                id="t3",
                title="Architectures",
                description="Compare sparse and linear attention approaches.",
                dependencies=["t1", "t2"],
            ),
            PlannerTaskDraft(
                id="t4",
                title="Future directions",
                description="Synthesize promising research directions.",
                dependencies=["t3"],
            ),
        ],
    )


def _chunk(**kwargs) -> EvidenceChunk:
    defaults = {
        "task_id": "t1",
        "chunk_id": "c1",
        "text": "Transformer attention scales quadratically with sequence length.",
        "source_url": "https://example.com/paper",
        "source_title": "Example Paper",
        "retrieval_confidence": 8.0,
    }
    defaults.update(kwargs)
    return EvidenceChunk(**defaults)


@pytest.fixture
def memory(tmp_path) -> SQLiteMemoryStore:
    store = SQLiteMemoryStore(db_path=tmp_path / "agents.db")
    store.create_run("run1", "long-context transformers")
    yield store
    store.close()


def test_run_planner_persists_tasks(memory: SQLiteMemoryStore) -> None:
    llm = MockGroqClient(
        json_responses={PlannerLLMOutput: _sample_planner_output("q")}
    )
    out = run_planner("long-context transformers", run_id="run1", memory=memory, llm=llm)
    assert len(out.dag.tasks) == 4
    assert out.dag.get_task("t3").dependencies == ["t1", "t2"]
    stored = memory.get_tasks("run1")
    assert len(stored) == 4
    ready = memory.get_ready_tasks("run1")
    assert {t.id for t in ready} == {"t1", "t2"}


def test_allocate_budget_respects_total() -> None:
    dag = TaskDAG(
        query="q",
        tasks=[
            Task(id="t1", title="A", description="Short.", dependencies=[]),
            Task(
                id="t2",
                title="B",
                description="Longer " * 20 + " theoretical survey overview.",
                dependencies=["t1"],
            ),
        ],
    )
    plan = allocate_budget(dag, total_budget_tokens=8000)
    assert plan.total_budget_tokens == 8000
    assert sum(b.max_tokens for b in plan.task_budgets) <= 8000
    updated = apply_budget_to_tasks(dag, plan)
    assert updated.tasks[0].context_budget_tokens >= 1024


def test_retrieval_cache_skips_second_pipeline(
    memory: SQLiteMemoryStore, monkeypatch
) -> None:
    task = Task(id="t1", title="T", description="D", dependencies=[])
    memory.save_task("run1", task)
    request = RetrievalRequest(task=task, budget_tokens=2048)
    stored = RetrievalResult(
        task_id="t1",
        query_used="T. D",
        chunks=[_chunk()],
    )
    memory.save_retrieval("run1", stored)

    calls: list[int] = []

    def fake_run(*args, **kwargs):
        calls.append(1)
        return stored

    monkeypatch.setattr("agents.retrieval.run_retrieval", fake_run)
    result = run_retrieval_with_memory(request, "run1", memory)
    assert len(result.chunks) == 1
    assert calls == []

    h1 = retrieval_query_hash(request)
    request2 = request.model_copy(
        update={"task": task.model_copy(update={"retry_count": 1})}
    )
    assert retrieval_query_hash(request2) != h1


def test_extract_claims_and_detect_conflict(memory: SQLiteMemoryStore) -> None:
    chunk = _chunk()
    llm = MockGroqClient(
        json_responses={
            ChunkClaimsOutput: ChunkClaimsOutput(
                claims=["Attention is O(n^2) in sequence length."]
            ),
            ConflictClassification: ConflictClassification(
                is_conflict=True,
                similarity_reason="Both discuss attention scaling but disagree on constants.",
            ),
        }
    )
    claims = extract_claims_from_chunk(chunk, run_id="run1", llm=llm)
    assert len(claims) == 1
    assert claims[0].evidence_chunk_id == "c1"

    ca = Claim(
        text="Sparse attention achieves linear memory.",
        source_url="https://a.com",
        source_title="A",
        task_id="t1",
        evidence_chunk_id="c1",
    )
    cb = Claim(
        text="Sparse attention remains quadratic in worst case.",
        source_url="https://b.com",
        source_title="B",
        task_id="t2",
        evidence_chunk_id="c2",
    )

    def fake_encode(texts: list[str], **kwargs) -> np.ndarray:
        dim = 8
        base = np.ones(dim, dtype=np.float32)
        base /= np.linalg.norm(base)
        return np.stack([base + np.float32(i) * 0.01 for i in range(len(texts))])

    candidates = detect_conflicts(
        [ca, cb],
        run_id="run1",
        memory=memory,
        llm=llm,
        encode_fn=fake_encode,
        similarity_threshold=0.5,
    )
    assert len(candidates) == 1
    assert memory.get_unresolved_conflicts("run1")


def test_critique_resolve_conflict() -> None:
    ca = Claim(
        text="Method A is SOTA.",
        source_url="https://a.com",
        source_title="A",
        task_id="t1",
        evidence_chunk_id="c1",
    )
    cb = Claim(
        text="Method B is SOTA.",
        source_url="https://b.com",
        source_title="B",
        task_id="t2",
        evidence_chunk_id="c2",
    )
    candidate = ConflictCandidate(
        claim_a=ca,
        claim_b=cb,
        similarity_reason="Both claim SOTA.",
    )
    llm = MockGroqClient(
        json_responses={
            CritiqueLLMOutput: CritiqueLLMOutput(
                winner="a",
                reasoning="Peer-reviewed venue and benchmarks favor A.",
                criteria_scores={"venue_tier": 2.0, "methodology": 1.5},
                confidence=0.75,
            )
        }
    )
    res = resolve_conflict(candidate, "c0001", run_id="run1", llm=llm)
    assert res.winner == "a"
    assert res.criteria_scores["venue_tier"] == 2.0


def test_synthesize_section(memory: SQLiteMemoryStore) -> None:
    task = Task(id="t1", title="Limits", description="Context limits.", dependencies=[])
    llm = MockGroqClient(
        text_responses={
            "default": "## Limits\n\nQuadratic attention limits context [^1].\n"
        }
    )
    section = synthesize_section(
        task,
        [_chunk()],
        [],
        run_id="run1",
        memory=memory,
        llm=llm,
    )
    assert "Limits" in section.title
    assert "[^1]" in section.markdown_body
    assert section.section_confidence > 0
    assert memory.get_sections("run1")


def test_evaluate_sections(memory: SQLiteMemoryStore) -> None:
    section = ReportSection(
        title="Limits",
        markdown_body="Content with grounding.",
        citations=["https://example.com/paper"],
        section_confidence=0.8,
    )
    tasks = [Task(id="t1", title="Limits", description="Context limits.", dependencies=[])]
    llm = MockGroqClient(
        json_responses={
            EvaluatorLLMOutput: EvaluatorLLMOutput(
                section_scores=[
                    SectionScore(
                        section_id="t1",
                        factual_grounding=8.0,
                        coverage=7.5,
                        coherence=8.0,
                        citation_quality=7.0,
                        overall=7.625,
                        failure_reasons=[],
                    )
                ]
            )
        }
    )
    ev = evaluate_sections(
        "long-context query",
        [section],
        tasks,
        run_id="run1",
        iteration=0,
        threshold=7.5,
        memory=memory,
        llm=llm,
    )
    assert ev.aggregate == pytest.approx(7.625, abs=0.01)
    assert ev.passed is True
    assert memory.get_latest_evaluation("run1") is not None


def test_verify_citation_from_cache(tmp_path) -> None:
    run_id = "verify-run"
    cache_dir = tmp_path / "outputs" / run_id / "cache"
    cache_dir.mkdir(parents=True)
    url = "https://example.com/paper"
    from retrieval.search import normalize_url
    import hashlib

    digest = hashlib.sha256(normalize_url(url).encode()).hexdigest()[:16]
    cache_file = cache_dir / f"{digest}.txt"
    cache_file.write_text(
        f"# url: {url}\n# title: Paper\n\n"
        "Transformer attention scales quadratically with sequence length.",
        encoding="utf-8",
    )

    import retrieval.fetch as fetch_mod

    original = fetch_mod.OUTPUTS_DIR
    fetch_mod.OUTPUTS_DIR = tmp_path / "outputs"
    try:
        check = verify_citation(
            "attention scales quadratically",
            url,
            run_id,
        )
        assert check.verified is True
        assert check.snippet
    finally:
        fetch_mod.OUTPUTS_DIR = original


def test_dag_ready_only_after_deps_complete(memory: SQLiteMemoryStore) -> None:
    llm = MockGroqClient(
        json_responses={PlannerLLMOutput: _sample_planner_output("q")}
    )
    run_planner("q", run_id="run1", memory=memory, llm=llm)
    ready_ids = {t.id for t in memory.get_ready_tasks("run1")}
    assert ready_ids == {"t1", "t2"}
    memory.update_task_status("run1", "t1", TaskStatus.COMPLETED)
    memory.update_task_status("run1", "t2", TaskStatus.COMPLETED)
    ready_ids = {t.id for t in memory.get_ready_tasks("run1")}
    assert "t3" in ready_ids
    assert "t4" not in ready_ids
