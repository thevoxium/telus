"""Phase 1 exit criteria: round-trip JSON for every inter-agent schema."""

from __future__ import annotations

import json
from typing import Type

import pytest
from pydantic import BaseModel, ValidationError

from schemas.budget import ContextBudgetPlan, TaskBudget
from schemas.conflict import Claim, ConflictCandidate, ConflictResolution
from schemas.evaluation import ReplanAction, RunEvaluation, SectionScore
from schemas.report import CitationCheck, FinalReport, ReportSection
from schemas.retrieval import EvidenceChunk, RetrievalRequest, RetrievalResult
from schemas.task import PlannerOutput, Task, TaskDAG, TaskStatus


def round_trip(model: BaseModel, model_type: Type[BaseModel]) -> None:
    payload = model.model_dump(mode="json")
    raw = json.dumps(payload)
    restored = model_type.model_validate_json(raw)
    assert restored == model


def _sample_task(**overrides) -> Task:
    base = dict(
        id="1",
        title="Attention bottlenecks",
        description="Survey quadratic scaling limits in transformers",
        dependencies=[],
        status=TaskStatus.PENDING,
        context_budget_tokens=4096,
        retry_count=0,
    )
    base.update(overrides)
    return Task(**base)


def _sample_claim(suffix: str = "a") -> Claim:
    return Claim(
        text=f"Claim {suffix}: context window degrades past 128k tokens",
        source_url=f"https://example.org/paper-{suffix}",
        source_title=f"Paper {suffix}",
        task_id="1",
        evidence_chunk_id=f"chunk-{suffix}",
    )


class TestTaskSchemas:
    def test_task_round_trip(self):
        round_trip(_sample_task(), Task)

    def test_task_dag_topological_order(self):
        dag = TaskDAG(
            query="long-context reasoning limits",
            tasks=[
                _sample_task(id="1"),
                _sample_task(id="2", title="Memory architectures"),
                _sample_task(id="3", dependencies=["1", "2"], title="Synthesis deps"),
            ],
        )
        assert dag.topological_order() == ["1", "2", "3"]
        round_trip(dag, TaskDAG)

    def test_task_dag_rejects_cycle(self):
        with pytest.raises(ValidationError, match="cycle"):
            TaskDAG(
                query="cycle",
                tasks=[
                    _sample_task(id="1", dependencies=["2"]),
                    _sample_task(id="2", dependencies=["1"]),
                ],
            )

    def test_task_dag_rejects_unknown_dependency(self):
        with pytest.raises(ValidationError, match="unknown dependencies"):
            TaskDAG(
                query="bad dep",
                tasks=[_sample_task(id="1", dependencies=["missing"])],
            )

    def test_ready_task_ids(self):
        dag = TaskDAG(
            query="parallel then merge",
            tasks=[
                _sample_task(id="1"),
                _sample_task(id="2"),
                _sample_task(id="3", dependencies=["1", "2"]),
            ],
        )
        assert set(dag.ready_task_ids()) == {"1", "2"}
        assert dag.ready_task_ids(completed={"1", "2"}) == ["3"]

    def test_planner_output_round_trip(self):
        output = PlannerOutput(
            dag=TaskDAG(query="test", tasks=[_sample_task()]),
            reasoning="Decomposed into independent retrieval tasks before synthesis.",
        )
        round_trip(output, PlannerOutput)


class TestRetrievalSchemas:
    def test_evidence_chunk_round_trip(self):
        chunk = EvidenceChunk(
            task_id="1",
            chunk_id="c1",
            text="Attention is O(n^2) in sequence length.",
            source_url="https://arxiv.org/abs/1706.03762",
            source_title="Attention Is All You Need",
            embedding_score=0.82,
            rerank_score=4.1,
            retrieval_confidence=7.5,
        )
        round_trip(chunk, EvidenceChunk)

    def test_retrieval_result_round_trip(self):
        chunk = EvidenceChunk(
            task_id="1",
            chunk_id="c1",
            text="Evidence text.",
            source_url="https://example.org",
            retrieval_confidence=6.0,
        )
        result = RetrievalResult(
            task_id="1",
            query_used="attention bottlenecks transformers",
            hyde_hypothesis="Transformers face quadratic attention cost...",
            chunks=[chunk],
        )
        round_trip(result, RetrievalResult)

    def test_retrieval_result_rejects_mismatched_chunk_task(self):
        chunk = EvidenceChunk(
            task_id="2",
            chunk_id="c1",
            text="Evidence.",
            source_url="https://example.org",
        )
        with pytest.raises(ValidationError, match="does not match"):
            RetrievalResult(task_id="1", query_used="q", chunks=[chunk])

    def test_retrieval_request_round_trip(self):
        req = RetrievalRequest(
            task=_sample_task(),
            budget_tokens=8000,
            avoid_urls=["https://already-seen.example"],
        )
        round_trip(req, RetrievalRequest)


class TestConflictSchemas:
    def test_claim_round_trip(self):
        round_trip(_sample_claim(), Claim)

    def test_conflict_candidate_round_trip(self):
        candidate = ConflictCandidate(
            claim_a=_sample_claim("a"),
            claim_b=_sample_claim("b"),
            similarity_reason="Both discuss effective context limits beyond 128k.",
        )
        round_trip(candidate, ConflictCandidate)

    def test_conflict_resolution_round_trip(self):
        resolution = ConflictResolution(
            conflict_id="conf-1",
            claim_a=_sample_claim("a"),
            claim_b=_sample_claim("b"),
            winner="b",
            reasoning="Peer-reviewed benchmark with reproducible methodology.",
            criteria_scores={
                "venue_tier": -5.0,
                "recency": 7.0,
                "methodology": 9.0,
            },
            confidence=0.82,
        )
        round_trip(resolution, ConflictResolution)


class TestEvaluationSchemas:
    def test_section_score_round_trip(self):
        score = SectionScore(
            section_id="sec-1",
            factual_grounding=8.0,
            coverage=7.0,
            coherence=9.0,
            citation_quality=8.0,
            overall=8.0,
            failure_reasons=["minor gap on Mamba comparisons"],
        )
        round_trip(score, SectionScore)

    def test_run_evaluation_round_trip(self):
        section = SectionScore(
            section_id="sec-1",
            factual_grounding=8.0,
            coverage=7.0,
            coherence=9.0,
            citation_quality=8.0,
            overall=8.0,
        )
        evaluation = RunEvaluation(section_scores=[section], aggregate=8.0, passed=True)
        round_trip(evaluation, RunEvaluation)

    def test_replan_action_round_trip(self):
        action = ReplanAction(
            action="retrieve_more",
            target_task_ids=["2"],
            rationale="Coverage below threshold for attention bottleneck section.",
        )
        round_trip(action, ReplanAction)


class TestReportSchemas:
    def test_citation_check_round_trip(self):
        check = CitationCheck(
            claim="Quadratic attention scaling",
            source_url="https://example.org",
            verified=True,
            snippet="attention scales quadratically",
        )
        round_trip(check, CitationCheck)

    def test_report_section_round_trip(self):
        section = ReportSection(
            title="Attention Bottlenecks",
            markdown_body="## Findings\n\nQuadratic cost limits context.[^1]",
            citations=["https://example.org"],
            section_confidence=0.78,
            verified_citations=[
                CitationCheck(
                    claim="Quadratic attention scaling",
                    source_url="https://example.org",
                    verified=True,
                )
            ],
        )
        round_trip(section, ReportSection)

    def test_final_report_round_trip(self):
        section = ReportSection(
            title="Findings",
            markdown_body="Summary body.",
            section_confidence=0.8,
        )
        evaluation = RunEvaluation(
            section_scores=[
                SectionScore(
                    section_id="sec-1",
                    factual_grounding=8.0,
                    coverage=8.0,
                    coherence=8.0,
                    citation_quality=8.0,
                    overall=8.0,
                )
            ],
            aggregate=8.0,
            passed=True,
        )
        report = FinalReport(
            executive_summary="Long-context reasoning remains constrained by attention cost.",
            sections=[section],
            conflict_resolutions=[],
            evaluation=evaluation,
            bibliography=["https://b.example", "https://a.example"],
        )
        round_trip(report, FinalReport)
        assert report.bibliography == ["https://a.example", "https://b.example"]


class TestBudgetSchemas:
    def test_task_budget_round_trip(self):
        budget = TaskBudget(
            task_id="1",
            max_tokens=8000,
            max_urls=5,
            max_chunks=20,
            complexity_score=6.5,
        )
        round_trip(budget, TaskBudget)

    def test_context_budget_plan_round_trip(self):
        plan = ContextBudgetPlan(
            query="long-context limits",
            total_budget_tokens=32000,
            task_budgets=[
                TaskBudget(
                    task_id="1",
                    max_tokens=12000,
                    max_urls=5,
                    max_chunks=15,
                    complexity_score=7.0,
                ),
                TaskBudget(
                    task_id="2",
                    max_tokens=10000,
                    max_urls=4,
                    max_chunks=12,
                    complexity_score=5.5,
                ),
            ],
        )
        round_trip(plan, ContextBudgetPlan)
        assert plan.budget_for("1").max_urls == 5

    def test_context_budget_plan_rejects_over_allocation(self):
        with pytest.raises(ValidationError, match="exceeds"):
            ContextBudgetPlan(
                query="over",
                total_budget_tokens=1000,
                task_budgets=[
                    TaskBudget(
                        task_id="1",
                        max_tokens=800,
                        max_urls=2,
                        max_chunks=5,
                        complexity_score=5.0,
                    ),
                    TaskBudget(
                        task_id="2",
                        max_tokens=800,
                        max_urls=2,
                        max_chunks=5,
                        complexity_score=5.0,
                    ),
                ],
            )
