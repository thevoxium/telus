"""Replanning logic tests (Phase 7) mocked evaluator, no API keys."""

from __future__ import annotations

import pytest

from agents.evaluator import EvaluatorLLMOutput, evaluate_sections
from agents.orchestrator import (
    MAX_REPLAN,
    apply_replan_actions,
    decide_replan_actions_with_retrieval,
)
from graph.nodes import GraphRuntime, build_node_functions
from graph.state import initial_state
from memory.sqlite_store import SQLiteMemoryStore
from schemas.evaluation import ReplanAction, RunEvaluation, SectionScore
from schemas.report import ReportSection
from schemas.task import Task, TaskStatus
from tests.test_agents import MockGroqClient


def _section_score(**kwargs) -> SectionScore:
    fg = kwargs.get("factual_grounding", 8.0)
    cov = kwargs.get("coverage", 8.0)
    coh = kwargs.get("coherence", 8.0)
    cit = kwargs.get("citation_quality", 8.0)
    overall = kwargs.get("overall", (fg + cov + coh + cit) / 4)
    return SectionScore(
        section_id=kwargs.get("section_id", "t1"),
        factual_grounding=fg,
        coverage=cov,
        coherence=coh,
        citation_quality=cit,
        overall=overall,
        failure_reasons=kwargs.get("failure_reasons", []),
    )


def _run_evaluation(**kwargs) -> RunEvaluation:
    score = _section_score(**kwargs)
    aggregate = kwargs.get("aggregate", score.overall)
    return RunEvaluation(
        section_scores=[score],
        aggregate=aggregate,
        passed=kwargs.get("passed", aggregate >= 7.5),
    )


def test_mock_evaluator_low_coverage_triggers_retrieve_more() -> None:
    tasks = [
        Task(id="t1", title="Section A", description="desc", status=TaskStatus.COMPLETED)
    ]
    llm = MockGroqClient(
        json_responses={
            EvaluatorLLMOutput: EvaluatorLLMOutput(
                section_scores=[
                    _section_score(
                        coverage=5.0,
                        factual_grounding=5.0,
                        coherence=5.0,
                        citation_quality=5.0,
                        overall=5.0,
                    )
                ]
            )
        }
    )
    section = ReportSection(
        title="Section A",
        markdown_body="Thin evidence.",
        citations=[],
        section_confidence=0.5,
    )
    evaluation = evaluate_sections(
        "query",
        [section],
        tasks,
        run_id="run-replan",
        threshold=7.5,
        llm=llm,
    )
    assert evaluation.passed is False

    actions = decide_replan_actions_with_retrieval(evaluation, tasks, {})
    assert any(a.action == "retrieve_more" for a in actions)
    assert actions[0].target_task_ids == ["t1"]


def test_mock_evaluator_low_citation_quality_triggers_regenerate_synthesis() -> None:
    tasks = [
        Task(id="t1", title="Section A", description="desc", status=TaskStatus.COMPLETED)
    ]
    llm = MockGroqClient(
        json_responses={
            EvaluatorLLMOutput: EvaluatorLLMOutput(
                section_scores=[
                    _section_score(
                        citation_quality=5.0,
                        factual_grounding=8.0,
                        coverage=8.0,
                        coherence=8.0,
                        overall=7.25,
                    )
                ]
            )
        }
    )
    section = ReportSection(
        title="Section A",
        markdown_body="Missing citations.",
        citations=[],
        section_confidence=0.7,
    )
    evaluation = evaluate_sections(
        "query",
        [section],
        tasks,
        run_id="run-cite",
        threshold=7.5,
        llm=llm,
    )
    actions = decide_replan_actions_with_retrieval(evaluation, tasks, {})
    assert any(a.action == "regenerate_synthesis" for a in actions)


def test_retry_budget_marks_task_failed_and_terminates_with_budget_exhausted(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("MAX_REPLAN", "3")
    store = SQLiteMemoryStore(tmp_path / "replan.db")
    store.create_run("run-budget", "q")
    task = Task(
        id="t1",
        title="T",
        description="d",
        status=TaskStatus.COMPLETED,
        retry_count=3,
    )
    store.save_task("run-budget", task)

    actions = [
        ReplanAction(
            action="retrieve_more",
            target_task_ids=["t1"],
            rationale="coverage still low",
        )
    ]
    updated = apply_replan_actions(store, "run-budget", actions, [task])
    assert updated[0].status == TaskStatus.FAILED

    runtime = GraphRuntime(memory=store, skip_llm=True)
    nodes = build_node_functions(runtime)
    decide = nodes["decide_replan"]

    low = _run_evaluation(
        coverage=5.0,
        factual_grounding=5.0,
        coherence=5.0,
        citation_quality=5.0,
        overall=5.0,
        passed=False,
    )
    state = initial_state("run-budget", "q")
    state["iteration"] = MAX_REPLAN - 1
    state["evaluation"] = low
    state["tasks"] = [task]
    state["report_sections"] = [
        ReportSection(
            title="T",
            markdown_body="body",
            citations=[],
            section_confidence=0.5,
        )
    ]

    result = decide(state)
    assert result.get("terminated") is True
    assert result.get("termination_reason") == "budget_exhausted"
    store.close()


def test_replan_node_increments_iteration_until_budget(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("MAX_REPLAN", "3")
    store = SQLiteMemoryStore(tmp_path / "replan-loop.db")
    store.create_run("run-loop", "q")
    task = Task(
        id="t1",
        title="T",
        description="d",
        status=TaskStatus.COMPLETED,
        retry_count=0,
    )
    store.save_task("run-loop", task)

    runtime = GraphRuntime(memory=store, skip_llm=True)
    decide = build_node_functions(runtime)["decide_replan"]

    # Only coverage below threshold so a single retrieve_more action runs per cycle.
    low = _run_evaluation(
        coverage=5.0,
        factual_grounding=8.0,
        coherence=8.0,
        citation_quality=8.0,
        overall=7.25,
        passed=False,
    )
    state = initial_state("run-loop", "q")
    state["tasks"] = [task]
    state["evaluation"] = low
    state["report_sections"] = [
        ReportSection(
            title="T",
            markdown_body="body",
            citations=[],
            section_confidence=0.5,
        )
    ]

    for expected_iter in (1, 2):
        out = decide(state)
        assert out.get("terminated") is False
        assert out.get("iteration") == expected_iter
        state["iteration"] = out["iteration"]
        state["tasks"] = out["tasks"]
        state["replan_actions"] = out.get("replan_actions", [])

    final = decide(state)
    assert final.get("terminated") is True
    assert final.get("termination_reason") == "budget_exhausted"
    store.close()
