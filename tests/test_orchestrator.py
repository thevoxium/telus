"""Tests for orchestrator replanning and termination (Phase 5)."""

from __future__ import annotations

import pytest

from agents.orchestrator import (
    apply_replan_actions,
    decide_replan_actions_with_retrieval,
    route_after_replan,
    should_terminate,
)
from memory.sqlite_store import SQLiteMemoryStore
from schemas.evaluation import ReplanAction, RunEvaluation, SectionScore
from schemas.task import Task, TaskStatus


def _evaluation(**kwargs) -> RunEvaluation:
    fg = kwargs.get("factual_grounding", 8.0)
    cov = kwargs.get("coverage", 8.0)
    coh = kwargs.get("coherence", 8.0)
    cit = kwargs.get("citation_quality", 8.0)
    overall = kwargs.get("overall", (fg + cov + coh + cit) / 4)
    score = SectionScore(
        section_id="t1",
        factual_grounding=fg,
        coverage=cov,
        coherence=coh,
        citation_quality=cit,
        overall=overall,
        failure_reasons=[],
    )
    aggregate = kwargs.get("aggregate", score.overall)
    return RunEvaluation(
        section_scores=[score],
        aggregate=aggregate,
        passed=kwargs.get("passed", aggregate >= 7.5),
    )


def test_low_coverage_triggers_retrieve_more():
    tasks = [
        Task(
            id="t1",
            title="Section A",
            description="desc",
            status=TaskStatus.COMPLETED,
        )
    ]
    evaluation = _evaluation(
        coverage=5.0,
        factual_grounding=5.0,
        coherence=5.0,
        citation_quality=5.0,
        passed=False,
    )
    actions = decide_replan_actions_with_retrieval(evaluation, tasks, {})
    assert any(a.action == "retrieve_more" for a in actions)
    assert actions[0].target_task_ids == ["t1"]


def test_low_citation_quality_triggers_regenerate_synthesis():
    tasks = [
        Task(
            id="t1",
            title="Section A",
            description="desc",
            status=TaskStatus.COMPLETED,
        )
    ]
    evaluation = _evaluation(
        citation_quality=5.0,
        factual_grounding=8.0,
        coverage=8.0,
        coherence=8.0,
        passed=False,
    )
    actions = decide_replan_actions_with_retrieval(evaluation, tasks, {})
    assert any(a.action == "regenerate_synthesis" for a in actions)


def test_low_retrieval_confidence_triggers_rewrite_query():
    tasks = [
        Task(
            id="t1",
            title="Section A",
            description="desc",
            status=TaskStatus.COMPLETED,
        )
    ]
    evaluation = _evaluation(
        factual_grounding=6.0,
        coverage=6.0,
        coherence=6.0,
        citation_quality=6.0,
        passed=False,
    )
    actions = decide_replan_actions_with_retrieval(
        evaluation, tasks, {"t1": 5.0}
    )
    assert any(a.action == "rewrite_query" for a in actions)


def test_retry_budget_marks_task_failed(tmp_path):
    store = SQLiteMemoryStore(tmp_path / "aria.db")
    store.create_run("r1", "q")
    task = Task(
        id="t1",
        title="T",
        description="d",
        status=TaskStatus.COMPLETED,
        retry_count=3,
    )
    store.save_task("r1", task)
    actions = [
        ReplanAction(
            action="retrieve_more",
            target_task_ids=["t1"],
            rationale="retry",
        )
    ]
    updated = apply_replan_actions(store, "r1", actions, [task])
    assert updated[0].status == TaskStatus.FAILED
    store.close()


def test_should_terminate_on_pass():
    evaluation = _evaluation(passed=True, aggregate=8.0)
    terminated, reason = should_terminate(evaluation, 0, [])
    assert terminated
    assert reason == "quality_threshold_met"


def test_route_after_replan_execute():
    actions = [
        ReplanAction(action="retrieve_more", target_task_ids=["t1"], rationale="x")
    ]
    assert route_after_replan(terminated=False, replan_actions=actions) == (
        "execute_ready_tasks"
    )


def test_route_finalize_when_terminated():
    assert route_after_replan(terminated=True, replan_actions=[]) == "finalize"
