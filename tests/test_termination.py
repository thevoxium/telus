"""Termination policy tests (Phase 7) budget exhaust and best-effort evaluation."""

from __future__ import annotations

import pytest

from agents.orchestrator import MAX_REPLAN, pick_evaluation, should_terminate
from graph.nodes import GraphRuntime, build_node_functions
from graph.state import initial_state
from memory.sqlite_store import SQLiteMemoryStore
from schemas.evaluation import RunEvaluation, SectionScore
from schemas.report import ReportSection
from schemas.task import Task, TaskStatus


def _evaluation(aggregate: float, *, passed: bool = False) -> RunEvaluation:
    score = SectionScore(
        section_id="t1",
        factual_grounding=aggregate,
        coverage=aggregate,
        coherence=aggregate,
        citation_quality=aggregate,
        overall=aggregate,
        failure_reasons=["adversarial stub"],
    )
    return RunEvaluation(
        section_scores=[score],
        aggregate=aggregate,
        passed=passed,
    )


def test_should_terminate_on_replan_budget() -> None:
    low = _evaluation(5.0)
    terminated, reason = should_terminate(low, MAX_REPLAN, [])
    assert terminated is True
    assert reason == "budget_exhausted"


def test_pick_evaluation_returns_best_prior_on_budget_exhaust(tmp_path) -> None:
    store = SQLiteMemoryStore(tmp_path / "term.db")
    run_id = "run-term"
    store.create_run(run_id, "q")

    ev0 = _evaluation(5.0)
    ev1 = _evaluation(6.5)
    ev2 = _evaluation(5.2)
    store.save_evaluation(run_id, ev0, iteration=0)
    store.save_evaluation(run_id, ev1, iteration=1)
    store.save_evaluation(run_id, ev2, iteration=2)

    current = ev2
    best = pick_evaluation(store, run_id, current)
    assert best is not None
    assert best.aggregate == pytest.approx(6.5)
    store.close()


def test_adversarial_evaluator_stops_at_max_replan_with_best_effort(
    tmp_path, monkeypatch
) -> None:
    """Always-low scores: graph stops at replan budget and keeps best evaluation."""
    monkeypatch.setenv("MAX_REPLAN", "3")
    store = SQLiteMemoryStore(tmp_path / "adv.db")
    run_id = "run-adv"
    store.create_run(run_id, "q")
    task = Task(
        id="t1",
        title="Section",
        description="desc",
        status=TaskStatus.COMPLETED,
    )
    store.save_task(run_id, task)

    store.save_evaluation(run_id, _evaluation(5.0), iteration=0)
    store.save_evaluation(run_id, _evaluation(6.2), iteration=1)

    runtime = GraphRuntime(memory=store, skip_llm=True)
    decide = build_node_functions(runtime)["decide_replan"]

    state = initial_state(run_id, "q")
    state["tasks"] = [task]
    state["iteration"] = MAX_REPLAN - 1
    state["evaluation"] = _evaluation(4.8)
    state["report_sections"] = [
        ReportSection(
            title="Section",
            markdown_body="Weak section.",
            citations=[],
            section_confidence=0.4,
        )
    ]

    out = decide(state)
    assert out.get("terminated") is True
    assert out.get("termination_reason") == "budget_exhausted"
    assert out.get("evaluation") is not None
    assert out["evaluation"].aggregate == pytest.approx(6.2)

    store.save_evaluation(run_id, _evaluation(4.0), iteration=MAX_REPLAN)
    picked = pick_evaluation(store, run_id, _evaluation(4.0))
    assert picked is not None
    assert picked.aggregate == pytest.approx(6.2)
    store.close()
