"""AriaState TypedDict for LangGraph (Phase 5)."""

from __future__ import annotations

from typing import Annotated, TypedDict

from schemas.budget import ContextBudgetPlan
from schemas.conflict import ConflictResolution
from schemas.evaluation import ReplanAction, RunEvaluation
from schemas.report import FinalReport, ReportSection
from schemas.task import Task


def _merge_tasks(
    existing: list[Task] | None, updates: list[Task] | None
) -> list[Task]:
    if not updates:
        return list(existing or [])
    by_id = {t.id: t for t in (existing or [])}
    for task in updates:
        by_id[task.id] = task
    return list(by_id.values())


def _merge_sections(
    existing: list[ReportSection] | None, updates: list[ReportSection] | None
) -> list[ReportSection]:
    if not updates:
        return list(existing or [])
    by_title = {s.title: s for s in (existing or [])}
    for section in updates:
        by_title[section.title] = section
    return list(by_title.values())


def _replace_replan_actions(
    _existing: list[ReplanAction] | None, updates: list[ReplanAction] | None
) -> list[ReplanAction]:
    return list(updates or [])


class AriaState(TypedDict, total=False):
    """LangGraph state for one ARIA research run."""

    run_id: str
    query: str
    iteration: int
    tasks: Annotated[list[Task], _merge_tasks]
    budget_plan: ContextBudgetPlan | None
    replan_actions: Annotated[list[ReplanAction], _replace_replan_actions]
    report_sections: Annotated[list[ReportSection], _merge_sections]
    conflict_resolutions: list[ConflictResolution]
    evaluation: RunEvaluation | None
    terminated: bool
    termination_reason: str
    next_route: str
    final_report: FinalReport | None


def initial_state(run_id: str, query: str) -> AriaState:
    """Empty graph state for a new run."""
    return {
        "run_id": run_id,
        "query": query.strip(),
        "iteration": 0,
        "tasks": [],
        "budget_plan": None,
        "replan_actions": [],
        "report_sections": [],
        "conflict_resolutions": [],
        "evaluation": None,
        "terminated": False,
        "termination_reason": "",
        "next_route": "",
        "final_report": None,
    }
