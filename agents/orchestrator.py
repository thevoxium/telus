"""Orchestrator: replanning policy and pipeline entry (Phase 5)."""

from __future__ import annotations

import os

from agents.report_builder import (
    build_final_report,
    write_run_outputs,
)
from memory.models import RunStatus
from memory.store import MemoryStore
from schemas.evaluation import ReplanAction, RunEvaluation
from schemas.report import FinalReport, ReportSection
from schemas.task import Task, TaskStatus
from streaming.emitter import StreamEmitter

# Re-exported for graph nodes and tests
__all__ = [
    "MAX_REPLAN",
    "QUALITY_THRESHOLD",
    "apply_replan_actions",
    "build_final_report",
    "decide_replan_actions",
    "decide_replan_actions_with_retrieval",
    "pick_evaluation",
    "route_after_replan",
    "run_aria_pipeline",
    "should_terminate",
    "task_retrieval_confidence_from_chunks",
    "write_run_outputs",
]
MAX_REPLAN = int(os.getenv("MAX_REPLAN", "3"))
QUALITY_THRESHOLD = float(os.getenv("QUALITY_THRESHOLD", "7.5"))
RETRIEVAL_CONFIDENCE_THRESHOLD = 7.0
SCORE_THRESHOLD = 7.0


def decide_replan_actions(
    evaluation: RunEvaluation,
    tasks: list[Task],
    *,
    sections: list[ReportSection] | None = None,
) -> list[ReplanAction]:
    """
    Map evaluator failure dimensions to targeted replan actions (non-trivial).

    Does not use a single ``if aggregate < 7: retry()`` gate.
    """
    actions: list[ReplanAction] = []
    task_by_section = {t.id: t for t in tasks}
    title_to_task = {t.title: t for t in tasks}

    for score in evaluation.section_scores:
        task = task_by_section.get(score.section_id) or title_to_task.get(
            score.section_id
        )
        if task is None:
            for t in tasks:
                if t.title == score.section_id or t.id == score.section_id:
                    task = t
                    break
        if task is None:
            continue

        tid = task.id
        if score.coverage < SCORE_THRESHOLD:
            actions.append(
                ReplanAction(
                    action="retrieve_more",
                    target_task_ids=[tid],
                    rationale=(
                        f"Section {score.section_id}: coverage {score.coverage:.1f} "
                        f"< {SCORE_THRESHOLD}; expand evidence retrieval."
                    ),
                )
            )
        if score.citation_quality < SCORE_THRESHOLD:
            actions.append(
                ReplanAction(
                    action="regenerate_synthesis",
                    target_task_ids=[tid],
                    rationale=(
                        f"Section {score.section_id}: citation_quality "
                        f"{score.citation_quality:.1f} < {SCORE_THRESHOLD}; "
                        "re-synthesize after citation verification."
                    ),
                )
            )
        if score.factual_grounding < SCORE_THRESHOLD:
            actions.append(
                ReplanAction(
                    action="invoke_critique",
                    target_task_ids=[tid],
                    rationale=(
                        f"Section {score.section_id}: factual_grounding "
                        f"{score.factual_grounding:.1f} < {SCORE_THRESHOLD}; "
                        "re-run conflict critique and retrieval."
                    ),
                )
            )
            actions.append(
                ReplanAction(
                    action="retrieve_more",
                    target_task_ids=[tid],
                    rationale=(
                        f"Supporting retrieval refresh for weak grounding on {tid}."
                    ),
                )
            )
        if score.coherence < SCORE_THRESHOLD:
            actions.append(
                ReplanAction(
                    action="regenerate_synthesis",
                    target_task_ids=[tid],
                    rationale=(
                        f"Section {score.section_id}: coherence {score.coherence:.1f} "
                        f"< {SCORE_THRESHOLD}; regenerate narrative only."
                    ),
                )
            )

    for task in tasks:
        if task.status in (TaskStatus.FAILED, TaskStatus.SKIPPED):
            continue
        chunks_conf = _task_retrieval_confidence(task.id, sections)
        if chunks_conf is not None and chunks_conf < RETRIEVAL_CONFIDENCE_THRESHOLD:
            actions.append(
                ReplanAction(
                    action="rewrite_query",
                    target_task_ids=[task.id],
                    rationale=(
                        f"Task {task.id}: retrieval_confidence {chunks_conf:.1f} "
                        f"< {RETRIEVAL_CONFIDENCE_THRESHOLD}; regenerate HyDE/sub-query."
                    ),
                )
            )

    return _dedupe_actions(actions)


def _task_retrieval_confidence(
    task_id: str, sections: list[ReportSection] | None
) -> float | None:
    """Placeholder when section confidence proxies retrieval; nodes pass real chunk stats."""
    return None


def task_retrieval_confidence_from_chunks(chunks: list) -> float | None:
    if not chunks:
        return None
    return min(c.retrieval_confidence for c in chunks)


def decide_replan_actions_with_retrieval(
    evaluation: RunEvaluation,
    tasks: list[Task],
    retrieval_confidence_by_task: dict[str, float],
) -> list[ReplanAction]:
    """Like decide_replan_actions but uses per-task retrieval confidence from memory."""
    actions = decide_replan_actions(evaluation, tasks)
    existing_rewrite = {
        tid for a in actions if a.action == "rewrite_query" for tid in a.target_task_ids
    }
    for task in tasks:
        conf = retrieval_confidence_by_task.get(task.id)
        if conf is None or conf >= RETRIEVAL_CONFIDENCE_THRESHOLD:
            continue
        if task.id in existing_rewrite:
            continue
        actions.append(
            ReplanAction(
                action="rewrite_query",
                target_task_ids=[task.id],
                rationale=(
                    f"Task {task.id}: retrieval_confidence {conf:.1f} "
                    f"< {RETRIEVAL_CONFIDENCE_THRESHOLD}."
                ),
            )
        )
    return _dedupe_actions(actions)


def _dedupe_actions(actions: list[ReplanAction]) -> list[ReplanAction]:
    seen: set[tuple[str, tuple[str, ...]]] = set()
    out: list[ReplanAction] = []
    for action in actions:
        key = (action.action, tuple(sorted(action.target_task_ids)))
        if key in seen:
            continue
        seen.add(key)
        out.append(action)
    return out


def apply_replan_actions(
    memory: MemoryStore,
    run_id: str,
    actions: list[ReplanAction],
    tasks: list[Task],
) -> list[Task]:
    """Apply replan actions to task statuses and retry counts in memory."""
    task_map = {t.id: t for t in tasks}
    max_replan = MAX_REPLAN

    for action in actions:
        for tid in action.target_task_ids:
            task = task_map.get(tid)
            if task is None:
                continue
            if task.retry_count >= max_replan:
                updated = task.model_copy(
                    update={"status": TaskStatus.FAILED, "retry_count": task.retry_count + 1}
                )
            else:
                updated = _apply_single_action(task, action.action)
            task_map[tid] = updated
            memory.save_task(run_id, updated)

    return list(task_map.values())


def _apply_single_action(task: Task, action_type: str) -> Task:
    retry = task.retry_count + 1
    if action_type in ("retrieve_more", "rewrite_query"):
        return task.model_copy(
            update={"status": TaskStatus.READY, "retry_count": retry}
        )
    if action_type == "invoke_critique":
        return task.model_copy(
            update={"status": TaskStatus.READY, "retry_count": retry}
        )
    if action_type == "regenerate_synthesis":
        return task.model_copy(
            update={"status": TaskStatus.COMPLETED, "retry_count": retry}
        )
    if action_type == "merge_tasks":
        return task.model_copy(update={"retry_count": retry})
    return task.model_copy(update={"retry_count": retry})


def route_after_replan(
    *,
    terminated: bool,
    replan_actions: list[ReplanAction],
) -> str:
    """Choose next graph node after decide_replan."""
    if terminated:
        return "finalize"
    if not replan_actions:
        return "finalize"
    action_types = {a.action for a in replan_actions}
    if action_types & {"retrieve_more", "rewrite_query", "invoke_critique"}:
        return "execute_ready_tasks"
    if "regenerate_synthesis" in action_types:
        return "synthesize_sections"
    return "finalize"


def should_terminate(
    evaluation: RunEvaluation | None,
    iteration: int,
    tasks: list[Task],
) -> tuple[bool, str]:
    """Termination policy: quality pass, budget exhausted, or all tasks terminal."""
    if evaluation is not None and evaluation.passed:
        return True, "quality_threshold_met"

    if evaluation is not None and evaluation.aggregate >= QUALITY_THRESHOLD:
        return True, "quality_threshold_met"

    if iteration >= MAX_REPLAN:
        return True, "budget_exhausted"

    active = [
        t
        for t in tasks
        if t.status
        not in (TaskStatus.FAILED, TaskStatus.SKIPPED, TaskStatus.COMPLETED)
    ]
    if not active and tasks:
        all_failed = all(
            t.status in (TaskStatus.FAILED, TaskStatus.SKIPPED) for t in tasks
        )
        if all_failed:
            return True, "all_tasks_failed"

    return False, ""


def pick_evaluation(
    memory: MemoryStore,
    run_id: str,
    current: RunEvaluation | None,
) -> RunEvaluation | None:
    """On budget exhaust, return best aggregate evaluation from SQLite history."""
    best = memory.get_best_evaluation(run_id)
    if best is None:
        return current
    if current is None:
        return best
    return best if best.aggregate >= current.aggregate else current


def run_aria_pipeline(
    run_id: str,
    query: str,
    memory: MemoryStore,
    *,
    resume: bool = False,
) -> FinalReport:
    """
    Execute the full LangGraph workflow for one research run.

    Returns the assembled FinalReport (also written to outputs/).
    """
    from graph.workflow import compile_workflow

    from streaming.progress import configure, log, log_step

    memory.update_run_status(run_id, RunStatus.RUNNING)
    emitter = StreamEmitter(run_id)
    configure(emitter=emitter, run_id=run_id)
    log_step("START", query[:100] + ("..." if len(query) > 100 else ""))
    app = compile_workflow(memory, emitter=emitter)
    config = {"configurable": {"thread_id": run_id}}
    checkpoint_conn = getattr(app, "_aria_checkpoint_conn", None)

    if resume:
        snapshot = app.get_state(config)
        if snapshot and snapshot.values:
            initial = dict(snapshot.values)
            initial["run_id"] = run_id
            initial["query"] = query
        else:
            from graph.state import initial_state

            initial = initial_state(run_id, query)
            initial["tasks"] = memory.get_tasks(run_id)
            initial["report_sections"] = memory.get_sections(run_id)
            latest = memory.get_latest_evaluation(run_id)
            if latest:
                initial["evaluation"] = latest
    else:
        from graph.state import initial_state

        initial = initial_state(run_id, query)

    try:
        final_state = app.invoke(initial, config=config)
    finally:
        if checkpoint_conn is not None:
            checkpoint_conn.close()

    report = final_state.get("final_report")
    if report is None:
        evaluation = pick_evaluation(
            memory, run_id, final_state.get("evaluation")
        )
        sections = final_state.get("report_sections") or memory.get_sections(run_id)
        resolutions = memory.get_resolutions(run_id)
        if evaluation and sections:
            tasks = final_state.get("tasks")
            report = build_final_report(
                query, sections, resolutions, evaluation, tasks
            )
            write_run_outputs(
                run_id,
                report,
                tasks=tasks,
                query=query,
                termination_reason=final_state.get("termination_reason"),
            )
        else:
            raise RuntimeError("Pipeline finished without a final report")

    memory.update_run_status(run_id, RunStatus.COMPLETED)
    log(
        f"DONE aggregate={report.evaluation.aggregate:.2f} "
        f"passed={report.evaluation.passed} sections={len(report.sections)}"
    )
    return report
