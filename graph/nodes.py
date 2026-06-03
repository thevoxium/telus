"""LangGraph node implementations (Phase 5)."""

from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass

from agents.citation_verify import verify_section_citations
from agents.conflict import detect_conflicts_from_chunks
from agents.context_budget import allocate_budget as allocate_context_budget
from agents.context_budget import apply_budget_to_tasks
from agents.critique import resolve_all_conflicts
from agents.evaluator import evaluate_sections
from agents.orchestrator import (
    MAX_REPLAN,
    apply_replan_actions,
    decide_replan_actions_with_retrieval,
    pick_evaluation,
    route_after_replan,
    should_terminate,
    task_retrieval_confidence_from_chunks,
)
from agents.report_builder import build_final_report, write_run_outputs
from agents.planner import run_planner
from agents.retrieval import run_retrieval_with_memory
from agents.synthesis import synthesize_section
from graph.state import AriaState
from memory.store import MemoryStore
from schemas.evaluation import ReplanAction
from schemas.retrieval import RetrievalRequest
from schemas.task import Task, TaskDAG, TaskStatus
from streaming.emitter import StreamEmitter
from streaming.progress import log


def _status(runtime: GraphRuntime, message: str) -> None:
    if runtime.emitter is not None:
        runtime.emitter.emit_status(message)
    else:
        log(message)


@dataclass
class GraphRuntime:
    """Shared dependencies for graph nodes."""

    memory: MemoryStore
    emitter: StreamEmitter | None = None
    skip_llm: bool = False


def build_node_functions(runtime: GraphRuntime) -> dict[str, object]:
    """Return node name -> callable map for StateGraph registration."""

    def plan(state: AriaState) -> dict:
        run_id = state["run_id"]
        query = state["query"]
        _status(runtime, "=== PLAN: decomposing query into task DAG ===")
        existing = runtime.memory.get_tasks(run_id)
        if existing:
            _status(runtime, f"PLAN: loaded {len(existing)} existing task(s) from memory")
            return {"tasks": existing, "query": query}
        if runtime.skip_llm:
            return {}
        _status(runtime, "PLAN: calling planner agent (Groq)...")
        output = run_planner(query, run_id=run_id, memory=runtime.memory)
        tasks = output.dag.tasks
        for t in tasks:
            deps = f" deps={t.dependencies}" if t.dependencies else ""
            _status(runtime, f"  Task {t.id}: {t.title}{deps}")
        _status(runtime, f"PLAN: created {len(tasks)} task(s)")
        return {"tasks": tasks, "query": query}

    def allocate_budget_node(state: AriaState) -> dict:
        _status(runtime, "=== BUDGET: allocating context per task ===")
        tasks = state.get("tasks") or runtime.memory.get_tasks(state["run_id"])
        if not tasks:
            return {}
        dag = TaskDAG(query=state["query"], tasks=tasks)
        plan = allocate_context_budget(dag)
        updated_dag = apply_budget_to_tasks(dag, plan)
        for task in updated_dag.tasks:
            runtime.memory.save_task(state["run_id"], task)
            try:
                b = plan.budget_for(task.id)
                _status(
                    runtime,
                    f"  {task.id}: tokens={b.max_tokens} urls={b.max_urls} chunks={b.max_chunks}",
                )
            except KeyError:
                pass
        return {"tasks": updated_dag.tasks, "budget_plan": plan}

    def execute_ready_tasks(state: AriaState) -> dict:
        run_id = state["run_id"]
        iteration = state.get("iteration", 0)
        replan_actions = state.get("replan_actions") or []
        budget_plan = state.get("budget_plan")
        if replan_actions:
            _status(
                runtime,
                f"=== RETRIEVE (replan iteration {iteration}): "
                f"{len(replan_actions)} action(s) ===",
            )
        else:
            _status(runtime, "=== RETRIEVE: HyDE + Tavily + fetch + embed + rerank ===")
        tasks = asyncio.run(
            _execute_all_ready_async(
                run_id,
                runtime.memory,
                replan_actions=replan_actions,
                budget_plan=budget_plan,
                status_fn=lambda msg: _status(runtime, msg),
            )
        )
        completed = sum(1 for t in tasks if t.status == TaskStatus.COMPLETED)
        _status(runtime, f"RETRIEVE: finished - {completed}/{len(tasks)} task(s) completed")
        return {"tasks": tasks, "replan_actions": []}

    def detect_conflicts_node(state: AriaState) -> dict:
        if runtime.skip_llm:
            return {}
        run_id = state["run_id"]
        _status(runtime, "=== CONFLICTS: extracting claims + pairwise detection ===")
        all_chunks = []
        for task in runtime.memory.get_tasks(run_id):
            all_chunks.extend(
                runtime.memory.get_retrievals_for_task(run_id, task.id)
            )
        if not all_chunks:
            _status(runtime, "CONFLICTS: no evidence chunks - skipping")
            return {}
        _status(runtime, f"CONFLICTS: analyzing {len(all_chunks)} chunk(s)")
        detect_conflicts_from_chunks(
            all_chunks, run_id=run_id, memory=runtime.memory
        )
        return {}

    def resolve_conflicts(state: AriaState) -> dict:
        if runtime.skip_llm:
            return {}
        run_id = state["run_id"]
        _status(runtime, "=== CRITIQUE: resolving detected conflicts ===")
        pending = runtime.memory.get_unresolved_conflicts(run_id)
        if not pending:
            _status(runtime, "CRITIQUE: no pending conflicts")
            return {"conflict_resolutions": runtime.memory.get_resolutions(run_id)}
        resolutions = resolve_all_conflicts(
            pending, run_id=run_id, memory=runtime.memory
        )
        all_res = runtime.memory.get_resolutions(run_id)
        return {"conflict_resolutions": all_res or resolutions}

    def synthesize_sections(state: AriaState) -> dict:
        run_id = state["run_id"]
        query = state["query"]
        _status(runtime, "=== SYNTHESIS: writing report sections (streamed below) ===")
        tasks = state.get("tasks") or runtime.memory.get_tasks(run_id)
        replan_targets = _replan_target_ids(state.get("replan_actions") or [])
        resolutions = runtime.memory.get_resolutions(run_id)
        sections_out = []
        emitter = runtime.emitter or StreamEmitter(run_id)

        try:
            order = TaskDAG(query=query, tasks=tasks).topological_order()
        except ValueError:
            order = [t.id for t in tasks]

        for tid in order:
            task = next((t for t in tasks if t.id == tid), None)
            if task is None or task.status != TaskStatus.COMPLETED:
                continue
            if replan_targets and task.id not in replan_targets:
                existing = runtime.memory.get_sections(run_id)
                match = next((s for s in existing if s.title == task.title), None)
                if match:
                    sections_out.append(match)
                    continue

            chunks = runtime.memory.get_retrievals_for_task(run_id, task.id)
            task_res = [
                r
                for r in resolutions
                if r.claim_a.task_id == task.id or r.claim_b.task_id == task.id
            ]
            if runtime.skip_llm:
                from schemas.report import ReportSection

                section = ReportSection(
                    title=task.title,
                    markdown_body=f"Stub section for {task.title}.",
                    citations=[],
                    section_confidence=0.5,
                )
            else:
                _status(
                    runtime,
                    f"SYNTHESIS: section for [{task.id}] {task.title!r} "
                    f"({len(chunks)} chunks, {len(task_res)} resolutions)...",
                )
                section = synthesize_section(
                    task,
                    chunks,
                    task_res,
                    run_id=run_id,
                    memory=runtime.memory,
                )
            emitter.emit_section(section)
            sections_out.append(section)

        return {"report_sections": sections_out, "replan_actions": []}

    def verify_citations(state: AriaState) -> dict:
        run_id = state["run_id"]
        _status(runtime, "=== CITATIONS: verifying claims against cached pages ===")
        sections = state.get("report_sections") or runtime.memory.get_sections(run_id)
        verified = []
        for i, s in enumerate(sections, start=1):
            _status(runtime, f"  Verifying section {i}/{len(sections)}: {s.title!r}")
            verified.append(verify_section_citations(s, run_id))
        for section in verified:
            runtime.memory.save_section(run_id, section.title, section)
        return {"report_sections": verified}

    def evaluate(state: AriaState) -> dict:
        run_id = state["run_id"]
        query = state["query"]
        iteration = state.get("iteration", 0)
        _status(runtime, f"=== EVALUATE: quality scoring (iteration {iteration}) ===")
        sections = state.get("report_sections") or runtime.memory.get_sections(run_id)
        tasks = state.get("tasks") or runtime.memory.get_tasks(run_id)
        if runtime.skip_llm:
            from schemas.evaluation import RunEvaluation, SectionScore

            evaluation = RunEvaluation(
                section_scores=[
                    SectionScore(
                        section_id=s.title,
                        factual_grounding=8.0,
                        coverage=8.0,
                        coherence=8.0,
                        citation_quality=8.0,
                        overall=8.0,
                        failure_reasons=[],
                    )
                    for s in sections
                ],
                aggregate=8.0,
                passed=True,
            )
        else:
            evaluation = evaluate_sections(
                query,
                sections,
                tasks,
                run_id=run_id,
                iteration=iteration,
                memory=runtime.memory,
            )
        _status(
            runtime,
            f"EVALUATE: aggregate={evaluation.aggregate:.2f} passed={evaluation.passed}",
        )
        return {"evaluation": evaluation}

    def decide_replan(state: AriaState) -> dict:
        run_id = state["run_id"]
        iteration = state.get("iteration", 0)
        evaluation = state.get("evaluation")
        tasks = state.get("tasks") or runtime.memory.get_tasks(run_id)

        _status(runtime, "=== REPLAN: deciding next step ===")
        terminated, reason = should_terminate(evaluation, iteration, tasks)
        if terminated:
            _status(runtime, f"REPLAN: terminating - {reason or 'done'}")
            best = pick_evaluation(runtime.memory, run_id, evaluation)
            return {
                "terminated": True,
                "termination_reason": reason or "terminated",
                "evaluation": best,
                "next_route": "finalize",
                "replan_actions": [],
            }

        if evaluation is None:
            return {
                "terminated": True,
                "termination_reason": "no_evaluation",
                "next_route": "finalize",
            }

        conf_by_task = _retrieval_confidence_map(run_id, tasks, runtime.memory)
        actions = decide_replan_actions_with_retrieval(
            evaluation, tasks, conf_by_task
        )
        if not actions:
            return {
                "terminated": True,
                "termination_reason": "no_replan_actions",
                "next_route": "finalize",
            }

        updated_tasks = apply_replan_actions(
            runtime.memory, run_id, actions, tasks
        )
        next_iter = iteration + 1
        route = route_after_replan(terminated=False, replan_actions=actions)

        if next_iter >= MAX_REPLAN:
            _status(runtime, "REPLAN: max replan budget exhausted - finalizing best effort")
            best = pick_evaluation(runtime.memory, run_id, evaluation)
            return {
                "terminated": True,
                "termination_reason": "budget_exhausted",
                "evaluation": best,
                "tasks": updated_tasks,
                "iteration": next_iter,
                "replan_actions": actions,
                "next_route": "finalize",
            }

        action_summary = ", ".join(
            f"{a.action}({','.join(a.target_task_ids)})" for a in actions[:4]
        )
        _status(
            runtime,
            f"REPLAN: continuing -> {route} (iteration {next_iter}): {action_summary}",
        )
        return {
            "terminated": False,
            "tasks": updated_tasks,
            "iteration": next_iter,
            "replan_actions": actions,
            "next_route": route,
        }

    def finalize(state: AriaState) -> dict:
        run_id = state["run_id"]
        query = state["query"]
        sections = state.get("report_sections") or runtime.memory.get_sections(run_id)
        tasks = state.get("tasks") or runtime.memory.get_tasks(run_id)
        evaluation = state.get("evaluation") or runtime.memory.get_latest_evaluation(
            run_id
        )
        if evaluation is None:
            raise RuntimeError("finalize: missing evaluation")

        _status(runtime, "=== FINALIZE: assembling report.md ===")
        evaluation = pick_evaluation(runtime.memory, run_id, evaluation)
        resolutions = runtime.memory.get_resolutions(run_id)
        report = build_final_report(query, sections, resolutions, evaluation, tasks)
        outputs_dir = None
        if runtime.emitter is not None:
            outputs_dir = runtime.emitter.run_dir.parent
        write_run_outputs(
            run_id,
            report,
            outputs_dir=outputs_dir,
            tasks=tasks,
            query=query,
            termination_reason=state.get("termination_reason"),
        )
        if runtime.emitter:
            runtime.emitter.emit_status(f"Wrote report to outputs/{run_id}/report.md")
        return {"final_report": report, "evaluation": evaluation, "terminated": True}

    return {
        "plan": plan,
        "allocate_budget": allocate_budget_node,
        "execute_ready_tasks": execute_ready_tasks,
        "detect_conflicts": detect_conflicts_node,
        "resolve_conflicts": resolve_conflicts,
        "synthesize_sections": synthesize_sections,
        "verify_citations": verify_citations,
        "evaluate": evaluate,
        "decide_replan": decide_replan,
        "finalize": finalize,
    }


def _replan_target_ids(actions: list[ReplanAction]) -> set[str]:
    ids: set[str] = set()
    for action in actions:
        ids.update(action.target_task_ids)
    return ids


def _retrieval_confidence_map(
    run_id: str, tasks: list[Task], memory: MemoryStore
) -> dict[str, float]:
    out: dict[str, float] = {}
    for task in tasks:
        chunks = memory.get_retrievals_for_task(run_id, task.id)
        conf = task_retrieval_confidence_from_chunks(chunks)
        if conf is not None:
            out[task.id] = conf
    return out


async def _execute_all_ready_async(
    run_id: str,
    memory: MemoryStore,
    *,
    replan_actions: list[ReplanAction],
    budget_plan,
    status_fn=None,
) -> list[Task]:
    """Run retrieval for all ready tasks in parallel until the DAG is satisfied."""
    def _say(msg: str) -> None:
        if status_fn:
            status_fn(msg)
        else:
            log(msg)

    max_replan = int(os.getenv("MAX_REPLAN", "3"))
    force_task_ids = {
        tid
        for a in replan_actions
        if a.action in ("retrieve_more", "rewrite_query", "invoke_critique")
        for tid in a.target_task_ids
    }

    models_warmed = False
    wave = 0

    while True:
        ready = memory.get_ready_tasks(run_id)
        if not ready:
            break

        wave += 1
        _say(f"Retrieval wave {wave}: {len(ready)} ready task(s)")

        if not models_warmed and not os.getenv("ARIA_SKIP_MODEL_WARMUP"):
            _say("Preloading embedding + reranker models (first run may take ~30s)...")
            from retrieval.embeddings import warmup_embedding_model
            from retrieval.reranker import warmup_reranker

            await asyncio.to_thread(warmup_embedding_model)
            await asyncio.to_thread(warmup_reranker)
            models_warmed = True

        runnable: list[Task] = []
        for task in ready:
            if task.retry_count > max_replan:
                memory.update_task_status(run_id, task.id, TaskStatus.FAILED)
                continue
            memory.update_task_status(run_id, task.id, TaskStatus.RUNNING)
            runnable.append(task)

        if not runnable:
            break

        names = ", ".join(f"{t.id}" for t in runnable)
        _say(f"Running retrieval in parallel for: {names}")

        await asyncio.gather(
            *[
                _run_one_retrieval(
                    run_id,
                    task,
                    memory,
                    budget_plan=budget_plan,
                    force_refresh=task.id in force_task_ids,
                    status_fn=status_fn,
                )
                for task in runnable
            ]
        )

    return memory.get_tasks(run_id)


async def _run_one_retrieval(
    run_id: str,
    task: Task,
    memory: MemoryStore,
    *,
    budget_plan,
    force_refresh: bool,
    status_fn=None,
) -> None:
    max_urls = None
    if budget_plan is not None:
        try:
            max_urls = budget_plan.budget_for(task.id).max_urls
        except KeyError:
            pass

    request = RetrievalRequest(
        task=task,
        budget_tokens=task.context_budget_tokens or 4096,
        avoid_urls=[],
    )
    try:
        await asyncio.to_thread(
            run_retrieval_with_memory,
            request,
            run_id,
            memory,
            force_refresh=force_refresh,
            max_urls=max_urls,
            allow_iterative=task.retry_count > 0 or force_refresh,
        )
        memory.update_task_status(run_id, task.id, TaskStatus.COMPLETED)
        if status_fn:
            status_fn(f"Task [{task.id}] completed")
    except Exception as exc:
        memory.update_task_status(run_id, task.id, TaskStatus.FAILED)
        if status_fn:
            status_fn(f"Task [{task.id}] FAILED: {exc}")
        raise
