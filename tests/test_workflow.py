"""LangGraph workflow integration tests with stub LLM (Phase 5)."""

from __future__ import annotations

import pytest

from graph.state import initial_state
from graph.workflow import compile_workflow
from memory.sqlite_store import SQLiteMemoryStore
from schemas.evaluation import RunEvaluation, SectionScore
from schemas.report import ReportSection
from schemas.retrieval import EvidenceChunk, RetrievalResult
from schemas.task import Task, TaskStatus
from streaming.emitter import StreamEmitter


def _seed_run(store: SQLiteMemoryStore, run_id: str) -> None:
    store.create_run(run_id, "What are transformer long-context limits?")
    tasks = [
        Task(
            id="t1",
            title="Context limits",
            description="Survey limitations.",
            dependencies=[],
            status=TaskStatus.READY,
            context_budget_tokens=4096,
        ),
    ]
    for task in tasks:
        store.save_task(run_id, task)

    chunk = EvidenceChunk(
        task_id="t1",
        chunk_id="ch1",
        text="Attention scales quadratically with sequence length.",
        source_url="https://example.com/paper",
        source_title="Example",
        retrieval_confidence=8.5,
    )
    store.save_retrieval(
        run_id,
        RetrievalResult(
            task_id="t1",
            query_used="context limits",
            chunks=[chunk],
        ),
    )
    store.update_task_status(run_id, "t1", TaskStatus.COMPLETED)

    store.save_section(
        run_id,
        "t1",
        ReportSection(
            title="Context limits",
            markdown_body="Finding with [^1] citation.",
            citations=["https://example.com/paper"],
            section_confidence=0.8,
        ),
    )


def test_workflow_stub_completes(tmp_path, monkeypatch):
    store = SQLiteMemoryStore(tmp_path / "wf.db")
    run_id = "wf001"
    _seed_run(store, run_id)

    monkeypatch.setenv("MAX_REPLAN", "1")

    app = compile_workflow(
        store,
        emitter=StreamEmitter(run_id, outputs_dir=tmp_path / "outputs"),
        skip_llm=True,
    )
    state = initial_state(run_id, "What are transformer long-context limits?")
    state["tasks"] = store.get_tasks(run_id)

    result = app.invoke(
        state,
        config={"configurable": {"thread_id": run_id}},
    )

    assert result.get("final_report") is not None
    assert (tmp_path / "outputs" / run_id / "report.md").exists()
    store.close()


def test_workflow_replan_loop_terminates(tmp_path, monkeypatch):
    """Forced low scores should still finalize after MAX_REPLAN."""
    from graph import nodes as nodes_mod

    store = SQLiteMemoryStore(tmp_path / "wf2.db")
    run_id = "wf002"
    _seed_run(store, run_id)
    monkeypatch.setenv("MAX_REPLAN", "2")

    def _always_fail_evaluate(state):
        sections = store.get_sections(run_id)
        evaluation = RunEvaluation(
            section_scores=[
                SectionScore(
                    section_id="t1",
                    factual_grounding=5.0,
                    coverage=5.0,
                    coherence=5.0,
                    citation_quality=5.0,
                    overall=5.0,
                    failure_reasons=["stub"],
                )
            ],
            aggregate=5.0,
            passed=False,
        )
        store.save_evaluation(run_id, evaluation, state.get("iteration", 0))
        return {"evaluation": evaluation}

    runtime_nodes = nodes_mod.build_node_functions(
        nodes_mod.GraphRuntime(memory=store, skip_llm=True)
    )
    runtime_nodes["evaluate"] = _always_fail_evaluate

    def _noop_execute(state):
        return {
            "tasks": store.get_tasks(run_id),
            "replan_actions": [],
        }

    runtime_nodes["execute_ready_tasks"] = _noop_execute

    from langgraph.graph import END, START, StateGraph
    from graph.state import AriaState
    from graph.workflow import _route_after_decide

    graph = StateGraph(AriaState)
    for name, fn in runtime_nodes.items():
        graph.add_node(name, fn)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "allocate_budget")
    graph.add_edge("allocate_budget", "execute_ready_tasks")
    graph.add_edge("execute_ready_tasks", "detect_conflicts")
    graph.add_edge("detect_conflicts", "resolve_conflicts")
    graph.add_edge("resolve_conflicts", "synthesize_sections")
    graph.add_edge("synthesize_sections", "verify_citations")
    graph.add_edge("verify_citations", "evaluate")
    graph.add_edge("evaluate", "decide_replan")
    graph.add_conditional_edges(
        "decide_replan",
        _route_after_decide,
        {
            "finalize": "finalize",
            "execute_ready_tasks": "execute_ready_tasks",
            "synthesize_sections": "synthesize_sections",
        },
    )
    graph.add_edge("finalize", END)

    import sqlite3
    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(str(tmp_path / "ckpt.db"), check_same_thread=False)
    app = graph.compile(checkpointer=SqliteSaver(conn))

    result = app.invoke(
        initial_state(run_id, "query"),
        config={"configurable": {"thread_id": run_id}},
    )
    assert result.get("terminated") is True
    reason = result.get("termination_reason", "")
    assert "budget_exhausted" in reason or result.get("final_report")
    store.close()
