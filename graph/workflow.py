"""LangGraph workflow compilation and checkpointer (Phase 5)."""

from __future__ import annotations

import sqlite3

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from graph.nodes import GraphRuntime, build_node_functions
from graph.state import AriaState
from memory.sqlite_store import default_db_path
from memory.store import MemoryStore
from streaming.emitter import StreamEmitter


def _route_after_decide(state: AriaState) -> str:
    route = state.get("next_route") or "finalize"
    if route == "finalize":
        return "finalize"
    if route == "execute_ready_tasks":
        return "execute_ready_tasks"
    if route == "synthesize_sections":
        return "synthesize_sections"
    return "finalize"


def build_workflow(
    memory: MemoryStore,
    *,
    emitter: StreamEmitter | None = None,
    skip_llm: bool = False,
) -> StateGraph:
    """Construct the ARIA StateGraph (not yet compiled)."""
    runtime = GraphRuntime(memory=memory, emitter=emitter, skip_llm=skip_llm)
    nodes = build_node_functions(runtime)

    graph = StateGraph(AriaState)
    for name, fn in nodes.items():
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
    return graph


def compile_workflow(
    memory: MemoryStore,
    *,
    emitter: StreamEmitter | None = None,
    skip_llm: bool = False,
):
    """Compile graph with SqliteSaver on the same DB file as ARIA memory."""
    db_path = default_db_path()
    if hasattr(memory, "db_path"):
        db_path = memory.db_path  # type: ignore[attr-defined]

    conn = sqlite3.connect(db_path, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    graph = build_workflow(memory, emitter=emitter, skip_llm=skip_llm)
    compiled = graph.compile(checkpointer=checkpointer)
    # Keep connection alive for checkpoint reads/writes for the app lifetime
    compiled._aria_checkpoint_conn = conn  # type: ignore[attr-defined]
    return compiled
