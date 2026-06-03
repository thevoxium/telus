"""Multi-hop DAG execution tests (Phase 7) parallel waves respect dependencies."""

from __future__ import annotations

import asyncio

import pytest
import respx
from httpx import Response

from graph.nodes import _execute_all_ready_async
from memory.sqlite_store import SQLiteMemoryStore
from schemas.retrieval import EvidenceChunk, RetrievalResult
from schemas.task import Task, TaskStatus


def _task(task_id: str, **kwargs) -> Task:
    defaults = {
        "id": task_id,
        "title": f"Task {task_id}",
        "description": f"Research task {task_id}",
        "dependencies": [],
        "status": TaskStatus.PENDING,
        "context_budget_tokens": 4096,
    }
    defaults.update(kwargs)
    return Task(**defaults)


@respx.mock
@pytest.mark.asyncio
async def test_dag_parallel_then_dependent_execution_order(tmp_path, monkeypatch) -> None:
    """
    Tasks 1 and 2 run in parallel; task 3 runs only after 1 and 2 complete.

    Records retrieval start order via mocked pipeline (no Tavily/Groq).
    """
    monkeypatch.setenv("TAVILY_API_KEY", "test-tavily-key")
    respx.post("https://api.tavily.com/search").mock(
        return_value=Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://example.com/doc",
                        "title": "Doc",
                        "content": "Evidence text.",
                    }
                ]
            },
        )
    )

    store = SQLiteMemoryStore(tmp_path / "dag.db")
    run_id = "run-dag"
    store.create_run(run_id, "dag execution test")
    tasks = [
        _task("1"),
        _task("2", title="Task 2"),
        _task("3", title="Task 3", dependencies=["1", "2"]),
    ]
    for task in tasks:
        store.save_task(run_id, task)

    call_log: list[str] = []

    def fake_retrieval(request, run_id_arg, memory, **kwargs):
        tid = request.task.id
        call_log.append(f"start:{tid}")
        chunk = EvidenceChunk(
            task_id=tid,
            chunk_id=f"ch-{tid}",
            text=f"Evidence for task {tid}",
            source_url=f"https://example.com/{tid}",
            source_title="Example",
            retrieval_confidence=8.0,
        )
        memory.save_retrieval(
            run_id_arg,
            RetrievalResult(
                task_id=tid,
                query_used=request.task.title,
                chunks=[chunk],
            ),
        )
        call_log.append(f"done:{tid}")
        return RetrievalResult(
            task_id=tid,
            query_used=request.task.title,
            chunks=[chunk],
        )

    monkeypatch.setattr(
        "graph.nodes.run_retrieval_with_memory",
        fake_retrieval,
    )

    await _execute_all_ready_async(
        run_id, store, replan_actions=[], budget_plan=None
    )

    assert "start:1" in call_log
    assert "start:2" in call_log
    assert call_log.index("done:1") < call_log.index("start:3")
    assert call_log.index("done:2") < call_log.index("start:3")
    assert call_log[-1] == "done:3"

    final = {t.id: t.status for t in store.get_tasks(run_id)}
    assert final["1"] == TaskStatus.COMPLETED
    assert final["2"] == TaskStatus.COMPLETED
    assert final["3"] == TaskStatus.COMPLETED
    store.close()


@pytest.mark.asyncio
async def test_ready_tasks_only_expose_independent_wave_first(tmp_path) -> None:
    """Memory layer reports tasks 1 and 2 ready before 3 until deps complete."""
    store = SQLiteMemoryStore(tmp_path / "ready.db")
    run_id = "run-ready"
    store.create_run(run_id, "q")
    for task in [
        _task("1"),
        _task("2"),
        _task("3", dependencies=["1", "2"]),
    ]:
        store.save_task(run_id, task)

    assert {t.id for t in store.get_ready_tasks(run_id)} == {"1", "2"}

    store.update_task_status(run_id, "1", TaskStatus.COMPLETED)
    assert {t.id for t in store.get_ready_tasks(run_id)} == {"2"}

    store.update_task_status(run_id, "2", TaskStatus.COMPLETED)
    assert {t.id for t in store.get_ready_tasks(run_id)} == {"3"}
    store.close()
