"""Memory layer tests (Phase 2)."""

from __future__ import annotations

import pytest

from memory.sqlite_store import SQLiteMemoryStore, normalize_url
from schemas.conflict import Claim
from schemas.evaluation import RunEvaluation, SectionScore
from schemas.report import ReportSection
from schemas.retrieval import EvidenceChunk, RetrievalResult
from schemas.task import Task, TaskDAG, TaskStatus


def _sample_task(**overrides) -> Task:
    base = dict(
        id="1",
        title="Attention bottlenecks",
        description="Survey quadratic scaling limits",
        dependencies=[],
        status=TaskStatus.PENDING,
        context_budget_tokens=4096,
        retry_count=0,
    )
    base.update(overrides)
    return Task(**base)


def _chunk(
    chunk_id: str,
    url: str,
    task_id: str = "1",
) -> EvidenceChunk:
    return EvidenceChunk(
        task_id=task_id,
        chunk_id=chunk_id,
        text=f"Evidence from {url}",
        source_url=url,
        source_title="Example",
        retrieval_confidence=7.5,
    )


@pytest.fixture
def store(tmp_path) -> SQLiteMemoryStore:
    db = tmp_path / "test.db"
    s = SQLiteMemoryStore(db_path=db)
    yield s
    s.close()


class TestRunAndTasks:
    def test_persist_task_and_update_status(self, store: SQLiteMemoryStore) -> None:
        store.create_run("run-a", "long-context reasoning")
        task = _sample_task()
        store.save_task("run-a", task)
        loaded = store.get_task("run-a", "1")
        assert loaded is not None
        assert loaded.title == task.title

        store.update_task_status("run-a", "1", TaskStatus.COMPLETED)
        updated = store.get_task("run-a", "1")
        assert updated is not None
        assert updated.status == TaskStatus.COMPLETED

    def test_ready_tasks_respect_dag_dependencies(self, store: SQLiteMemoryStore) -> None:
        store.create_run("run-dag", "dag query")
        dag = TaskDAG(
            query="dag query",
            tasks=[
                _sample_task(id="1"),
                _sample_task(id="2", title="Parallel B"),
                _sample_task(
                    id="3",
                    title="Depends on 1 and 2",
                    dependencies=["1", "2"],
                ),
            ],
        )
        for task in dag.tasks:
            store.save_task("run-dag", task)

        ready = {t.id for t in store.get_ready_tasks("run-dag")}
        assert ready == {"1", "2"}

        store.update_task_status("run-dag", "1", TaskStatus.COMPLETED)
        ready = {t.id for t in store.get_ready_tasks("run-dag")}
        assert ready == {"2"}

        store.update_task_status("run-dag", "2", TaskStatus.COMPLETED)
        ready = {t.id for t in store.get_ready_tasks("run-dag")}
        assert ready == {"3"}


class TestRetrievalDedup:
    def test_url_dedup_prevents_second_chunk_for_same_url(
        self, store: SQLiteMemoryStore
    ) -> None:
        store.create_run("run-r", "retrieval test")
        url = "https://example.org/paper-a"
        result = RetrievalResult(
            task_id="1",
            query_used="attention bottlenecks",
            chunks=[_chunk("c1", url)],
        )
        assert store.save_retrieval("run-r", result) == 1
        assert store.url_already_retrieved("run-r", url)
        assert store.url_already_retrieved("run-r", url + "#section")

        second = RetrievalResult(
            task_id="1",
            query_used="attention bottlenecks retry",
            chunks=[_chunk("c2", url)],
        )
        assert store.save_retrieval("run-r", second) == 0
        chunks = store.get_retrievals_for_task("run-r", "1")
        assert len(chunks) == 1
        assert chunks[0].chunk_id == "c1"

    def test_multiple_chunks_same_url_in_one_batch(
        self, store: SQLiteMemoryStore
    ) -> None:
        store.create_run("run-multi", "multi chunk")
        url = "https://example.org/long-page"
        result = RetrievalResult(
            task_id="1",
            query_used="q",
            chunks=[
                _chunk("c1", url),
                _chunk("c2", url),
            ],
        )
        assert store.save_retrieval("run-multi", result) == 2
        assert len(store.get_retrievals_for_task("run-multi", "1")) == 2

    def test_normalize_url_strips_fragment_and_trailing_slash(self) -> None:
        a = normalize_url("https://Example.org/path/")
        b = normalize_url("https://example.org/path#frag")
        assert a == b


class TestResume:
    def test_resume_loads_same_task_states(self, store: SQLiteMemoryStore) -> None:
        store.create_run("run-resume", "resume query")
        tasks = [
            _sample_task(id="1", status=TaskStatus.COMPLETED),
            _sample_task(id="2", status=TaskStatus.PENDING, dependencies=["1"]),
        ]
        for task in tasks:
            store.save_task("run-resume", task)

        store.save_section(
            "run-resume",
            "sec-1",
            ReportSection(
                title="Section One",
                markdown_body="## Body",
                section_confidence=0.9,
            ),
        )

        state = store.load_resume_state("run-resume")
        assert state.run.query == "resume query"
        assert len(state.tasks) == 2
        by_id = {t.id: t for t in state.tasks}
        assert by_id["1"].status == TaskStatus.COMPLETED
        assert by_id["2"].status == TaskStatus.PENDING
        assert state.sections == ["Section One"]

    def test_resume_unknown_run_raises(self, store: SQLiteMemoryStore) -> None:
        with pytest.raises(KeyError, match="run not found"):
            store.load_resume_state("missing")


class TestConflictsAndEvaluations:
    def test_claims_round_trip(self, store: SQLiteMemoryStore) -> None:
        store.create_run("run-c", "claims")
        claim = Claim(
            text="128k context degrades quality",
            source_url="https://example.org/a",
            task_id="1",
            evidence_chunk_id="c1",
        )
        store.save_claim("run-c", claim)
        loaded = store.get_all_claims("run-c")
        assert len(loaded) == 1
        assert loaded[0].text == claim.text

    def test_evaluation_latest(self, store: SQLiteMemoryStore) -> None:
        store.create_run("run-e", "eval")
        score = SectionScore(
            section_id="s1",
            factual_grounding=8.0,
            coverage=7.0,
            coherence=8.0,
            citation_quality=7.0,
            overall=7.5,
        )
        ev0 = RunEvaluation(section_scores=[score], aggregate=7.5, passed=True)
        low_score = SectionScore(
            section_id="s1",
            factual_grounding=6.0,
            coverage=5.0,
            coherence=6.0,
            citation_quality=5.0,
            overall=5.5,
        )
        ev1 = RunEvaluation(section_scores=[low_score], aggregate=5.5, passed=False)
        store.save_evaluation("run-e", ev0, iteration=0)
        store.save_evaluation("run-e", ev1, iteration=1)
        latest = store.get_latest_evaluation("run-e")
        assert latest is not None
        assert latest.aggregate == 5.5


class TestLangGraphCheckpointer:
    def test_langgraph_saver_uses_same_db(self, tmp_path) -> None:
        from memory.store import langgraph_checkpointer

        db_path = str(tmp_path / "shared.db")
        with langgraph_checkpointer(db_path) as saver:
            assert saver is not None

        # LangGraph checkpoint tables should exist alongside ARIA schema
        store = SQLiteMemoryStore(db_path=db_path)
        store.create_run("lg-run", "checkpoint test")
        assert store.get_run("lg-run") is not None
        store.close()
