"""Abstract memory store interface (Phase 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Iterator

from schemas.conflict import Claim, ConflictCandidate, ConflictResolution
from schemas.evaluation import RunEvaluation
from schemas.report import ReportSection
from schemas.retrieval import EvidenceChunk, RetrievalResult
from schemas.task import Task, TaskStatus

from memory.models import ResumeState, RunRecord, RunStatus


class MemoryStore(ABC):
    """Shared agent memory: tasks, retrievals, conflicts, evaluations, sections."""

    @abstractmethod
    def create_run(self, run_id: str, query: str, status: RunStatus = RunStatus.PENDING) -> RunRecord:
        ...

    @abstractmethod
    def get_run(self, run_id: str) -> RunRecord | None:
        ...

    @abstractmethod
    def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        """Return recent runs, newest first."""

    @abstractmethod
    def update_run_status(self, run_id: str, status: RunStatus) -> None:
        ...

    @abstractmethod
    def save_task(self, run_id: str, task: Task) -> None:
        ...

    @abstractmethod
    def update_task_status(self, run_id: str, task_id: str, status: TaskStatus) -> None:
        ...

    @abstractmethod
    def get_task(self, run_id: str, task_id: str) -> Task | None:
        ...

    @abstractmethod
    def get_tasks(self, run_id: str) -> list[Task]:
        ...

    @abstractmethod
    def get_ready_tasks(self, run_id: str) -> list[Task]:
        """Tasks whose dependencies are completed and that are not terminal."""

    @abstractmethod
    def save_retrieval(self, run_id: str, result: RetrievalResult) -> int:
        """Persist chunks; return count of newly stored chunks."""

    @abstractmethod
    def url_already_retrieved(self, run_id: str, url: str) -> bool:
        ...

    @abstractmethod
    def get_retrievals_for_task(self, run_id: str, task_id: str) -> list[EvidenceChunk]:
        ...

    @abstractmethod
    def save_claim(self, run_id: str, claim: Claim) -> None:
        ...

    @abstractmethod
    def get_all_claims(self, run_id: str) -> list[Claim]:
        ...

    @abstractmethod
    def save_conflict(
        self,
        run_id: str,
        conflict_id: str,
        candidate: ConflictCandidate,
        status: str = "pending",
    ) -> None:
        ...

    @abstractmethod
    def save_resolution(self, run_id: str, resolution: ConflictResolution) -> None:
        ...

    @abstractmethod
    def get_unresolved_conflicts(self, run_id: str) -> list[ConflictCandidate]:
        ...

    @abstractmethod
    def save_evaluation(
        self,
        run_id: str,
        evaluation: RunEvaluation,
        iteration: int,
    ) -> None:
        ...

    @abstractmethod
    def get_latest_evaluation(self, run_id: str) -> RunEvaluation | None:
        ...

    @abstractmethod
    def get_best_evaluation(self, run_id: str) -> RunEvaluation | None:
        """Return the evaluation with the highest aggregate score for this run."""

    @abstractmethod
    def get_resolutions(self, run_id: str) -> list[ConflictResolution]:
        ...

    @abstractmethod
    def save_section(self, run_id: str, section_id: str, section: ReportSection) -> None:
        ...

    @abstractmethod
    def get_sections(self, run_id: str) -> list[ReportSection]:
        ...

    @abstractmethod
    def load_resume_state(self, run_id: str) -> ResumeState:
        ...

    @abstractmethod
    def close(self) -> None:
        ...


@contextmanager
def langgraph_checkpointer(db_path: str) -> Iterator[object]:
    """Yield a LangGraph SqliteSaver using the same DB file as ARIA memory."""
    from langgraph.checkpoint.sqlite import SqliteSaver

    with SqliteSaver.from_conn_string(db_path) as saver:
        yield saver
