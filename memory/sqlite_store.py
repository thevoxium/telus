"""SQLite memory implementation (Phase 2)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from schemas.conflict import Claim, ConflictCandidate, ConflictResolution
from schemas.evaluation import RunEvaluation
from schemas.report import ReportSection
from schemas.retrieval import EvidenceChunk, RetrievalResult
from schemas.task import Task, TaskStatus

from memory.models import ResumeState, RunRecord, RunStatus
from memory.store import MemoryStore

_TERMINAL_STATUSES = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.SKIPPED,
    }
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    query TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    PRIMARY KEY (run_id, task_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS retrievals (
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    url TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, chunk_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_retrievals_run_url
    ON retrievals (run_id, url);

CREATE TABLE IF NOT EXISTS claims (
    run_id TEXT NOT NULL,
    claim_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, claim_key),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conflicts (
    run_id TEXT NOT NULL,
    conflict_id TEXT NOT NULL,
    status TEXT NOT NULL,
    resolution_json TEXT,
    candidate_json TEXT NOT NULL,
    PRIMARY KEY (run_id, conflict_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS evaluations (
    run_id TEXT NOT NULL,
    iteration INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, iteration),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS report_sections (
    run_id TEXT NOT NULL,
    section_id TEXT NOT NULL,
    markdown TEXT NOT NULL,
    confidence REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (run_id, section_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
"""


def normalize_url(url: str) -> str:
    """Normalize URLs for deduplication (scheme/host/path, no fragment)."""
    url = url.strip()
    if not url:
        return url
    parsed = urlparse(url)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def default_db_path() -> str:
    import os

    return os.getenv("ARIA_DB_PATH", "./outputs/aria_state.db")


class SQLiteMemoryStore(MemoryStore):
    """Thread-safe SQLite store with WAL journaling."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        path = Path(db_path or default_db_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        cur = self._conn.execute(sql, params)
        self._conn.commit()
        return cur

    def _fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        return self._conn.execute(sql, params).fetchone()

    def _fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        return self._conn.execute(sql, params).fetchall()

    def create_run(
        self,
        run_id: str,
        query: str,
        status: RunStatus = RunStatus.PENDING,
    ) -> RunRecord:
        created_at = datetime.now(timezone.utc)
        record = RunRecord(
            run_id=run_id,
            query=query,
            status=status,
            created_at=created_at,
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (run_id, query, status, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    query = excluded.query,
                    status = excluded.status
                """,
                (
                    run_id,
                    query,
                    status.value,
                    created_at.isoformat(),
                ),
            )
            self._conn.commit()
        return record

    def get_run(self, run_id: str) -> RunRecord | None:
        with self._lock:
            row = self._fetchone(
                "SELECT run_id, query, status, created_at FROM runs WHERE run_id = ?",
                (run_id,),
            )
        if row is None:
            return None
        return RunRecord(
            run_id=row["run_id"],
            query=row["query"],
            status=RunStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def list_runs(self, *, limit: int = 100) -> list[RunRecord]:
        with self._lock:
            rows = self._fetchall(
                """
                SELECT run_id, query, status, created_at FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (max(1, limit),),
            )
        return [
            RunRecord(
                run_id=row["run_id"],
                query=row["query"],
                status=RunStatus(row["status"]),
                created_at=datetime.fromisoformat(row["created_at"]),
            )
            for row in rows
        ]

    def update_run_status(self, run_id: str, status: RunStatus) -> None:
        with self._lock:
            self._execute(
                "UPDATE runs SET status = ? WHERE run_id = ?",
                (status.value, run_id),
            )

    def save_task(self, run_id: str, task: Task) -> None:
        payload = task.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO tasks (run_id, task_id, payload_json, status)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, task_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    status = excluded.status
                """,
                (run_id, task.id, payload, task.status.value),
            )
            self._conn.commit()

    def update_task_status(self, run_id: str, task_id: str, status: TaskStatus) -> None:
        with self._lock:
            row = self._fetchone(
                "SELECT payload_json FROM tasks WHERE run_id = ? AND task_id = ?",
                (run_id, task_id),
            )
            if row is None:
                raise KeyError(f"task not found: {task_id!r} for run {run_id!r}")
            task = Task.model_validate_json(row["payload_json"])
            task = task.model_copy(update={"status": status})
            self._conn.execute(
                """
                UPDATE tasks SET payload_json = ?, status = ?
                WHERE run_id = ? AND task_id = ?
                """,
                (task.model_dump_json(), status.value, run_id, task_id),
            )
            self._conn.commit()

    def get_task(self, run_id: str, task_id: str) -> Task | None:
        with self._lock:
            row = self._fetchone(
                "SELECT payload_json FROM tasks WHERE run_id = ? AND task_id = ?",
                (run_id, task_id),
            )
        if row is None:
            return None
        return Task.model_validate_json(row["payload_json"])

    def get_tasks(self, run_id: str) -> list[Task]:
        with self._lock:
            rows = self._fetchall(
                """
                SELECT payload_json FROM tasks
                WHERE run_id = ?
                ORDER BY task_id
                """,
                (run_id,),
            )
        return [Task.model_validate_json(r["payload_json"]) for r in rows]

    def get_ready_tasks(self, run_id: str) -> list[Task]:
        tasks = self.get_tasks(run_id)
        if not tasks:
            return []

        completed = {
            t.id
            for t in tasks
            if t.status == TaskStatus.COMPLETED
        }
        ready: list[Task] = []
        for task in tasks:
            if task.status in _TERMINAL_STATUSES or task.status == TaskStatus.RUNNING:
                continue
            if task.id in completed:
                continue
            if all(dep in completed for dep in task.dependencies):
                ready.append(task)
        return ready

    def url_already_retrieved(self, run_id: str, url: str) -> bool:
        normalized = normalize_url(url)
        with self._lock:
            row = self._fetchone(
                "SELECT 1 FROM retrievals WHERE run_id = ? AND url = ? LIMIT 1",
                (run_id, normalized),
            )
        return row is not None

    def save_retrieval(self, run_id: str, result: RetrievalResult) -> int:
        saved = 0
        with self._lock:
            existing_urls = {
                normalize_url(row["url"])
                for row in self._fetchall(
                    "SELECT DISTINCT url FROM retrievals WHERE run_id = ?",
                    (run_id,),
                )
            }
            batch_urls: set[str] = set()
            for chunk in result.chunks:
                url = normalize_url(chunk.source_url)
                if url in existing_urls and url not in batch_urls:
                    continue
                payload = chunk.model_dump_json()
                try:
                    self._conn.execute(
                        """
                        INSERT INTO retrievals
                            (run_id, task_id, url, chunk_id, payload_json)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (run_id, result.task_id, url, chunk.chunk_id, payload),
                    )
                    saved += 1
                    batch_urls.add(url)
                    existing_urls.add(url)
                except sqlite3.IntegrityError:
                    continue
            self._conn.commit()
        return saved

    def get_retrievals_for_task(self, run_id: str, task_id: str) -> list[EvidenceChunk]:
        with self._lock:
            rows = self._fetchall(
                """
                SELECT payload_json FROM retrievals
                WHERE run_id = ? AND task_id = ?
                ORDER BY chunk_id
                """,
                (run_id, task_id),
            )
        return [EvidenceChunk.model_validate_json(r["payload_json"]) for r in rows]

    def save_claim(self, run_id: str, claim: Claim) -> None:
        claim_key = (
            f"{claim.task_id}:{claim.evidence_chunk_id}:"
            f"{hash(claim.text.strip().lower()) & 0xFFFFFFFF:08x}"
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO claims (run_id, claim_key, payload_json)
                VALUES (?, ?, ?)
                ON CONFLICT(run_id, claim_key) DO UPDATE SET
                    payload_json = excluded.payload_json
                """,
                (run_id, claim_key, claim.model_dump_json()),
            )
            self._conn.commit()

    def get_all_claims(self, run_id: str) -> list[Claim]:
        with self._lock:
            rows = self._fetchall(
                "SELECT payload_json FROM claims WHERE run_id = ? ORDER BY claim_key",
                (run_id,),
            )
        return [Claim.model_validate_json(r["payload_json"]) for r in rows]

    def save_conflict(
        self,
        run_id: str,
        conflict_id: str,
        candidate: ConflictCandidate,
        status: str = "pending",
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conflicts
                    (run_id, conflict_id, status, resolution_json, candidate_json)
                VALUES (?, ?, ?, NULL, ?)
                ON CONFLICT(run_id, conflict_id) DO UPDATE SET
                    status = excluded.status,
                    candidate_json = excluded.candidate_json
                """,
                (run_id, conflict_id, status, candidate.model_dump_json()),
            )
            self._conn.commit()

    def save_resolution(self, run_id: str, resolution: ConflictResolution) -> None:
        candidate = ConflictCandidate(
            claim_a=resolution.claim_a,
            claim_b=resolution.claim_b,
            similarity_reason="resolved by critique",
        )
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conflicts
                    (run_id, conflict_id, status, resolution_json, candidate_json)
                VALUES (?, ?, 'resolved', ?, ?)
                ON CONFLICT(run_id, conflict_id) DO UPDATE SET
                    status = 'resolved',
                    resolution_json = excluded.resolution_json,
                    candidate_json = excluded.candidate_json
                """,
                (
                    run_id,
                    resolution.conflict_id,
                    resolution.model_dump_json(),
                    candidate.model_dump_json(),
                ),
            )
            self._conn.commit()

    def get_unresolved_conflicts(self, run_id: str) -> list[ConflictCandidate]:
        with self._lock:
            rows = self._fetchall(
                """
                SELECT candidate_json FROM conflicts
                WHERE run_id = ? AND status != 'resolved'
                ORDER BY conflict_id
                """,
                (run_id,),
            )
        return [
            ConflictCandidate.model_validate_json(r["candidate_json"]) for r in rows
        ]

    def save_evaluation(
        self,
        run_id: str,
        evaluation: RunEvaluation,
        iteration: int,
    ) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO evaluations (run_id, iteration, payload_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id, iteration) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    created_at = excluded.created_at
                """,
                (run_id, iteration, evaluation.model_dump_json(), created_at),
            )
            self._conn.commit()

    def get_latest_evaluation(self, run_id: str) -> RunEvaluation | None:
        with self._lock:
            row = self._fetchone(
                """
                SELECT payload_json FROM evaluations
                WHERE run_id = ?
                ORDER BY iteration DESC
                LIMIT 1
                """,
                (run_id,),
            )
        if row is None:
            return None
        return RunEvaluation.model_validate_json(row["payload_json"])

    def get_best_evaluation(self, run_id: str) -> RunEvaluation | None:
        with self._lock:
            rows = self._fetchall(
                "SELECT payload_json FROM evaluations WHERE run_id = ?",
                (run_id,),
            )
        if not rows:
            return None
        evaluations = [
            RunEvaluation.model_validate_json(r["payload_json"]) for r in rows
        ]
        return max(evaluations, key=lambda e: e.aggregate)

    def get_resolutions(self, run_id: str) -> list[ConflictResolution]:
        with self._lock:
            rows = self._fetchall(
                """
                SELECT resolution_json FROM conflicts
                WHERE run_id = ? AND resolution_json IS NOT NULL
                ORDER BY conflict_id
                """,
                (run_id,),
            )
        out: list[ConflictResolution] = []
        for row in rows:
            if row["resolution_json"]:
                out.append(
                    ConflictResolution.model_validate_json(row["resolution_json"])
                )
        return out

    def save_section(self, run_id: str, section_id: str, section: ReportSection) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO report_sections
                    (run_id, section_id, markdown, confidence, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id, section_id) DO UPDATE SET
                    markdown = excluded.markdown,
                    confidence = excluded.confidence,
                    payload_json = excluded.payload_json
                """,
                (
                    run_id,
                    section_id,
                    section.markdown_body,
                    section.section_confidence,
                    section.model_dump_json(),
                ),
            )
            self._conn.commit()

    def get_sections(self, run_id: str) -> list[ReportSection]:
        with self._lock:
            rows = self._fetchall(
                """
                SELECT payload_json FROM report_sections
                WHERE run_id = ?
                ORDER BY section_id
                """,
                (run_id,),
            )
        return [ReportSection.model_validate_json(r["payload_json"]) for r in rows]

    def load_resume_state(self, run_id: str) -> ResumeState:
        run = self.get_run(run_id)
        if run is None:
            raise KeyError(f"run not found: {run_id!r}")
        tasks = self.get_tasks(run_id)
        sections = [s.title for s in self.get_sections(run_id)]
        return ResumeState(run=run, tasks=tasks, sections=sections)


def open_memory_store(db_path: str | Path | None = None) -> SQLiteMemoryStore:
    """Factory used by CLI and tests."""
    return SQLiteMemoryStore(db_path=db_path)
