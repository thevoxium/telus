"""Memory layer row / summary models (Phase 2)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from schemas.task import Task, TaskStatus


class RunStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunRecord(BaseModel):
    run_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    status: RunStatus = RunStatus.PENDING
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
    )


class StoredConflict(BaseModel):
    conflict_id: str = Field(..., min_length=1)
    run_id: str = Field(..., min_length=1)
    status: str = Field(default="pending")
    candidate_json: str = ""
    resolution_json: str | None = None


class ResumeState(BaseModel):
    """Snapshot loaded when resuming a run."""

    run: RunRecord
    tasks: list[Task]
    sections: list[str] = Field(
        default_factory=list,
        description="Section titles already persisted",
    )
