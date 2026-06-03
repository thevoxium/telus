"""FastAPI server: chat UI + REST API over the ARIA research pipeline."""

from __future__ import annotations

import json
import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agents.orchestrator import run_aria_pipeline
from agents.report_builder import OUTPUTS_DIR, render_report_markdown
from llm.groq_client import shutdown_shared_llm_client
from memory import RunStatus, open_memory_store
from memory.models import RunRecord
from memory.store import MemoryStore
from streaming.emitter import read_progress_log

load_dotenv()

logger = logging.getLogger("aria.api")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
STATIC_DIR = WEB_DIR / "static"

_store: MemoryStore | None = None
_store_lock = threading.Lock()


def _get_store() -> MemoryStore:
    """Reuse one SQLite connection for API polling (avoids FD churn)."""
    global _store
    with _store_lock:
        if _store is None:
            _store = open_memory_store(_db_path())
        return _store


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    _outputs_dir().mkdir(parents=True, exist_ok=True)
    Path(_db_path()).parent.mkdir(parents=True, exist_ok=True)
    yield
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
            _store = None
    shutdown_shared_llm_client()


app = FastAPI(
    title="ARIA",
    description="Adaptive Research Intelligence Agent — web interface",
    version="0.1.0",
    lifespan=_lifespan,
)


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=8000)


class RunSummary(BaseModel):
    run_id: str
    query: str
    status: str
    created_at: str


class RunDetail(RunSummary):
    report_markdown: str | None = None
    partial_markdown: str | None = None
    evaluation: dict[str, Any] | None = None
    aggregate_score: float | None = None
    passed: bool | None = None


class ProgressLogResponse(BaseModel):
    lines: list[str]
    offset: int


def _db_path() -> str:
    return os.getenv("ARIA_DB_PATH", "./outputs/aria_state.db")


def _outputs_dir() -> Path:
    return Path(os.getenv("ARIA_OUTPUTS_DIR", str(OUTPUTS_DIR)))


def _run_to_summary(record: RunRecord) -> RunSummary:
    return RunSummary(
        run_id=record.run_id,
        query=record.query,
        status=record.status.value,
        created_at=record.created_at.isoformat(),
    )


def _read_text(path: Path) -> str | None:
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return None


def _read_evaluation(run_dir: Path) -> dict[str, Any] | None:
    eval_path = run_dir / "evaluation.json"
    if not eval_path.is_file():
        return None
    try:
        return json.loads(eval_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _build_run_detail(record: RunRecord, store) -> RunDetail:
    run_dir = _outputs_dir() / record.run_id
    report_md = _read_text(run_dir / "report.md")
    partial_md = _read_text(run_dir / "report.partial.md")
    eval_payload = _read_evaluation(run_dir)

    aggregate: float | None = None
    passed: bool | None = None
    if eval_payload and "evaluation" in eval_payload:
        ev = eval_payload["evaluation"]
        aggregate = ev.get("aggregate")
        passed = ev.get("passed")
    else:
        latest = store.get_latest_evaluation(record.run_id)
        if latest is not None:
            aggregate = latest.aggregate
            passed = latest.passed
            eval_payload = {"evaluation": latest.model_dump()}

    if report_md is None and record.status == RunStatus.COMPLETED:
        sections = store.get_sections(record.run_id)
        evaluation = store.get_best_evaluation(record.run_id) or store.get_latest_evaluation(
            record.run_id
        )
        if sections and evaluation is not None:
            from agents.report_builder import build_final_report

            report = build_final_report(
                record.query,
                sections,
                store.get_resolutions(record.run_id),
                evaluation,
                store.get_tasks(record.run_id),
            )
            report_md = render_report_markdown(
                report, tasks=store.get_tasks(record.run_id)
            )

    return RunDetail(
        **_run_to_summary(record).model_dump(),
        report_markdown=report_md,
        partial_markdown=partial_md,
        evaluation=eval_payload,
        aggregate_score=aggregate,
        passed=passed,
    )


def _execute_pipeline(run_id: str, query: str) -> None:
    store = open_memory_store(_db_path())
    try:
        run_aria_pipeline(run_id, query, store, resume=False)
    except Exception:
        logger.exception("Pipeline failed for run %s", run_id)
        try:
            store.update_run_status(run_id, RunStatus.FAILED)
        except Exception:
            logger.exception("Could not mark run %s as failed", run_id)
    finally:
        store.close()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/runs", response_model=list[RunSummary])
def list_runs(limit: int = 50) -> list[RunSummary]:
    records = _get_store().list_runs(limit=min(max(limit, 1), 200))
    return [_run_to_summary(r) for r in records]


@app.get("/api/runs/{run_id}/logs", response_model=ProgressLogResponse)
def get_run_logs(run_id: str, offset: int = 0) -> ProgressLogResponse:
    if _get_store().get_run(run_id) is None:
        raise HTTPException(status_code=404, detail="Run not found")

    log_path = _outputs_dir() / run_id / "progress.log"
    lines, new_offset = read_progress_log(log_path, max(0, offset))
    return ProgressLogResponse(lines=lines, offset=new_offset)


@app.get("/api/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str) -> RunDetail:
    store = _get_store()
    record = store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Run not found")
    return _build_run_detail(record, store)


@app.post("/api/chat", response_model=RunSummary)
def start_chat(body: ChatRequest, background_tasks: BackgroundTasks) -> RunSummary:
    query = body.query.strip()
    if len(query) < 3:
        raise HTTPException(status_code=400, detail="Query is too short")

    run_id = uuid.uuid4().hex[:12]
    store = _get_store()
    store.create_run(run_id, query, status=RunStatus.PENDING)
    record = store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=500, detail="Failed to create run")

    background_tasks.add_task(_execute_pipeline, run_id, query)
    return _run_to_summary(record)


@app.get("/")
def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path)


if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def main() -> None:
    import uvicorn

    host = os.getenv("ARIA_WEB_HOST", "127.0.0.1")
    port = int(os.getenv("ARIA_WEB_PORT", "8000"))
    uvicorn.run(
        "api.server:app",
        host=host,
        port=port,
        reload=os.getenv("ARIA_WEB_RELOAD", "0").strip() in ("1", "true", "yes"),
    )


if __name__ == "__main__":
    main()
