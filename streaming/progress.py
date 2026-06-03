"""Verbose progress logging to stdout (Phase 5+)."""

from __future__ import annotations

import os
import sys
import time
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from streaming.emitter import StreamEmitter

_emitter: ContextVar[StreamEmitter | None] = ContextVar("aria_progress_emitter", default=None)
_run_id: ContextVar[str] = ContextVar("aria_progress_run_id", default="")


def is_verbose() -> bool:
    """True unless ARIA_VERBOSE is 0, false, no, or off."""
    return os.getenv("ARIA_VERBOSE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def configure(*, emitter: StreamEmitter | None = None, run_id: str = "") -> None:
    """Bind run context for log() (called once per pipeline run)."""
    if emitter is not None:
        _emitter.set(emitter)
    if run_id:
        _run_id.set(run_id)


def log(message: str) -> None:
    """Print a timestamped status line immediately (flush=True)."""
    if not is_verbose():
        return
    run_id = _run_id.get() or "aria"
    emitter = _emitter.get()
    if emitter is not None:
        emitter.emit_status(message)
    else:
        ts = time.strftime("%H:%M:%S")
        line = f"[aria:{run_id}] {ts} {message}"
        print(line, flush=True)
        sys.stdout.flush()


def log_step(phase: str, detail: str = "") -> None:
    """Log a major pipeline phase."""
    if detail:
        log(f"=== {phase}: {detail} ===")
    else:
        log(f"=== {phase} ===")
