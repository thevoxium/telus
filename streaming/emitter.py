"""Stream ReportSection events to stdout and partial markdown (Phase 5)."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from schemas.report import ReportSection

OUTPUTS_DIR = Path("./outputs")
PROGRESS_LOG_NAME = "progress.log"


def progress_log_path(run_id: str, outputs_dir: Path | None = None) -> Path:
    return (outputs_dir or OUTPUTS_DIR) / run_id / PROGRESS_LOG_NAME


def read_progress_log(path: Path, offset: int = 0) -> tuple[list[str], int]:
    """Return new complete lines from *path* after byte *offset* and the new offset."""
    if not path.is_file():
        return [], 0
    size = path.stat().st_size
    if offset >= size:
        return [], offset
    with path.open("rb") as handle:
        handle.seek(offset)
        data = handle.read()
    text = data.decode("utf-8", errors="replace")
    if not text:
        return [], offset
    at_eof = offset + len(data) >= size
    if not at_eof and not text.endswith("\n"):
        last_nl = text.rfind("\n")
        if last_nl == -1:
            return [], offset
        text = text[: last_nl + 1]
        new_offset = offset + len(text.encode("utf-8"))
    else:
        new_offset = offset + len(data)
    return text.splitlines(), new_offset


class StreamEmitter:
    """Emit completed sections to stdout and append to report.partial.md."""

    def __init__(self, run_id: str, outputs_dir: Path | None = None) -> None:
        self.run_id = run_id
        self._outputs_dir = outputs_dir or OUTPUTS_DIR
        self.run_dir = self._outputs_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.partial_path = self.run_dir / "report.partial.md"
        self.progress_path = self.run_dir / PROGRESS_LOG_NAME
        self._log_lock = threading.Lock()
        if not self.partial_path.exists():
            self.partial_path.write_text(
                f"# ARIA Research Report (partial)\n\n**run_id:** `{run_id}`\n\n",
                encoding="utf-8",
            )

    def _append_progress_line(self, line: str) -> None:
        with self._log_lock:
            with self.progress_path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                if not line.endswith("\n"):
                    handle.write("\n")

    def emit_section(self, section: ReportSection) -> None:
        """Print section to stdout and append to partial report file."""
        block = f"--- SECTION: {section.title} ---\n{section.markdown_body}\n"
        print(block, flush=True)
        with self.partial_path.open("a", encoding="utf-8") as f:
            f.write(f"\n## {section.title}\n\n{section.markdown_body}\n")
        self.emit_status(f"--- SECTION: {section.title} ---")

    def emit_status(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[aria:{self.run_id}] {ts} {message}"
        print(line, flush=True)
        self._append_progress_line(line)
