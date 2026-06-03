"""ARIA CLI entrypoint."""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

from agents.orchestrator import run_aria_pipeline
from agents.report_builder import build_dry_run_report, write_run_outputs
from memory import RunStatus, open_memory_store

load_dotenv()

OUTPUTS_DIR = Path("./outputs")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aria",
        description="ARIA - Adaptive Research Intelligence Agent",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        help="Research question to investigate",
    )
    parser.add_argument(
        "--resume",
        type=str,
        metavar="RUN_ID",
        help="Resume a previous run from SQLite checkpoint",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate setup and print run plan without calling external APIs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.resume:
        run_id = args.resume
    else:
        run_id = uuid.uuid4().hex[:12]

    if not args.query and not args.resume:
        parser.print_help()
        return 0

    print(f"run_id={run_id}")

    store = open_memory_store(os.getenv("ARIA_DB_PATH", "./outputs/aria_state.db"))
    try:
        if args.resume:
            try:
                state = store.load_resume_state(run_id)
            except KeyError:
                print(f"error: no run found for resume id {run_id!r}", file=sys.stderr)
                return 2
            query = state.run.query
            print(f"resumed query={query!r}")
            print(f"tasks={len(state.tasks)} sections={len(state.sections)}")
            for task in state.tasks:
                print(f"  task {task.id}: {task.status.value} - {task.title}")
        elif args.query:
            store.create_run(run_id, args.query, status=RunStatus.PENDING)
            query = args.query
        else:
            query = ""

        if args.dry_run:
            print(f"[dry-run] query={query!r}")
            print("[dry-run] Skipping Groq, Tavily, FAISS, and graph execution.")
            _write_stub_report(run_id, query)
            return 0

        report = run_aria_pipeline(
            run_id,
            query,
            store,
            resume=bool(args.resume),
        )
        print(f"aggregate_score={report.evaluation.aggregate:.2f}")
        print(f"passed={report.evaluation.passed}")
        print(f"outputs/{run_id}/report.md")
        return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        store.update_run_status(run_id, RunStatus.FAILED)
        return 1
    finally:
        store.close()


def _write_stub_report(run_id: str, query: str) -> None:
    report = build_dry_run_report(query)
    report_path, eval_path = write_run_outputs(
        run_id,
        report,
        outputs_dir=OUTPUTS_DIR,
        query=query,
        termination_reason="dry_run",
    )
    print(f"Wrote {report_path}")
    print(f"Wrote {eval_path}")


if __name__ == "__main__":
    raise SystemExit(main())
