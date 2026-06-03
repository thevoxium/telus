#!/usr/bin/env python3
"""Manual Phase 3 check: retrieve evidence for a sub-task query.

Usage (from aria/):
  python scripts/run_retrieval_demo.py
  python scripts/run_retrieval_demo.py --query "attention bottlenecks"

Requires TAVILY_API_KEY and OPENROUTER_API_KEY in .env for live runs.
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from agents.retrieval import run_retrieval
from schemas.retrieval import RetrievalRequest
from schemas.task import Task, TaskStatus


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 retrieval demo")
    parser.add_argument(
        "--query",
        default="attention bottlenecks",
        help="Sub-task title / topic to retrieve",
    )
    parser.add_argument(
        "--description",
        default="Transformer attention complexity and limits for long-context reasoning.",
    )
    args = parser.parse_args()

    if not os.getenv("TAVILY_API_KEY"):
        print("error: TAVILY_API_KEY not set", file=sys.stderr)
        return 2
    if not (os.getenv("OPENROUTER_API_KEY") or os.getenv("GROQ_API_KEY")):
        print("error: OPENROUTER_API_KEY not set (needed for HyDE)", file=sys.stderr)
        return 2

    run_id = uuid.uuid4().hex[:12]
    task = Task(
        id="demo",
        title=args.query,
        description=args.description,
        status=TaskStatus.RUNNING,
    )
    request = RetrievalRequest(task=task, budget_tokens=8000)

    print(f"run_id={run_id} task={task.title!r}")
    result = run_retrieval(request, run_id, max_urls=int(os.getenv("MAX_RETRIEVAL_URLS", "5")))

    print(f"query_used={result.query_used!r}")
    print(f"hyde_hypothesis={ (result.hyde_hypothesis or '')[:120]}...")
    print(f"chunks={len(result.chunks)}")
    for i, chunk in enumerate(result.chunks, 1):
        print(f"\n--- chunk {i} (confidence={chunk.retrieval_confidence}) ---")
        print(f"source: {chunk.source_url}")
        print(chunk.text[:400] + ("..." if len(chunk.text) > 400 else ""))

    if not result.chunks:
        print("error: no evidence chunks retrieved", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
