"""HyDE and sub-query generation for retrieval (Phase 3)."""

from __future__ import annotations

from schemas.retrieval import EvidenceChunk
from schemas.task import Task

from llm.groq_client import GroqClient
from retrieval.search import clamp_query

_HYDE_SYSTEM = """You write a concise hypothetical research passage that would appear in an \
authoritative source answering the sub-task. Use factual tone; do not cite sources or say \
"hypothetically". Output only the passage: 2-3 short sentences, under 80 words total."""

_SUBQUERY_SYSTEM = """You generate a single focused web search query to fill gaps in evidence. \
Output only the query string (no quotes), under 20 words."""


def generate_hyde(task: Task, llm: GroqClient) -> str:
    """LLM-generated hypothetical document for HyDE retrieval."""
    user = f"Sub-task title: {task.title}\nDescription: {task.description}"
    text = llm.complete_text(_HYDE_SYSTEM, user, temperature=0.3)
    return text.strip()


def generate_sub_query(
    task: Task,
    query: str,
    existing_chunks: list[EvidenceChunk],
    llm: GroqClient,
) -> str:
    """Generate one sub-query targeting missing aspects (iterative retrieval)."""
    excerpts = "\n---\n".join(c.text[:300] for c in existing_chunks[:5])
    user = (
        f"Sub-task: {task.title}\n"
        f"Description: {task.description}\n"
        f"Primary query: {query}\n\n"
        f"Evidence already collected:\n{excerpts or '(none)'}\n\n"
        "What important aspect is still missing? Return one search query."
    )
    return llm.complete_text(_SUBQUERY_SYSTEM, user, temperature=0.2).strip()


def build_search_queries(
    primary_query: str,
    hyde: str | None,
) -> list[str]:
    """
    Up to three Tavily queries: original, hyde-only, and combined.

    Empty hyde yields only the primary query.
    """
    primary = clamp_query(primary_query.strip())
    queries: list[str] = [primary]
    if hyde and hyde.strip():
        # Use a compact HyDE excerpt for search (full passage can exceed Tavily limits).
        hyde_q = clamp_query(hyde.strip(), max_length=250)
        if hyde_q and hyde_q not in queries:
            queries.append(hyde_q)
        combined = clamp_query(f"{primary} {hyde_q}")
        if combined not in queries:
            queries.append(combined)
    return queries[:3]
