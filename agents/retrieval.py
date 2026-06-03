"""Retrieval agent - HyDE, search, FAISS, rerank pipeline with memory (Phase 3-4)."""

from __future__ import annotations

import hashlib

from memory.store import MemoryStore
from retrieval.search import normalize_url
from schemas.retrieval import EvidenceChunk, RetrievalRequest, RetrievalResult

from llm.groq_client import GroqClient, get_groq_client
from retrieval.hyde import generate_hyde, generate_sub_query
from retrieval.pipeline import PipelineConfig, run_retrieval_pipeline


def retrieval_query_hash(request: RetrievalRequest) -> str:
    """Stable fingerprint for cache hits on task re-runs."""
    task = request.task
    payload = (
        f"{task.id}|{task.title}|{task.description}|"
        f"{request.budget_tokens}|{task.retry_count}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _primary_query(request: RetrievalRequest) -> str:
    task = request.task
    return f"{task.title}. {task.description}".strip()


def _avoid_urls_from_memory(memory: MemoryStore, run_id: str) -> list[str]:
    """Collect URLs already retrieved anywhere in this run."""
    urls: set[str] = set()
    for task in memory.get_tasks(run_id):
        for chunk in memory.get_retrievals_for_task(run_id, task.id):
            urls.add(normalize_url(chunk.source_url))
    return sorted(urls)


def _cached_result_if_valid(
    memory: MemoryStore,
    run_id: str,
    request: RetrievalRequest,
    *,
    force_refresh: bool,
) -> RetrievalResult | None:
    """Return persisted chunks when the task config is unchanged (retry_count == 0)."""
    if force_refresh or request.task.retry_count > 0:
        return None
    chunks = memory.get_retrievals_for_task(run_id, request.task.id)
    if not chunks:
        return None
    return RetrievalResult(
        task_id=request.task.id,
        query_used=_primary_query(request),
        hyde_hypothesis=None,
        chunks=chunks,
    )


def run_retrieval(
    request: RetrievalRequest,
    run_id: str,
    *,
    llm: GroqClient | None = None,
    allow_iterative: bool = True,
    iterative_done: bool = False,
    max_urls: int | None = None,
) -> RetrievalResult:
    """Run the full retrieval pipeline for a task (no memory)."""
    client = llm or get_groq_client(run_id=run_id, agent_name="retrieval")
    config = PipelineConfig(
        run_id=run_id,
        allow_iterative=allow_iterative,
        iterative_done=iterative_done,
    )
    if max_urls is not None:
        config.max_urls = max_urls

    return run_retrieval_pipeline(request, config, llm=client)


def run_retrieval_with_memory(
    request: RetrievalRequest,
    run_id: str,
    memory: MemoryStore,
    *,
    llm: GroqClient | None = None,
    allow_iterative: bool = True,
    iterative_done: bool = False,
    max_urls: int | None = None,
    force_refresh: bool = False,
) -> RetrievalResult:
    """
    Retrieval with SQLite-backed URL dedup and chunk cache on identical query hash.

    Skips network pipeline when cached chunks exist for the same task configuration.
    """
    cached = _cached_result_if_valid(
        memory, run_id, request, force_refresh=force_refresh
    )
    if cached is not None:
        return cached

    memory_urls = _avoid_urls_from_memory(memory, run_id)
    merged_avoid = sorted(
        {normalize_url(u) for u in request.avoid_urls} | set(memory_urls)
    )
    enriched = request.model_copy(update={"avoid_urls": merged_avoid})

    result = run_retrieval(
        enriched,
        run_id,
        llm=llm,
        allow_iterative=allow_iterative,
        iterative_done=iterative_done,
        max_urls=max_urls,
    )
    memory.save_retrieval(run_id, result)
    return result


__all__ = [
    "generate_hyde",
    "generate_sub_query",
    "retrieval_query_hash",
    "run_retrieval",
    "run_retrieval_with_memory",
    "run_retrieval_pipeline",
    "PipelineConfig",
]
