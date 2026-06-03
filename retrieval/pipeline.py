"""End-to-end retrieval pipeline: HyDE, search, fetch, chunk, FAISS, rerank."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from schemas.retrieval import EvidenceChunk, RetrievalRequest, RetrievalResult

from retrieval.chunking import DocumentChunk, chunk_text, content_fingerprint
from retrieval.embeddings import ChunkVectorIndex
from retrieval.fetch import FetchedPage, fetch_page
from retrieval.hyde import build_search_queries, generate_hyde, generate_sub_query
from retrieval.reranker import RankedChunk, rerank_chunks, retrieval_confidence_from_scores
from retrieval.search import SearchHit, normalize_url, search_web

DEFAULT_MAX_URLS = int(os.getenv("MAX_RETRIEVAL_URLS", "5"))
CONFIDENCE_THRESHOLD = 6.0
RECALL_K = 20
RERANK_TOP_K = 5


@dataclass
class PipelineConfig:
    run_id: str
    max_urls: int = DEFAULT_MAX_URLS
    allow_iterative: bool = True
    iterative_done: bool = False
    confidence_threshold: float = CONFIDENCE_THRESHOLD
    recall_k: int = RECALL_K
    rerank_top_k: int = RERANK_TOP_K


@dataclass
class _PipelineState:
    seen_urls: set[str] = field(default_factory=set)
    seen_fingerprints: set[str] = field(default_factory=set)
    all_chunks: list[DocumentChunk] = field(default_factory=list)
    hyde_hypothesis: str | None = None
    queries_used: list[str] = field(default_factory=list)


def _primary_query(request: RetrievalRequest) -> str:
    task = request.task
    return f"{task.title}. {task.description}".strip()


def _blocked_urls(request: RetrievalRequest) -> set[str]:
    return {normalize_url(u) for u in request.avoid_urls}


def _ingest_hits(
    hits: list[SearchHit],
    *,
    run_id: str,
    task_id: str,
    fetch_fn,
    state: _PipelineState,
) -> None:
    for hit in hits:
        try:
            page: FetchedPage = fetch_fn(hit.url, run_id)
        except Exception:
            if not hit.snippet.strip():
                continue
            page = FetchedPage(url=hit.url, title=hit.title, text=hit.snippet)

        for dc in chunk_text(
            page.text,
            source_url=page.url,
            source_title=page.title or hit.title,
            task_id=task_id,
        ):
            fp = content_fingerprint(dc.source_url, dc.text)
            if fp in state.seen_fingerprints:
                continue
            state.seen_fingerprints.add(fp)
            state.all_chunks.append(dc)


def _search_round(
    queries: list[str],
    *,
    num_per_query: int,
    avoid: set[str],
    state: _PipelineState,
    max_urls: int,
    search_fn,
) -> list[SearchHit]:
    hits: list[SearchHit] = []
    for q in queries:
        if len(state.seen_urls) >= max_urls:
            break
        state.queries_used.append(q)
        batch = search_fn(
            q,
            num=num_per_query,
            avoid_urls=list(avoid | state.seen_urls),
        )
        for hit in batch:
            url = normalize_url(hit.url)
            if url in state.seen_urls or url in avoid:
                continue
            state.seen_urls.add(url)
            hits.append(hit)
            if len(state.seen_urls) >= max_urls:
                break
    return hits


def _vector_search(
    query: str,
    chunks: list[DocumentChunk],
    *,
    recall_k: int,
) -> list[tuple[DocumentChunk, float]]:
    index = ChunkVectorIndex()
    index.add_chunks(chunks)
    return [(s.chunk, s.embedding_score) for s in index.search(query, k=recall_k)]


def _to_evidence(ranked: list[RankedChunk], task_id: str) -> list[EvidenceChunk]:
    return [
        EvidenceChunk(
            task_id=task_id,
            chunk_id=r.chunk.chunk_id,
            text=r.chunk.text,
            source_url=r.chunk.source_url,
            source_title=r.chunk.source_title,
            embedding_score=r.embedding_score,
            rerank_score=r.rerank_score,
            retrieval_confidence=r.retrieval_confidence,
        )
        for r in ranked
    ]


def run_retrieval_pipeline(
    request: RetrievalRequest,
    config: PipelineConfig,
    *,
    llm=None,
    search_fn=search_web,
    fetch_fn=fetch_page,
    hyde_fn=generate_hyde,
    sub_query_fn=generate_sub_query,
    reranker=None,
) -> RetrievalResult:
    """
    Execute the Phase 3 retrieval stack for one task.

    Injectable dependencies support unit tests without network or heavy models.
    """
    from streaming.progress import log

    state = _PipelineState()
    task = request.task
    primary = _primary_query(request)
    avoid = _blocked_urls(request)
    max_urls = min(config.max_urls, DEFAULT_MAX_URLS)

    log(f"Task [{task.id}] {task.title!r}: starting retrieval (max_urls={max_urls})")

    hyde: str | None = None
    if llm is not None:
        try:
            log(f"Task [{task.id}]: generating HyDE hypothesis (Groq)...")
            hyde = hyde_fn(task, llm)
            state.hyde_hypothesis = hyde
            log(f"Task [{task.id}]: HyDE ready ({len(hyde or '')} chars)")
        except Exception:
            hyde = None
            log(f"Task [{task.id}]: HyDE skipped (generation failed)")

    search_queries = build_search_queries(primary, hyde)
    log(f"Task [{task.id}]: {len(search_queries)} search query/queries prepared")
    per_query = max(2, (max_urls + len(search_queries) - 1) // max(len(search_queries), 1))

    hits = _search_round(
        search_queries,
        num_per_query=per_query,
        avoid=avoid,
        state=state,
        max_urls=max_urls,
        search_fn=search_fn,
    )
    log(f"Task [{task.id}]: ingesting {len(hits)} search hit(s) (fetch + chunk)...")
    _ingest_hits(
        hits,
        run_id=config.run_id,
        task_id=task.id,
        fetch_fn=fetch_fn,
        state=state,
    )
    log(f"Task [{task.id}]: {len(state.all_chunks)} chunk(s) after first pass")

    if not state.all_chunks:
        return RetrievalResult(
            task_id=task.id,
            query_used=primary,
            hyde_hypothesis=state.hyde_hypothesis,
            chunks=[],
        )

    log(f"Task [{task.id}]: embedding + FAISS recall (k={config.recall_k})...")
    candidates = _vector_search(primary, state.all_chunks, recall_k=config.recall_k)
    log(f"Task [{task.id}]: cross-encoder rerank -> top {config.rerank_top_k}...")
    ranked = rerank_chunks(
        primary,
        candidates,
        top_k=config.rerank_top_k,
        recall_k=config.recall_k,
        reranker=reranker,
    )
    confidence = (
        ranked[0].retrieval_confidence
        if ranked
        else retrieval_confidence_from_scores([])
    )

    if (
        config.allow_iterative
        and not config.iterative_done
        and confidence < config.confidence_threshold
        and llm is not None
        and len(state.seen_urls) < max_urls
    ):
        interim = _to_evidence(ranked, task.id)
        try:
            sub_q = sub_query_fn(task, primary, interim, llm)
        except Exception:
            sub_q = ""

        if sub_q:
            log(f"Task [{task.id}]: iterative retrieval (confidence {confidence:.1f} < {config.confidence_threshold})")
            log(f"Task [{task.id}]: sub-query: {sub_q[:70]}...")
            extra = _search_round(
                [sub_q],
                num_per_query=per_query,
                avoid=avoid,
                state=state,
                max_urls=max_urls,
                search_fn=search_fn,
            )
            _ingest_hits(
                extra,
                run_id=config.run_id,
                task_id=task.id,
                fetch_fn=fetch_fn,
                state=state,
            )
            if state.all_chunks:
                candidates = _vector_search(
                    primary, state.all_chunks, recall_k=config.recall_k
                )
                ranked = rerank_chunks(
                    primary,
                    candidates,
                    top_k=config.rerank_top_k,
                    recall_k=config.recall_k,
                    reranker=reranker,
                )

    query_used = state.queries_used[0] if state.queries_used else primary
    final_conf = ranked[0].retrieval_confidence if ranked else 0.0
    log(
        f"Task [{task.id}]: retrieval done — {len(ranked)} chunk(s), "
        f"confidence={final_conf:.1f}"
    )
    return RetrievalResult(
        task_id=task.id,
        query_used=query_used,
        hyde_hypothesis=state.hyde_hypothesis,
        chunks=_to_evidence(ranked, task.id),
    )
