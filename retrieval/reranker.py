"""CrossEncoder reranking (Phase 3)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from retrieval.chunking import DocumentChunk

DEFAULT_RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

_reranker_cache: dict[str, object] = {}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def retrieval_confidence_from_scores(scores: list[float]) -> float:
    """Map reranker scores to 0-10 confidence via sigmoid of top score gap."""
    if not scores:
        return 0.0
    if len(scores) == 1:
        return 10.0 * _sigmoid(scores[0])
    gap = scores[0] - scores[1]
    return round(10.0 * _sigmoid(gap), 2)


def _get_reranker(model_name: str | None = None):
    name = model_name or DEFAULT_RERANKER_MODEL
    if name not in _reranker_cache:
        from sentence_transformers import CrossEncoder

        from streaming.progress import log

        log(f"Loading reranker model: {name} ...")
        _reranker_cache[name] = CrossEncoder(name)
        log(f"Reranker model ready: {name}")
    return _reranker_cache[name]


def warmup_reranker(model_name: str | None = None) -> None:
    """Eager-load CrossEncoder before retrieval loop."""
    _get_reranker(model_name)


@dataclass
class RankedChunk:
    chunk: DocumentChunk
    embedding_score: float
    rerank_score: float
    retrieval_confidence: float


def rerank_chunks(
    query: str,
    candidates: list[tuple[DocumentChunk, float]],
    *,
    top_k: int = 5,
    recall_k: int = 20,
    model_name: str | None = None,
    reranker: object | None = None,
) -> list[RankedChunk]:
    """Rerank embedding recall candidates with CrossEncoder; return top_k."""
    if not candidates:
        return []

    pool = candidates[:recall_k]
    chunks = [c for c, _ in pool]
    embed_scores = {c.chunk_id: s for c, s in pool}

    model = reranker or _get_reranker(model_name)
    pairs = [(query, c.text) for c in chunks]
    raw_scores = model.predict(pairs)
    scored = sorted(
        zip(chunks, raw_scores, strict=True),
        key=lambda x: float(x[1]),
        reverse=True,
    )[:top_k]

    all_scores = [float(s) for _, s in scored]
    task_confidence = retrieval_confidence_from_scores(all_scores)

    return [
        RankedChunk(
            chunk=chunk,
            embedding_score=embed_scores.get(chunk.chunk_id, 0.0),
            rerank_score=float(score),
            retrieval_confidence=task_confidence,
        )
        for chunk, score in scored
    ]


def clear_reranker_cache() -> None:
    """Release cached reranker models (for tests)."""
    _reranker_cache.clear()
