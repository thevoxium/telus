"""SentenceTransformers + FAISS index (Phase 3)."""

from __future__ import annotations

import os
from dataclasses import dataclass

import faiss
import numpy as np

from retrieval.chunking import DocumentChunk

DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

_model_cache: dict[str, object] = {}


def _get_encoder(model_name: str | None = None):
    name = model_name or DEFAULT_EMBEDDING_MODEL
    if name not in _model_cache:
        from sentence_transformers import SentenceTransformer

        from streaming.progress import log

        log(f"Loading embedding model: {name} ...")
        _model_cache[name] = SentenceTransformer(name)
        log(f"Embedding model ready: {name}")
    return _model_cache[name]


def warmup_embedding_model(model_name: str | None = None) -> None:
    """Eager-load the encoder so progress appears before per-task work."""
    _get_encoder(model_name)


def encode_texts(
    texts: list[str],
    *,
    model_name: str | None = None,
    batch_size: int = 32,
) -> np.ndarray:
    """Encode texts to L2-normalized float32 vectors."""
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = _get_encoder(model_name)
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return np.asarray(vectors, dtype=np.float32)


@dataclass
class ScoredChunk:
    chunk: DocumentChunk
    embedding_score: float


class ChunkVectorIndex:
    """Per-task FAISS IndexFlatIP over normalized chunk embeddings."""

    def __init__(self, *, model_name: str | None = None) -> None:
        self._model_name = model_name
        self._chunks: list[DocumentChunk] = []
        self._index: faiss.IndexFlatIP | None = None
        self._dim: int = 0

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        texts = [c.text for c in chunks]
        vectors = encode_texts(texts, model_name=self._model_name)
        if vectors.size == 0:
            return

        if self._index is None:
            self._dim = vectors.shape[1]
            self._index = faiss.IndexFlatIP(self._dim)

        self._index.add(vectors)
        self._chunks.extend(chunks)

    def search(self, query: str, k: int = 20) -> list[ScoredChunk]:
        if self._index is None or not self._chunks:
            return []

        k = min(k, len(self._chunks))
        query_vec = encode_texts([query], model_name=self._model_name)
        faiss.normalize_L2(query_vec)

        scores, indices = self._index.search(query_vec, k)
        results: list[ScoredChunk] = []
        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0:
                continue
            results.append(
                ScoredChunk(
                    chunk=self._chunks[idx],
                    embedding_score=float(score),
                )
            )
        return results


def clear_model_cache() -> None:
    """Release cached embedding models (for tests)."""
    _model_cache.clear()
