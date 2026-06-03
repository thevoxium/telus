"""Retrieval stack - Tavily search, fetch, chunk, embed, rerank."""

from retrieval.chunking import DocumentChunk, chunk_text, content_fingerprint
from retrieval.embeddings import ChunkVectorIndex, encode_texts
from retrieval.fetch import FetchedPage, fetch_page, read_cached_page
from retrieval.hyde import build_search_queries, generate_hyde, generate_sub_query
from retrieval.pipeline import PipelineConfig, run_retrieval_pipeline
from retrieval.reranker import (
    RankedChunk,
    rerank_chunks,
    retrieval_confidence_from_scores,
)
from retrieval.search import SearchHit, clamp_query, normalize_url, search_web

__all__ = [
    "ChunkVectorIndex",
    "DocumentChunk",
    "FetchedPage",
    "PipelineConfig",
    "RankedChunk",
    "SearchHit",
    "clamp_query",
    "build_search_queries",
    "chunk_text",
    "content_fingerprint",
    "encode_texts",
    "fetch_page",
    "generate_hyde",
    "generate_sub_query",
    "normalize_url",
    "read_cached_page",
    "rerank_chunks",
    "retrieval_confidence_from_scores",
    "run_retrieval_pipeline",
    "search_web",
]
