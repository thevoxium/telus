"""Conflict (Phase 4)."""

from __future__ import annotations

import hashlib
import itertools
from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

from agents.prompts_loader import load_prompt
from llm.groq_client import GroqClient, get_groq_client
from memory.store import MemoryStore
from retrieval.embeddings import encode_texts
from schemas.conflict import Claim, ConflictCandidate
from schemas.retrieval import EvidenceChunk

DEFAULT_SIMILARITY_THRESHOLD = 0.72
MAX_PAIRS_PER_RUN = 40


class ChunkClaimsOutput(BaseModel):
    claims: list[str] = Field(default_factory=list, max_length=8)


class ConflictClassification(BaseModel):
    is_conflict: bool
    similarity_reason: str = Field(..., min_length=1)


def extract_claims_from_chunk(
    chunk: EvidenceChunk,
    *,
    run_id: str,
    llm: GroqClient | None = None,
) -> list[Claim]:
    """Extract atomic claims from one evidence chunk (fast model)."""
    client = llm or get_groq_client(
        run_id=run_id, agent_name="claims", fast=True
    )
    system = load_prompt("claims")
    user = (
        f"Source: {chunk.source_title or chunk.source_url}\n"
        f"URL: {chunk.source_url}\n\n"
        f"Excerpt:\n{chunk.text[:2000]}"
    )
    out = client.complete_json(system, user, ChunkClaimsOutput)
    claims: list[Claim] = []
    for text in out.claims:
        stripped = text.strip()
        if not stripped:
            continue
        claims.append(
            Claim(
                text=stripped,
                source_url=chunk.source_url,
                source_title=chunk.source_title,
                task_id=chunk.task_id,
                evidence_chunk_id=chunk.chunk_id,
            )
        )
    return claims


def extract_and_store_claims(
    chunks: list[EvidenceChunk],
    *,
    run_id: str,
    memory: MemoryStore,
    llm: GroqClient | None = None,
) -> list[Claim]:
    """Extract claims from chunks and persist to memory."""
    from streaming.progress import log

    log(f"Extracting claims from {len(chunks)} evidence chunk(s) (Groq fast model)...")
    all_claims: list[Claim] = []
    for i, chunk in enumerate(chunks, start=1):
        log(
            f"  Claims {i}/{len(chunks)}: {chunk.source_url[:55]}... "
            f"(chunk {chunk.chunk_id})"
        )
        claims = extract_claims_from_chunk(chunk, run_id=run_id, llm=llm)
        for claim in claims:
            memory.save_claim(run_id, claim)
            all_claims.append(claim)
    log(f"Extracted {len(all_claims)} claim(s) total")
    return all_claims


def classify_conflict_pair(
    claim_a: Claim,
    claim_b: Claim,
    *,
    run_id: str,
    llm: GroqClient | None = None,
) -> ConflictClassification:
    """Fast-model classifier for whether two similar claims conflict."""
    client = llm or get_groq_client(
        run_id=run_id, agent_name="conflict_classify", fast=True
    )
    system = load_prompt("conflict_classify")
    user = (
        f"Claim A ({claim_a.source_url}):\n{claim_a.text}\n\n"
        f"Claim B ({claim_b.source_url}):\n{claim_b.text}"
    )
    return client.complete_json(system, user, ConflictClassification)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _pair_key(claim_a: Claim, claim_b: Claim) -> str:
    ids = sorted(
        [
            f"{claim_a.evidence_chunk_id}:{claim_a.text[:40]}",
            f"{claim_b.evidence_chunk_id}:{claim_b.text[:40]}",
        ]
    )
    raw = "|".join(ids)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def detect_conflicts(
    claims: list[Claim],
    *,
    run_id: str,
    memory: MemoryStore | None = None,
    llm: GroqClient | None = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    max_pairs: int = MAX_PAIRS_PER_RUN,
) -> list[ConflictCandidate]:
    """
    Pairwise conflict detection: embedding similarity filter, then LLM classifier.

    Queues new conflicts in memory when provided.
    """
    from streaming.progress import log

    if len(claims) < 2:
        return []

    log(f"Scanning {len(claims)} claims for conflicts (embed + classify)...")
    encode = encode_fn or encode_texts
    texts = [c.text for c in claims]
    vectors = encode(texts)
    if vectors.size == 0:
        return []

    candidates: list[ConflictCandidate] = []
    seen_pairs: set[str] = set()
    pair_count = 0

    for i, j in itertools.combinations(range(len(claims)), 2):
        if pair_count >= max_pairs:
            break
        ca, cb = claims[i], claims[j]
        if ca.evidence_chunk_id == cb.evidence_chunk_id:
            continue
        if ca.text.strip().lower() == cb.text.strip().lower():
            continue

        sim = _cosine_similarity(vectors[i], vectors[j])
        if sim < similarity_threshold:
            continue

        key = _pair_key(ca, cb)
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        log(
            f"  Conflict pair {pair_count + 1}: comparing claims "
            f"(sim={sim:.2f}, LLM classify)..."
        )
        classification = classify_conflict_pair(ca, cb, run_id=run_id, llm=llm)
        if not classification.is_conflict:
            continue

        log(f"  -> conflict detected: {classification.similarity_reason[:60]}...")
        candidate = ConflictCandidate(
            claim_a=ca,
            claim_b=cb,
            similarity_reason=classification.similarity_reason,
        )
        candidates.append(candidate)
        pair_count += 1

        if memory is not None:
            conflict_id = f"conf_{key}"
            memory.save_conflict(run_id, conflict_id, candidate, status="pending")

    log(f"Conflict scan done: {len(candidates)} candidate(s) queued")
    return candidates


def detect_conflicts_from_chunks(
    chunks: list[EvidenceChunk],
    *,
    run_id: str,
    memory: MemoryStore,
    llm: GroqClient | None = None,
    **kwargs,
) -> list[ConflictCandidate]:
    """Extract claims from chunks, then run conflict detection."""
    client = llm or get_groq_client(
        run_id=run_id, agent_name="claims", fast=True
    )
    claims = extract_and_store_claims(
        chunks, run_id=run_id, memory=memory, llm=client
    )
    return detect_conflicts(
        claims, run_id=run_id, memory=memory, llm=client, **kwargs
    )
