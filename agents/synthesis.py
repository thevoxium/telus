"""Synthesis (Phase 4)."""

from __future__ import annotations

import re

from agents.prompts_loader import load_prompt
from llm.groq_client import GroqClient, get_groq_client
from memory.store import MemoryStore
from schemas.conflict import ConflictResolution
from schemas.report import ReportSection
from schemas.retrieval import EvidenceChunk
from schemas.task import Task

_CITATION_RE = re.compile(r"\[\^(\d+)\]")


def synthesize_section(
    task: Task,
    chunks: list[EvidenceChunk],
    resolutions: list[ConflictResolution],
    *,
    run_id: str,
    section_id: str | None = None,
    llm: GroqClient | None = None,
    memory: MemoryStore | None = None,
) -> ReportSection:
    """Produce one markdown report section from evidence and conflict resolutions."""
    client = llm or get_groq_client(run_id=run_id, agent_name="synthesis")
    system = load_prompt("synthesis")

    bibliography = _build_bibliography(chunks)
    user = _format_synthesis_user(task, chunks, resolutions, bibliography)

    markdown_body = client.complete_text(system, user, temperature=0.35).strip()
    citations = _extract_citation_urls(markdown_body, bibliography)
    confidence = _section_confidence(chunks, resolutions)

    section = ReportSection(
        title=task.title,
        markdown_body=markdown_body,
        citations=citations,
        section_confidence=confidence,
    )

    if memory is not None:
        memory.save_section(run_id, section_id or task.id, section)

    return section


def _build_bibliography(chunks: list[EvidenceChunk]) -> list[str]:
    seen: set[str] = set()
    urls: list[str] = []
    for chunk in chunks:
        url = chunk.source_url.strip()
        if url and url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _format_synthesis_user(
    task: Task,
    chunks: list[EvidenceChunk],
    resolutions: list[ConflictResolution],
    bibliography: list[str],
) -> str:
    bib_lines = "\n".join(f"[^{i + 1}] {url}" for i, url in enumerate(bibliography))
    evidence_blocks: list[str] = []
    for i, chunk in enumerate(chunks[:12], start=1):
        evidence_blocks.append(
            f"### Evidence {i} ({chunk.source_title or chunk.source_url})\n"
            f"URL: {chunk.source_url}\n"
            f"Confidence: {chunk.retrieval_confidence:.2f}\n\n"
            f"{chunk.text[:1200]}"
        )
    resolution_text = ""
    if resolutions:
        parts = []
        for res in resolutions:
            block = (
                f"- Conflict {res.conflict_id}: winner={res.winner}, "
                f"confidence={res.confidence:.2f}\n  {res.reasoning}"
            )
            if res.winner == "tie":
                block += (
                    f"\n  Claim A ({res.claim_a.source_url}): {res.claim_a.text}"
                    f"\n  Claim B ({res.claim_b.source_url}): {res.claim_b.text}"
                )
            parts.append(block)
        resolution_text = "Conflict resolutions:\n" + "\n".join(parts) + "\n\n"

    return (
        f"Section task: {task.title}\n"
        f"Description: {task.description}\n\n"
        f"{resolution_text}"
        f"Bibliography (use [^n] matching these indices):\n{bib_lines or '(none)'}\n\n"
        f"Evidence excerpts:\n\n" + "\n\n".join(evidence_blocks)
    )


def _extract_citation_urls(markdown: str, bibliography: list[str]) -> list[str]:
    indices: list[int] = []
    for match in _CITATION_RE.finditer(markdown):
        try:
            indices.append(int(match.group(1)))
        except ValueError:
            continue
    urls: list[str] = []
    seen: set[str] = set()
    for idx in sorted(set(indices)):
        if 1 <= idx <= len(bibliography):
            url = bibliography[idx - 1]
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def _section_confidence(
    chunks: list[EvidenceChunk],
    resolutions: list[ConflictResolution],
) -> float:
    if not chunks:
        return 0.0
    chunk_conf = min(c.retrieval_confidence for c in chunks) / 10.0
    if not resolutions:
        return min(1.0, max(0.0, chunk_conf))
    res_penalty = min(r.confidence for r in resolutions)
    if any(r.winner == "tie" for r in resolutions):
        res_penalty *= 0.85
    return min(1.0, max(0.0, chunk_conf * res_penalty))
