"""Retrieval evidence schemas (Phase 1)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from schemas.task import Task


class EvidenceChunk(BaseModel):
    task_id: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    source_title: str = ""
    embedding_score: float = 0.0
    rerank_score: float = 0.0
    retrieval_confidence: float = Field(default=0.0, ge=0.0, le=10.0)


class RetrievalResult(BaseModel):
    task_id: str = Field(..., min_length=1)
    query_used: str = Field(..., min_length=1)
    hyde_hypothesis: str | None = None
    chunks: list[EvidenceChunk] = Field(default_factory=list)

    @field_validator("chunks")
    @classmethod
    def chunks_match_task(cls, v: list[EvidenceChunk], info) -> list[EvidenceChunk]:
        task_id = info.data.get("task_id")
        if task_id:
            for chunk in v:
                if chunk.task_id != task_id:
                    raise ValueError(
                        f"chunk {chunk.chunk_id!r} task_id {chunk.task_id!r} "
                        f"does not match result task_id {task_id!r}"
                    )
        return v


class RetrievalRequest(BaseModel):
    task: Task
    budget_tokens: int = Field(..., ge=1)
    avoid_urls: list[str] = Field(default_factory=list)

    @field_validator("avoid_urls")
    @classmethod
    def avoid_urls_normalized(cls, v: list[str]) -> list[str]:
        return [url.strip() for url in v if url.strip()]
