"""Conflict and resolution schemas (Phase 1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class Claim(BaseModel):
    text: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    source_title: str = ""
    task_id: str = Field(..., min_length=1)
    evidence_chunk_id: str = Field(..., min_length=1)


class ConflictCandidate(BaseModel):
    claim_a: Claim
    claim_b: Claim
    similarity_reason: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def claims_must_differ(self) -> ConflictCandidate:
        if (
            self.claim_a.text.strip().lower() == self.claim_b.text.strip().lower()
            and self.claim_a.evidence_chunk_id == self.claim_b.evidence_chunk_id
        ):
            raise ValueError("conflict candidate must pair distinct claims")
        return self


class ConflictResolution(BaseModel):
    conflict_id: str = Field(..., min_length=1)
    claim_a: Claim
    claim_b: Claim
    winner: Literal["a", "b", "tie"]
    reasoning: str = Field(..., min_length=1)
    criteria_scores: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(..., ge=0.0, le=1.0)

    @field_validator("criteria_scores")
    @classmethod
    def criteria_scores_bounded(cls, v: dict[str, float]) -> dict[str, float]:
        """Each value is (claim A score minus claim B score), range -10 to 10."""
        for key, score in v.items():
            if not key.strip():
                raise ValueError("criteria score keys must be non-empty")
            if score < -10 or score > 10:
                raise ValueError(
                    f"criteria score {key!r} must be between -10 and 10 (A minus B)"
                )
        return v
