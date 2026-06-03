"""Report and citation schemas (Phase 1)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from schemas.conflict import ConflictResolution
from schemas.evaluation import RunEvaluation


class CitationCheck(BaseModel):
    claim: str = Field(..., min_length=1)
    source_url: str = Field(..., min_length=1)
    verified: bool
    snippet: str | None = None


class ReportSection(BaseModel):
    title: str = Field(..., min_length=1)
    markdown_body: str = Field(..., min_length=1)
    citations: list[str] = Field(default_factory=list)
    section_confidence: float = Field(..., ge=0.0, le=1.0)
    verified_citations: list[CitationCheck] = Field(default_factory=list)

    @field_validator("citations")
    @classmethod
    def citations_non_empty(cls, v: list[str]) -> list[str]:
        return [c.strip() for c in v if c.strip()]


class FinalReport(BaseModel):
    executive_summary: str = Field(..., min_length=1)
    sections: list[ReportSection] = Field(..., min_length=1)
    conflict_resolutions: list[ConflictResolution] = Field(default_factory=list)
    evaluation: RunEvaluation
    bibliography: list[str] = Field(default_factory=list)

    @field_validator("bibliography")
    @classmethod
    def bibliography_sorted_unique(cls, v: list[str]) -> list[str]:
        cleaned = sorted({url.strip() for url in v if url.strip()})
        return cleaned
