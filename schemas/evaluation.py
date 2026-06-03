"""Evaluation and replan action schemas (Phase 1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Score = float  # 0-10 rubric dimension


class SectionScore(BaseModel):
    section_id: str = Field(..., min_length=1)
    factual_grounding: Score = Field(..., ge=0.0, le=10.0)
    coverage: Score = Field(..., ge=0.0, le=10.0)
    coherence: Score = Field(..., ge=0.0, le=10.0)
    citation_quality: Score = Field(..., ge=0.0, le=10.0)
    overall: float = Field(..., ge=0.0, le=10.0)
    failure_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def overall_matches_dimensions(self) -> SectionScore:
        dims = [
            self.factual_grounding,
            self.coverage,
            self.coherence,
            self.citation_quality,
        ]
        expected = sum(dims) / len(dims)
        if abs(self.overall - expected) > 0.25:
            raise ValueError(
                f"overall {self.overall} should approximate mean of dimensions ({expected:.2f})"
            )
        return self


class RunEvaluation(BaseModel):
    section_scores: list[SectionScore] = Field(..., min_length=1)
    aggregate: float = Field(..., ge=0.0, le=10.0)
    passed: bool

    @model_validator(mode="after")
    def aggregate_matches_sections(self) -> RunEvaluation:
        if not self.section_scores:
            return self
        expected = sum(s.overall for s in self.section_scores) / len(self.section_scores)
        if abs(self.aggregate - expected) > 0.25:
            raise ValueError(
                f"aggregate {self.aggregate} should approximate mean of section overalls ({expected:.2f})"
            )
        return self


ReplanActionType = Literal[
    "retrieve_more",
    "regenerate_synthesis",
    "invoke_critique",
    "rewrite_query",
    "merge_tasks",
]


class ReplanAction(BaseModel):
    action: ReplanActionType
    target_task_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=1)

    @field_validator("target_task_ids")
    @classmethod
    def target_ids_unique(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError("target_task_ids must be unique")
        return v
