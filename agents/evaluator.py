"""Evaluator (Phase 4)."""

from __future__ import annotations

import os

from pydantic import BaseModel, Field

from agents.prompts_loader import load_prompt
from llm.groq_client import GroqClient, get_groq_client
from memory.store import MemoryStore
from schemas.evaluation import RunEvaluation, SectionScore
from schemas.report import ReportSection
from schemas.task import Task

DEFAULT_QUALITY_THRESHOLD = float(os.getenv("QUALITY_THRESHOLD", "7.5"))


class EvaluatorLLMOutput(BaseModel):
    section_scores: list[SectionScore] = Field(..., min_length=1)


def evaluate_sections(
    query: str,
    sections: list[ReportSection],
    tasks: list[Task],
    *,
    run_id: str,
    iteration: int = 0,
    threshold: float | None = None,
    llm: GroqClient | None = None,
    memory: MemoryStore | None = None,
) -> RunEvaluation:
    """Score report sections and persist evaluation when memory is provided."""
    if not sections:
        raise ValueError("evaluate_sections requires at least one section")

    client = llm or get_groq_client(run_id=run_id, agent_name="evaluator")
    system = load_prompt("evaluator")
    user = _format_evaluator_user(query, sections, tasks)

    llm_out = client.complete_json(system, user, EvaluatorLLMOutput)
    threshold = threshold if threshold is not None else DEFAULT_QUALITY_THRESHOLD
    aggregate = sum(s.overall for s in llm_out.section_scores) / len(
        llm_out.section_scores
    )
    evaluation = RunEvaluation(
        section_scores=llm_out.section_scores,
        aggregate=round(aggregate, 2),
        passed=aggregate >= threshold,
    )

    if memory is not None:
        memory.save_evaluation(run_id, evaluation, iteration)

    return evaluation


def _format_evaluator_user(
    query: str,
    sections: list[ReportSection],
    tasks: list[Task],
) -> str:
    task_map = {t.id: t for t in tasks}
    blocks: list[str] = [f"Original query:\n{query}\n"]
    for section in sections:
        task = task_map.get(section.title) or next(
            (t for t in tasks if t.title == section.title),
            None,
        )
        task_desc = task.description if task else "(no matching task)"
        section_id = task.id if task else section.title
        blocks.append(
            f"---\nsection_id: {section_id}\n"
            f"title: {section.title}\n"
            f"task_description: {task_desc}\n"
            f"section_confidence: {section.section_confidence:.2f}\n\n"
            f"{section.markdown_body[:4000]}"
        )
    blocks.append(
        "\nReturn section_scores with section_id matching each section_id above."
    )
    return "\n".join(blocks)
