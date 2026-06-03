"""Planner (Phase 4)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from agents.prompts_loader import load_prompt
from llm.groq_client import GroqClient, get_groq_client
from memory.store import MemoryStore
from schemas.task import PlannerOutput, Task, TaskDAG, TaskStatus


class PlannerTaskDraft(BaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    dependencies: list[str] = Field(default_factory=list)


class PlannerLLMOutput(BaseModel):
    reasoning: str = Field(..., min_length=1)
    tasks: list[PlannerTaskDraft] = Field(..., min_length=1)

    @field_validator("tasks")
    @classmethod
    def task_count_in_range(cls, v: list[PlannerTaskDraft]) -> list[PlannerTaskDraft]:
        if not (4 <= len(v) <= 7):
            raise ValueError("planner must produce 4 to 7 tasks")
        return v


def _drafts_to_tasks(drafts: list[PlannerTaskDraft]) -> list[Task]:
    tasks: list[Task] = []
    draft_ids = {d.id for d in drafts}
    for draft in drafts:
        missing = set(draft.dependencies) - draft_ids
        if missing:
            raise ValueError(
                f"task {draft.id!r} references unknown dependencies: {sorted(missing)}"
            )
        status = (
            TaskStatus.READY
            if not draft.dependencies
            else TaskStatus.PENDING
        )
        tasks.append(
            Task(
                id=draft.id,
                title=draft.title,
                description=draft.description,
                dependencies=list(draft.dependencies),
                status=status,
            )
        )
    return tasks


def run_planner(
    query: str,
    *,
    run_id: str,
    memory: MemoryStore | None = None,
    llm: GroqClient | None = None,
) -> PlannerOutput:
    """
    Decompose the top-level query into a validated TaskDAG and optionally persist tasks.
    """
    client = llm or get_groq_client(run_id=run_id, agent_name="planner")
    system = load_prompt("planner")
    user = f"Research query:\n{query.strip()}\n\nReturn the task DAG as JSON."

    llm_out = client.complete_json(system, user, PlannerLLMOutput)
    tasks = _drafts_to_tasks(llm_out.tasks)
    dag = TaskDAG(query=query.strip(), tasks=tasks)
    output = PlannerOutput(dag=dag, reasoning=llm_out.reasoning)

    if memory is not None:
        for task in output.dag.tasks:
            memory.save_task(run_id, task)

    return output
