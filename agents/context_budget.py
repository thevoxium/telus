"""Context budget allocator (Phase 4 bonus)."""

from __future__ import annotations

import os
import re

from schemas.budget import ContextBudgetPlan, TaskBudget
from schemas.task import Task, TaskDAG

DEFAULT_TOTAL_TOKENS = int(os.getenv("ARIA_TOTAL_BUDGET_TOKENS", "32768"))
DEFAULT_MAX_URLS = int(os.getenv("MAX_RETRIEVAL_URLS", "5"))

_ABSTRACT_KEYWORDS = re.compile(
    r"\b(theoretical|future|promising|architecture|paradigm|"
    r"limitations|survey|overview|state.of.the.art)\b",
    re.IGNORECASE,
)


def _complexity_score(task: Task, *, num_tasks: int) -> float:
    """Heuristic 0-10 complexity from description, deps, and keywords."""
    desc_len = len(task.description)
    length_score = min(10.0, desc_len / 80.0)
    dep_score = min(10.0, len(task.dependencies) * 2.5)
    keyword_hits = len(_ABSTRACT_KEYWORDS.findall(task.description))
    abstract_score = min(10.0, keyword_hits * 2.0)
    fan_in = 1.0 + (num_tasks - 1) * 0.05
    raw = (length_score * 0.4 + dep_score * 0.35 + abstract_score * 0.25) * fan_in
    return min(10.0, max(0.5, raw))


def allocate_budget(
    dag: TaskDAG,
    *,
    total_budget_tokens: int | None = None,
    default_max_urls: int | None = None,
) -> ContextBudgetPlan:
    """
    Split a global token budget across tasks proportional to complexity.

    Also derives max_urls and max_chunks per task for orchestrator enforcement.
    """
    total = total_budget_tokens or DEFAULT_TOTAL_TOKENS
    max_urls_cap = default_max_urls or DEFAULT_MAX_URLS
    n = len(dag.tasks)
    if n == 0:
        raise ValueError("DAG must contain at least one task")

    scores = [_complexity_score(t, num_tasks=n) for t in dag.tasks]
    score_sum = sum(scores) or 1.0

    task_budgets: list[TaskBudget] = []
    allocated_tokens = 0
    for task, score in zip(dag.tasks, scores, strict=True):
        share = score / score_sum
        max_tokens = max(1024, int(total * share))
        allocated_tokens += max_tokens
        max_urls = max(2, min(max_urls_cap, int(2 + share * max_urls_cap * n)))
        max_chunks = max(3, int(5 + share * 15))
        task_budgets.append(
            TaskBudget(
                task_id=task.id,
                max_tokens=max_tokens,
                max_urls=max_urls,
                max_chunks=max_chunks,
                complexity_score=round(score, 2),
            )
        )

    # Trim if rounding pushed over total
    if allocated_tokens > total:
        overflow = allocated_tokens - total
        largest = max(task_budgets, key=lambda b: b.max_tokens)
        idx = task_budgets.index(largest)
        task_budgets[idx] = largest.model_copy(
            update={"max_tokens": largest.max_tokens - overflow}
        )

    return ContextBudgetPlan(
        query=dag.query,
        total_budget_tokens=total,
        task_budgets=task_budgets,
    )


def apply_budget_to_tasks(dag: TaskDAG, plan: ContextBudgetPlan) -> TaskDAG:
    """Return a copy of the DAG with per-task context_budget_tokens set."""
    budget_map = {b.task_id: b for b in plan.task_budgets}
    updated: list[Task] = []
    for task in dag.tasks:
        budget = budget_map.get(task.id)
        tokens = budget.max_tokens if budget else task.context_budget_tokens
        updated.append(task.model_copy(update={"context_budget_tokens": tokens}))
    return TaskDAG(query=dag.query, tasks=updated)
