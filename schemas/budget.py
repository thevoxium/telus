"""Context budget schemas (bonus, Phase 1)."""

from __future__ import annotations

from pydantic import BaseModel, Field, model_validator


class TaskBudget(BaseModel):
    """Per-task allocation derived from complexity scoring."""

    task_id: str = Field(..., min_length=1)
    max_tokens: int = Field(..., ge=1)
    max_urls: int = Field(..., ge=1)
    max_chunks: int = Field(..., ge=1)
    complexity_score: float = Field(..., ge=0.0, le=10.0)


class ContextBudgetPlan(BaseModel):
    """Global token budget split across tasks in the DAG."""

    query: str = Field(..., min_length=1)
    total_budget_tokens: int = Field(..., ge=1)
    task_budgets: list[TaskBudget] = Field(..., min_length=1)

    @model_validator(mode="after")
    def budgets_within_total(self) -> ContextBudgetPlan:
        task_ids = [b.task_id for b in self.task_budgets]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError("task_budgets must have unique task_id values")

        allocated = sum(b.max_tokens for b in self.task_budgets)
        if allocated > self.total_budget_tokens:
            raise ValueError(
                f"sum of per-task max_tokens ({allocated}) exceeds "
                f"total_budget_tokens ({self.total_budget_tokens})"
            )
        return self

    def budget_for(self, task_id: str) -> TaskBudget:
        for budget in self.task_budgets:
            if budget.task_id == task_id:
                return budget
        raise KeyError(f"no budget for task {task_id!r}")
