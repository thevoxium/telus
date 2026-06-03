"""Task and TaskDAG schemas (Phase 1)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


class TaskStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class Task(BaseModel):
    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    context_budget_tokens: int = Field(default=4096, ge=0)
    retry_count: int = Field(default=0, ge=0)

    @field_validator("dependencies")
    @classmethod
    def dependencies_unique(cls, v: list[str]) -> list[str]:
        if len(v) != len(set(v)):
            raise ValueError("task dependencies must be unique")
        return v

    @field_validator("dependencies")
    @classmethod
    def no_self_dependency(cls, v: list[str], info) -> list[str]:
        task_id = info.data.get("id")
        if task_id and task_id in v:
            raise ValueError("task cannot depend on itself")
        return v


class TaskDAG(BaseModel):
    query: str = Field(..., min_length=1)
    tasks: list[Task] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_dag(self) -> TaskDAG:
        task_ids = {t.id for t in self.tasks}
        if len(task_ids) != len(self.tasks):
            raise ValueError("task ids must be unique within the DAG")

        for task in self.tasks:
            missing = set(task.dependencies) - task_ids
            if missing:
                raise ValueError(
                    f"task {task.id!r} references unknown dependencies: {sorted(missing)}"
                )

        if self._has_cycle():
            raise ValueError("task DAG contains a cycle")

        return self

    def _has_cycle(self) -> bool:
        """Return True if the dependency graph has a cycle."""
        graph: dict[str, list[str]] = {t.id: list(t.dependencies) for t in self.tasks}
        visited: set[str] = set()
        stack: set[str] = set()

        def dfs(node: str) -> bool:
            if node in stack:
                return True
            if node in visited:
                return False
            visited.add(node)
            stack.add(node)
            for dep in graph.get(node, []):
                if dfs(dep):
                    return True
            stack.remove(node)
            return False

        return any(dfs(t.id) for t in self.tasks)

    def topological_order(self) -> list[str]:
        """Kahn's algorithm - raises if cycle (validator should prevent this)."""
        graph: dict[str, list[str]] = {t.id: list(t.dependencies) for t in self.tasks}
        in_degree = {t.id: len(graph[t.id]) for t in self.tasks}
        dependents: dict[str, list[str]] = {t.id: [] for t in self.tasks}
        for task in self.tasks:
            for dep in task.dependencies:
                dependents[dep].append(task.id)

        queue = [tid for tid, deg in in_degree.items() if deg == 0]
        order: list[str] = []

        while queue:
            node = queue.pop(0)
            order.append(node)
            for child in dependents[node]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)

        if len(order) != len(self.tasks):
            raise ValueError("cannot compute topological order: cycle detected")

        return order

    def get_task(self, task_id: str) -> Task:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise KeyError(f"task not found: {task_id}")

    def ready_task_ids(self, completed: set[str] | None = None) -> list[str]:
        """Task ids that are pending/ready, not yet finished, deps satisfied."""
        done = set(completed or ())
        done.update(
            t.id for t in self.tasks if t.status == TaskStatus.COMPLETED
        )
        ready: list[str] = []
        for task in self.tasks:
            if task.id in done:
                continue
            if task.status in (
                TaskStatus.COMPLETED,
                TaskStatus.FAILED,
                TaskStatus.SKIPPED,
                TaskStatus.RUNNING,
            ):
                continue
            if all(dep in done for dep in task.dependencies):
                ready.append(task.id)
        return ready


class PlannerOutput(BaseModel):
    dag: TaskDAG
    reasoning: str = Field(..., min_length=1)
