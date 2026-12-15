"""Named entry points to the audited StaMPS compatibility workflow.

This is deliberately a linear compatibility plan, not an independent DAG
executor. The existing orchestrator owns provenance, patch execution,
resource controls, and correction dependencies.
"""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Task:
    name: str
    legacy_step: int
    depends_on: tuple[str, ...]

_NAMES = ("gamma.prepare", "scatterers.coherence", "scatterers.select",
          "scatterers.weed", "scatterers.merge", "phase.unwrap",
          "corrections.scla", "corrections.scn")
STAMPS_TASKS = tuple(Task(name, i + 1, (_NAMES[i-1],) if i else ())
                     for i, name in enumerate(_NAMES))

def select_tasks(workflow="stamps-sbas", first=None, last=None):
    if workflow != "stamps-sbas":
        raise ValueError(f"workflow not yet production-enabled: {workflow}")
    names = {t.name: t.legacy_step for t in STAMPS_TASKS}
    try:
        a = names[first] if first is not None else 1
        b = names[last] if last is not None else len(STAMPS_TASKS)
    except KeyError as exc:
        raise ValueError(f"unknown task: {exc.args[0]}") from exc
    if a > b:
        raise ValueError("first task is after last task")
    return STAMPS_TASKS[a-1:b]

def resolve_steps(start, end, first, last, workflow="stamps-sbas"):
    if first is not None or last is not None:
        if start is not None or end is not None:
            raise ValueError("use either named tasks or numeric steps, not both")
        tasks = select_tasks(workflow, first, last)
        return tasks[0].legacy_step, tasks[-1].legacy_step
    select_tasks(workflow)
    a, b = 1 if start is None else start, 8 if end is None else end
    if not 1 <= a <= b <= 8:
        raise ValueError("expected 1 <= start <= end <= 8")
    return a, b
