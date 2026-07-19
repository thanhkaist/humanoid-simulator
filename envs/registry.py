"""Task registry: name -> factory. Adding a task means registering a
factory here; it never requires editing the sim or controller layer.

Factories take ``policy_dt`` (needed by any task with real-time bookkeeping,
e.g. feet-air-time accumulation or converting a resample interval in
seconds to policy steps) even though most tasks ignore it -- policy_dt is
only known once EnvConfig is built, which happens after task selection, so
threading it through the registry avoids a construction-order deadlock.
"""

from __future__ import annotations

from typing import Callable

from envs.task import Task

TaskFactory = Callable[[float], Task]

_REGISTRY: dict[str, TaskFactory] = {}


def register_task(name: str) -> Callable[[TaskFactory], TaskFactory]:
    def deco(factory: TaskFactory) -> TaskFactory:
        if name in _REGISTRY:
            raise ValueError(f"task '{name}' already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def make_task(name: str, policy_dt: float) -> Task:
    if name not in _REGISTRY:
        raise KeyError(f"unknown task '{name}'; registered: {registered_tasks()}")
    return _REGISTRY[name](policy_dt)


def registered_tasks() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))
