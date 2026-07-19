"""Task protocol (DESIGN.md section 9.1).

Env = Robot + Controller + Task + Sim. Adding a task must not require
editing the sim or controller layer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import jax
from jaxtyping import Array, Bool

from envs.types import StepContext, TaskState
from robots.robot import Robot
from sim.types import SimData

if TYPE_CHECKING:
    from envs.obs_spec import ObsTerm
    from rewards.base import RewardTerm


class Task(Protocol):
    """``supported_controllers`` is validated at env build; unsupported
    combinations fail loudly at construction, never silently at runtime."""

    supported_controllers: frozenset[str]

    def obs_terms(self, robot: Robot, action_size: int) -> tuple["ObsTerm", ...]:
        """Ordered; frozen into ObsSpec at env init. ``action_size`` is the
        ACTIVE controller's action width (``Controller.action_size``) --
        NOT necessarily ``robot.nu``: task-space controllers (diff_ik/osc)
        act in a lower-dimensional task space, so any ``last_action``-style
        term must size itself from this, never from ``robot.nu`` directly."""
        ...

    def reward_terms(self, robot: Robot) -> tuple["RewardTerm", ...]: ...

    def reset(
        self, robot: Robot, data: SimData, key: jax.Array
    ) -> tuple[SimData, TaskState]:
        """Sample initial qpos/qvel perturbations + goals for the FULL
        batch. Edits data only; the ENV calls sim.forward afterwards (tasks
        cannot -- they have no Sim reference). Cold reset only."""
        ...

    def auto_reset(
        self, robot: Robot, data: SimData, key: jax.Array, prev: TaskState
    ) -> tuple[SimData, TaskState]:
        """In-graph reset path. Default implementation: delegate to
        reset(), then copy prev.curriculum into the fresh TaskState (so
        curriculum survives episode boundaries)."""
        ...

    def update(
        self, robot: Robot, data: SimData, state: TaskState, key: jax.Array
    ) -> TaskState:
        """Once per policy step, post-physics: command resampling (masked
        where on steps_since_resample), metric accumulation, curriculum
        level updates at done edges."""
        ...

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        """MDP-terminal ONLY (falls, unrecoverable states). Time limits are
        the Env's job (truncation), never a Task's."""
        ...


def default_auto_reset(
    task: Task, robot: Robot, data: SimData, key: jax.Array, prev: TaskState
) -> tuple[SimData, TaskState]:
    """The default ``auto_reset`` DESIGN.md describes: delegate to
    ``reset()``, then carry ``prev.curriculum`` forward. Tasks that don't
    need a different in-graph reset can implement ``auto_reset`` by calling
    this directly."""
    new_data, fresh = task.reset(robot, data, key)
    carried = TaskState(
        command=fresh.command,
        steps_since_resample=fresh.steps_since_resample,
        curriculum=prev.curriculum,
        metrics=fresh.metrics,
    )
    return new_data, carried
