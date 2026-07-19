"""Contact-derived reward terms.

``feet_air_time`` needs a running per-foot swing timer, which is temporal
state that outlives a single step -- it lives in the task's own
``TaskState.command`` (see envs/locomotion/velocity_track.py's
``LocomotionCommand.feet_land_bonus``, updated once per policy step in
``Task.update``). This factory only reads that already-computed bonus; it
does not (and structurally cannot) recompute timing itself, since a
RewardTerm.fn is a pure function of the current step's StepContext only.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float
from robots.robot import Robot

if TYPE_CHECKING:
    from envs.types import StepContext


def feet_air_time_reward(
    land_bonus_fn: Callable[[StepContext], Float[Array, "B n_feet"]],
    gate_fn: Callable[[StepContext], Bool[Array, "B"]] | None = None,
):
    """Positive; sum of per-foot swing duration at the instant of landing
    this step (0 on every other step). Rewards taking a full stride rather
    than shuffling.

    ``gate_fn`` MUST be provided for any velocity-command task and should
    return False when |cmd| is near zero: ungated, this term is trivially
    exploitable by hopping in place to farm "air time" while never actually
    tracking the commanded velocity (flagged per CLAUDE.md's reward-hacking
    guidance).
    """

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        reward = jnp.sum(land_bonus_fn(ctx), axis=-1)
        if gate_fn is not None:
            reward = jnp.where(gate_fn(ctx), reward, 0.0)
        return reward

    return fn
