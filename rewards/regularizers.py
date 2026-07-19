"""Generic regularizer reward terms: no task-specific command needed, only
robot state and the StepContext's action/torque bookkeeping. All negative
(penalties); each returns a POSITIVE magnitude, and the task's configured
weight (negative) turns it into a penalty in the total -- so every term
here is unweighted and unsigned by convention, matching RewardTerm's
"UNWEIGHTED" contract.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax.numpy as jnp
from jaxtyping import Array, Float
from robots.robot import Robot

if TYPE_CHECKING:
    from envs.types import StepContext


def lin_vel_z_penalty():
    """Magnitude only (pair with a negative weight); vz^2 (base frame).
    Suppresses vertical bouncing during locomotion."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        return robot.root_vel_base(ctx.data)[:, 2] ** 2

    return fn


def ang_vel_xy_penalty():
    """Magnitude only; |roll_rate, pitch_rate|^2 (base frame). Suppresses
    wobble during locomotion."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        return jnp.sum(robot.root_vel_base(ctx.data)[:, 3:5] ** 2, axis=-1)

    return fn


def torque_penalty():
    """Magnitude only; mean(tau^2) over the policy step's physics
    sub-steps and actuators. Discourages high-effort solutions (energy
    proxy)."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        return jnp.mean(ctx.tau_sq_mean, axis=-1)

    return fn


def action_rate_penalty():
    """Magnitude only; |a_t - a_{t-1}|^2. Discourages jerky, high-frequency
    action chatter."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        return jnp.sum((ctx.action - ctx.last_action) ** 2, axis=-1)

    return fn


def joint_vel_penalty():
    """Magnitude only; sum(qdot^2) over all canonical joints. Discourages
    fast, jerky joint motion."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        return jnp.sum(robot.joint_vel(ctx.data) ** 2, axis=-1)

    return fn


def joint_limit_proximity_penalty(margin: float):
    """Magnitude only; sum of squared penetration into a ``margin``-wide
    soft zone at each joint's range boundary. Zero deep in the middle of
    the range, grows as a joint approaches its limit -- keeps a working
    margin without a hard, non-differentiable wall."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        q = robot.joint_pos(ctx.data)
        lo_violation = jnp.clip(robot.q_lo + margin - q, 0.0, None)
        hi_violation = jnp.clip(q - (robot.q_hi - margin), 0.0, None)
        return jnp.sum(lo_violation**2 + hi_violation**2, axis=-1)

    return fn
