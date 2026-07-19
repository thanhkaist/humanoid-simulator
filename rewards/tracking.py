"""Tracking reward terms: exponential-kernel rewards for a commanded
quantity (base velocity, effector pose). All are factories closing over
config (sigma, etc.) so no term ever hardcodes a literal — gains/scales
come from the task's own config, passed in at construction.

These deliberately do NOT hardcode which ``TaskState.command`` field holds
the target: a small ``target_fn``/``current_fn`` closure supplied by the
calling task wires it up, so the same factory serves locomotion's velocity
command and loco-manipulation's hand-pose command alike (the composability
CLAUDE.md and DESIGN.md call for).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import jax.numpy as jnp
from jaxtyping import Array, Float
from robots.robot import Robot

from controllers.orientation import orientation_error

if TYPE_CHECKING:
    from envs.types import StepContext


def track_lin_vel_xy(sigma: float, command_fn: Callable[[StepContext], Float[Array, "B 2"]]):
    """Positive; exp(-|v_xy - cmd_xy|^2 / sigma^2). Rewards tracking the
    commanded planar base velocity (base frame)."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        v_xy = robot.root_vel_base(ctx.data)[:, :2]
        err2 = jnp.sum((v_xy - command_fn(ctx)) ** 2, axis=-1)
        return jnp.exp(-err2 / sigma**2)

    return fn


def track_ang_vel_yaw(sigma: float, command_fn: Callable[[StepContext], Float[Array, "B"]]):
    """Positive; exp(-(wz - cmd_yaw)^2 / sigma^2). Rewards tracking the
    commanded yaw rate (base frame)."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        wz = robot.root_vel_base(ctx.data)[:, 5]
        return jnp.exp(-((wz - command_fn(ctx)) ** 2) / sigma**2)

    return fn


def track_effector_position(
    site: str, sigma: float, target_fn: Callable[[StepContext], Float[Array, "B 3"]]
):
    """Positive; exp(-|p_site - p_target|^2 / sigma^2). Rewards a site
    reaching a commanded world-frame position."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        p = robot.site_pose(ctx.data, site)[:, :3]
        err2 = jnp.sum((p - target_fn(ctx)) ** 2, axis=-1)
        return jnp.exp(-err2 / sigma**2)

    return fn


def track_effector_orientation(
    site: str, sigma: float, target_fn: Callable[[StepContext], Float[Array, "B 4"]]
):
    """Positive; exp(-|axis_angle(q_site, q_target)|^2 / sigma^2). Rewards
    a site reaching a commanded world-frame orientation (wxyz quaternions)."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        q = robot.site_pose(ctx.data, site)[:, 3:]
        err = orientation_error(target_fn(ctx), q)
        return jnp.exp(-jnp.sum(err**2, axis=-1) / sigma**2)

    return fn


def effector_success_bonus(
    site: str,
    pos_tol: float,
    ori_tol: float,
    target_pos_fn: Callable[[StepContext], Float[Array, "B 3"]],
    target_quat_fn: Callable[[StepContext], Float[Array, "B 4"]],
):
    """Positive sparse bonus (0 or 1); 1 when the site is within pos_tol AND
    ori_tol of its commanded pose. Encourages precise, not just close,
    reaching -- gated, not shaped, so it cannot be exploited by hovering
    near (but never at) the target."""

    def fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
        pose = robot.site_pose(ctx.data, site)
        pos_ok = jnp.linalg.norm(pose[:, :3] - target_pos_fn(ctx), axis=-1) < pos_tol
        ori_err = orientation_error(target_quat_fn(ctx), pose[:, 3:])
        ori_ok = jnp.linalg.norm(ori_err, axis=-1) < ori_tol
        return (pos_ok & ori_ok).astype(jnp.float32)

    return fn
