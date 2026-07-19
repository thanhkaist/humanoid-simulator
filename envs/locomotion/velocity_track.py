"""LocomotionVelocityTrack: track a commanded planar base velocity
[vx, vy, yaw_rate]. Minimal reference task proving the Task/ObsSpec/
RewardManager abstractions on G1 -- scaffolding, not a tuned benchmark
(CLAUDE.md).

Simplifications recorded in DECISIONS.md: no non-foot-contact termination
(no torso/knee touch sensors are wired; base height + tilt already catch
the standard fall modes used by most legged-locomotion RL codebases), no
adaptive curriculum (``TaskState.curriculum`` is carried but never
updated). Push (``push_vel``) is a task-level privileged term below; DR
model fields (``ctx.dr.model_fields``) are attached generically by
``Env.__init__`` whenever configured, not by any task (Phase 5,
DECISIONS.md).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from envs.obs_spec import ObsTerm
from envs.registry import register_task
from envs.task import default_auto_reset
from envs.types import StepContext, TaskState
from robots.robot import Robot
from rewards.base import RewardTerm
from rewards.contact import feet_air_time_reward
from rewards.regularizers import (
    action_rate_penalty,
    ang_vel_xy_penalty,
    joint_limit_proximity_penalty,
    lin_vel_z_penalty,
    torque_penalty,
)
from rewards.tracking import track_ang_vel_yaw, track_lin_vel_xy
from sim.types import SimData


@dataclass(frozen=True)
class LocomotionConfig:
    vx_range: tuple[float, float] = (-1.0, 1.0)
    vy_range: tuple[float, float] = (-0.5, 0.5)
    yaw_rate_range: tuple[float, float] = (-1.0, 1.0)
    resample_interval_s: float = 5.0
    cmd_deadband: float = 0.1  # |cmd| below this: feet_air_time is NOT rewarded
    base_height_min: float = 0.5  # m; G1 home pelvis height is 0.784
    tilt_max_rad: float = 0.8  # rad from upright
    joint_init_noise: float = 0.05  # rad, uniform, added to the home keyframe
    tracking_sigma_lin: float = 0.25
    tracking_sigma_ang: float = 0.25
    joint_limit_margin: float = 0.05


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LocomotionCommand:
    velocity: Float[Array, "B 3"]  # vx, vy, yaw_rate
    feet_air_time: Float[Array, "B 2"]  # running swing duration
    feet_contact_prev: Bool[Array, "B 2"]
    feet_land_bonus: Float[Array, "B 2"]  # air time at the instant of landing this step, else 0
    elapsed_steps: Float[Array, "B"]  # monotonic within-episode counter, RNG entropy only


def _sample_velocity(cfg: LocomotionConfig, key: jax.Array) -> Float[Array, "B 3"]:
    batch = key.shape[0]

    def one(k):
        kx, ky, kw = jax.random.split(k, 3)
        vx = jax.random.uniform(kx, (), minval=cfg.vx_range[0], maxval=cfg.vx_range[1])
        vy = jax.random.uniform(ky, (), minval=cfg.vy_range[0], maxval=cfg.vy_range[1])
        wz = jax.random.uniform(kw, (), minval=cfg.yaw_rate_range[0], maxval=cfg.yaw_rate_range[1])
        return jnp.stack([vx, vy, wz])

    return jax.vmap(one)(key)


class LocomotionVelocityTrack:
    supported_controllers = frozenset({"joint_position", "joint_velocity", "joint_torque"})

    def __init__(self, cfg: LocomotionConfig, policy_dt: float) -> None:
        self._cfg = cfg
        self._policy_dt = float(policy_dt)
        self._resample_interval_steps = max(1, round(cfg.resample_interval_s / policy_dt))

    # ------------------------------------------------------------- obs/reward

    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]:
        def base_ang_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return robot.root_vel_base(ctx.data)[:, 3:]

        def gravity(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return robot.gravity_in_base(ctx.data)

        def command(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return ctx.task.command.velocity

        def joint_pos_rel(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return robot.joint_pos(ctx.data) - robot.default_joint_pos

        def joint_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return robot.joint_vel(ctx.data)

        def last_action(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return ctx.last_action

        def base_lin_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return robot.root_vel_base(ctx.data)[:, :3]

        def foot_contact(robot: Robot, ctx: StepContext) -> Float[Array, "B 2"]:
            return robot.contact_flags(ctx.data).astype(jnp.float32)

        def push_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return ctx.dr.push.push_vel

        return (
            ObsTerm("base_ang_vel", 3, base_ang_vel),
            ObsTerm("gravity_in_base", 3, gravity),
            ObsTerm("command", 3, command),
            ObsTerm("joint_pos_rel", robot.nj, joint_pos_rel),
            ObsTerm("joint_vel", robot.nj, joint_vel),
            ObsTerm("last_action", action_size, last_action),
            ObsTerm("base_lin_vel", 3, base_lin_vel, privileged=True),
            ObsTerm("foot_contact", 2, foot_contact, privileged=True),
            ObsTerm("push_vel", 3, push_vel, privileged=True),
        )

    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]:
        cfg = self._cfg
        return (
            RewardTerm(
                "track_lin_vel",
                track_lin_vel_xy(cfg.tracking_sigma_lin, lambda ctx: ctx.task.command.velocity[:, :2]),
            ),
            RewardTerm(
                "track_ang_vel",
                track_ang_vel_yaw(cfg.tracking_sigma_ang, lambda ctx: ctx.task.command.velocity[:, 2]),
            ),
            RewardTerm("lin_vel_z", lin_vel_z_penalty(), penalty=True),
            RewardTerm("ang_vel_xy", ang_vel_xy_penalty(), penalty=True),
            RewardTerm("torque", torque_penalty(), penalty=True),
            RewardTerm("action_rate", action_rate_penalty(), penalty=True),
            RewardTerm(
                "joint_limit_proximity", joint_limit_proximity_penalty(cfg.joint_limit_margin), penalty=True
            ),
            RewardTerm(
                "feet_air_time",
                feet_air_time_reward(
                    land_bonus_fn=lambda ctx: ctx.task.command.feet_land_bonus,
                    # Gate on TRANSLATIONAL command magnitude only: gating on
                    # the full [vx, vy, yaw_rate] norm (as an earlier version
                    # did) lets a pure-yaw command (vx=vy=0, common -- yaw_rate
                    # is sampled independently every resample) open the gate
                    # and farm air-time reward by taking showy in-place hops
                    # while spinning, with zero commanded translation.
                    gate_fn=lambda ctx: jnp.linalg.norm(ctx.task.command.velocity[:, :2], axis=-1)
                    > cfg.cmd_deadband,
                ),
            ),
        )

    # ------------------------------------------------------------- lifecycle

    def _sample_state(
        self, robot: Robot, data: SimData, key: jax.Array
    ) -> tuple[SimData, TaskState]:
        # key is already a (B,)-batched per-env key (envs/rng.py::episode_key).
        batch = data.qpos.shape[0]
        k_pose, k_vel = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
        noise = jax.vmap(
            lambda k: jax.random.uniform(
                k, (robot.nj,), minval=-self._cfg.joint_init_noise, maxval=self._cfg.joint_init_noise
            )
        )(k_pose)
        q = jnp.clip(robot.default_joint_pos + noise, robot.q_lo, robot.q_hi)
        qpos = jnp.broadcast_to(robot.default_qpos, (batch, robot.nq)).at[:, robot.q_adr].set(q)
        data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))

        velocity = _sample_velocity(self._cfg, k_vel)
        command = LocomotionCommand(
            velocity=velocity,
            feet_air_time=jnp.zeros((batch, 2), jnp.float32),
            feet_contact_prev=jnp.zeros((batch, 2), bool),
            feet_land_bonus=jnp.zeros((batch, 2), jnp.float32),
            elapsed_steps=jnp.zeros((batch,), jnp.float32),
        )
        state = TaskState(
            command=command,
            steps_since_resample=jnp.zeros((batch,), jnp.int32),
            curriculum=jnp.zeros((batch,), jnp.int32),
            metrics={"tracking_error": jnp.zeros((batch,), jnp.float32)},
        )
        return data, state

    def reset(self, robot: Robot, data: SimData, key: jax.Array) -> tuple[SimData, TaskState]:
        return self._sample_state(robot, data, key)

    def auto_reset(
        self, robot: Robot, data: SimData, key: jax.Array, prev: TaskState
    ) -> tuple[SimData, TaskState]:
        return default_auto_reset(self, robot, data, key, prev)

    def update(
        self, robot: Robot, data: SimData, state: TaskState, key: jax.Array
    ) -> TaskState:
        cmd: LocomotionCommand = state.command
        batch = data.qpos.shape[0]

        contact_now = robot.contact_flags(data)
        landed = contact_now & ~cmd.feet_contact_prev
        land_bonus = jnp.where(landed, cmd.feet_air_time, 0.0)
        air_time_next = jnp.where(contact_now, 0.0, cmd.feet_air_time + self._policy_dt)

        due = state.steps_since_resample + 1 >= self._resample_interval_steps
        # key is already a (B,)-batched per-env key (TASK_GOALS stream, fixed
        # for the whole episode); fold in the monotonic elapsed_steps counter
        # so successive resample events within one episode draw fresh values
        # instead of repeating (steps_since_resample itself resets to 0 at
        # every resample, so it cannot be used for this).
        resample_key = jax.vmap(jax.random.fold_in)(key, cmd.elapsed_steps.astype(jnp.uint32))
        fresh_velocity = _sample_velocity(self._cfg, resample_key)
        velocity_next = jnp.where(due[:, None], fresh_velocity, cmd.velocity)
        steps_since_resample_next = jnp.where(due, 0, state.steps_since_resample + 1)

        new_command = LocomotionCommand(
            velocity=velocity_next,
            feet_air_time=air_time_next,
            feet_contact_prev=contact_now,
            feet_land_bonus=land_bonus,
            elapsed_steps=cmd.elapsed_steps + 1.0,
        )
        v_xy = robot.root_vel_base(data)[:, :2]
        tracking_error = jnp.linalg.norm(v_xy - velocity_next[:, :2], axis=-1)
        return TaskState(
            command=new_command,
            steps_since_resample=steps_since_resample_next,
            curriculum=state.curriculum,
            metrics={"tracking_error": tracking_error},
        )

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        base_pose = robot.root_pose(ctx.data)
        height = base_pose[:, 2]
        gravity_z = robot.gravity_in_base(ctx.data)[:, 2]  # -1 upright, > -cos(tilt_max) too tilted
        tilted = gravity_z > -jnp.cos(self._cfg.tilt_max_rad)
        fallen = height < self._cfg.base_height_min
        return fallen | tilted


@register_task("locomotion_velocity_track")
def _make_locomotion_velocity_track(policy_dt: float) -> LocomotionVelocityTrack:
    return LocomotionVelocityTrack(LocomotionConfig(), policy_dt)
