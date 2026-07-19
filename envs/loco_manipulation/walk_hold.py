"""WalkWhileHold: track a base velocity command (as LocomotionVelocityTrack)
while holding the right hand at a fixed offset in the PELVIS frame
(tray-carry). Reuses locomotion's reward terms verbatim -- the
composability payoff DESIGN.md calls for -- plus two new hand-tracking
terms. The priority-stacking smoke test: OSC runs the hand at priority 0
with whole-body posture in the nullspace.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from controllers.orientation import orientation_error, quat_exp
from envs.locomotion.velocity_track import LocomotionConfig, _sample_velocity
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
from rewards.tracking import track_ang_vel_yaw, track_effector_orientation, track_effector_position, track_lin_vel_xy
from sim.spatial import quat_conj, quat_mul, quat_rotate, quat_rotate_inv
from sim.types import SimData


@dataclass(frozen=True)
class WalkHoldConfig:
    locomotion: LocomotionConfig = LocomotionConfig()
    site: str = "right_palm"
    hand_offset_pelvis: tuple[float, float, float] = (0.25, -0.2, -0.1)
    hand_quat_pelvis: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    tracking_sigma_pos: float = 0.1
    tracking_sigma_ori: float = 0.5
    hand_deviation_limit: float = 0.6  # m; safety termination


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class WalkHoldCommand:
    velocity: Float[Array, "B 3"]
    hand_offset_pelvis: Float[Array, "B 3"]
    hand_quat_pelvis: Float[Array, "B 4"]
    feet_air_time: Float[Array, "B 2"]
    feet_contact_prev: Bool[Array, "B 2"]
    feet_land_bonus: Float[Array, "B 2"]
    elapsed_steps: Float[Array, "B"]


def _hand_target_world(robot: Robot, ctx: StepContext) -> tuple[Float[Array, "B 3"], Float[Array, "B 4"]]:
    pelvis = robot.root_pose(ctx.data)
    pelvis_pos, pelvis_quat = pelvis[:, :3], pelvis[:, 3:]
    pos = pelvis_pos + jax.vmap(quat_rotate)(pelvis_quat, ctx.task.command.hand_offset_pelvis)
    quat = jax.vmap(quat_mul)(pelvis_quat, ctx.task.command.hand_quat_pelvis)
    return pos, quat


class WalkWhileHold:
    supported_controllers = frozenset({"joint_position", "osc"})

    def __init__(self, cfg: WalkHoldConfig, policy_dt: float) -> None:
        self._cfg = cfg
        self._policy_dt = float(policy_dt)
        self._resample_interval_steps = max(
            1, round(cfg.locomotion.resample_interval_s / policy_dt)
        )

    # ------------------------------------------------------------- obs/reward

    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]:
        cfg = self._cfg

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

        def hand_target(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            return jnp.concatenate(
                [ctx.task.command.hand_offset_pelvis, ctx.task.command.hand_quat_pelvis], axis=-1
            )

        def hand_pos_error_pelvis(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            pelvis = robot.root_pose(ctx.data)
            hand_pos = robot.site_pose(ctx.data, cfg.site)[:, :3]
            hand_rel = jax.vmap(quat_rotate_inv)(pelvis[:, 3:], hand_pos - pelvis[:, :3])
            return hand_rel - ctx.task.command.hand_offset_pelvis

        def hand_ori_error(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            _, target_quat = _hand_target_world(robot, ctx)
            hand_quat = robot.site_pose(ctx.data, cfg.site)[:, 3:]
            return orientation_error(target_quat, hand_quat)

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
            ObsTerm("hand_target", 7, hand_target),
            ObsTerm("hand_pos_error_pelvis", 3, hand_pos_error_pelvis),
            ObsTerm("hand_ori_error", 3, hand_ori_error),
            ObsTerm("base_lin_vel", 3, base_lin_vel, privileged=True),
            ObsTerm("foot_contact", 2, foot_contact, privileged=True),
            ObsTerm("push_vel", 3, push_vel, privileged=True),
        )

    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]:
        cfg = self._cfg

        def target_pos(ctx: StepContext) -> Float[Array, "B 3"]:
            pos, _ = _hand_target_world(robot, ctx)
            return pos

        def target_quat(ctx: StepContext) -> Float[Array, "B 4"]:
            _, quat = _hand_target_world(robot, ctx)
            return quat

        def hand_vel_penalty_fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return jnp.sum(robot.site_vel(ctx.model, ctx.data, cfg.site) ** 2, axis=-1)

        return (
            # Reused verbatim from locomotion's reward library (DESIGN.md's
            # composability payoff) -- same factories, same semantics.
            RewardTerm(
                "track_lin_vel",
                track_lin_vel_xy(
                    cfg.locomotion.tracking_sigma_lin, lambda ctx: ctx.task.command.velocity[:, :2]
                ),
            ),
            RewardTerm(
                "track_ang_vel",
                track_ang_vel_yaw(
                    cfg.locomotion.tracking_sigma_ang, lambda ctx: ctx.task.command.velocity[:, 2]
                ),
            ),
            RewardTerm("lin_vel_z", lin_vel_z_penalty(), penalty=True),
            RewardTerm("ang_vel_xy", ang_vel_xy_penalty(), penalty=True),
            RewardTerm("torque", torque_penalty(), penalty=True),
            RewardTerm("action_rate", action_rate_penalty(), penalty=True),
            RewardTerm(
                "joint_limit_proximity",
                joint_limit_proximity_penalty(cfg.locomotion.joint_limit_margin),
                penalty=True,
            ),
            RewardTerm(
                "feet_air_time",
                feet_air_time_reward(
                    land_bonus_fn=lambda ctx: ctx.task.command.feet_land_bonus,
                    # Translational magnitude only -- see the identical fix
                    # (and rationale) in locomotion/velocity_track.py.
                    gate_fn=lambda ctx: jnp.linalg.norm(ctx.task.command.velocity[:, :2], axis=-1)
                    > cfg.locomotion.cmd_deadband,
                ),
            ),
            # New for this task:
            RewardTerm("track_hand_pos", track_effector_position(cfg.site, cfg.tracking_sigma_pos, target_pos)),
            RewardTerm(
                "track_hand_ori", track_effector_orientation(cfg.site, cfg.tracking_sigma_ori, target_quat)
            ),
            RewardTerm("hand_vel", hand_vel_penalty_fn, penalty=True),
        )

    # ------------------------------------------------------------- lifecycle

    def _sample_state(
        self, robot: Robot, data: SimData, key: jax.Array
    ) -> tuple[SimData, TaskState]:
        cfg = self._cfg
        batch = data.qpos.shape[0]
        k_pose, k_vel = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
        noise = jax.vmap(
            lambda k: jax.random.uniform(
                k, (robot.nj,), minval=-cfg.locomotion.joint_init_noise, maxval=cfg.locomotion.joint_init_noise
            )
        )(k_pose)
        q = jnp.clip(robot.default_joint_pos + noise, robot.q_lo, robot.q_hi)
        qpos = jnp.broadcast_to(robot.default_qpos, (batch, robot.nq)).at[:, robot.q_adr].set(q)
        data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))

        velocity = _sample_velocity(cfg.locomotion, k_vel)
        command = WalkHoldCommand(
            velocity=velocity,
            hand_offset_pelvis=jnp.broadcast_to(jnp.asarray(cfg.hand_offset_pelvis), (batch, 3)),
            hand_quat_pelvis=jnp.broadcast_to(jnp.asarray(cfg.hand_quat_pelvis), (batch, 4)),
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

    def update(self, robot: Robot, data: SimData, state: TaskState, key: jax.Array) -> TaskState:
        cfg = self._cfg
        cmd: WalkHoldCommand = state.command
        batch = data.qpos.shape[0]

        contact_now = robot.contact_flags(data)
        landed = contact_now & ~cmd.feet_contact_prev
        land_bonus = jnp.where(landed, cmd.feet_air_time, 0.0)
        air_time_next = jnp.where(contact_now, 0.0, cmd.feet_air_time + self._policy_dt)

        due = state.steps_since_resample + 1 >= self._resample_interval_steps
        resample_key = jax.vmap(jax.random.fold_in)(key, cmd.elapsed_steps.astype(jnp.uint32))
        fresh_velocity = _sample_velocity(cfg.locomotion, resample_key)
        velocity_next = jnp.where(due[:, None], fresh_velocity, cmd.velocity)
        steps_since_resample_next = jnp.where(due, 0, state.steps_since_resample + 1)

        new_command = WalkHoldCommand(
            velocity=velocity_next,
            hand_offset_pelvis=cmd.hand_offset_pelvis,
            hand_quat_pelvis=cmd.hand_quat_pelvis,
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
        gravity_z = robot.gravity_in_base(ctx.data)[:, 2]
        tilted = gravity_z > -jnp.cos(self._cfg.locomotion.tilt_max_rad)
        fallen = height < self._cfg.locomotion.base_height_min

        pelvis = robot.root_pose(ctx.data)
        hand_pos = robot.site_pose(ctx.data, self._cfg.site)[:, :3]
        hand_rel = jax.vmap(quat_rotate_inv)(pelvis[:, 3:], hand_pos - pelvis[:, :3])
        deviated = (
            jnp.linalg.norm(hand_rel - ctx.task.command.hand_offset_pelvis, axis=-1)
            > self._cfg.hand_deviation_limit
        )
        return fallen | tilted | deviated


@register_task("loco_manipulation_walk_hold")
def _make_walk_while_hold(policy_dt: float) -> WalkWhileHold:
    return WalkWhileHold(WalkHoldConfig(), policy_dt)
