"""ManipulationReach: right-hand reaches a randomly sampled pose near its
resting position. Contact-free v1 (DESIGN.md); the grasp variant (table +
box on ``g1_with_hands.xml``) is deferred -- see DECISIONS.md.

Deviation from DESIGN.md flagged: the design text says "pelvis welded"; this
implementation instead uses G1's normal floating base, relying on the
diff_ik/osc posture-hold mechanism (uncontrolled/nullspace joints settle to
``default_joint_pos``) and the same fall-detection termination as
locomotion. This avoids a second G1 scene/Robot variant; the trade-off is
that whole-body balance is not actively solved here (fine for the short
smoke tests this reference task is built for -- CLAUDE.md: scaffolding, not
a benchmark -- but a real training run reaching aggressively could topple
the robot without further work).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from controllers.orientation import orientation_error
from envs.obs_spec import ObsTerm
from envs.registry import register_task
from envs.task import default_auto_reset
from envs.types import StepContext, TaskState
from robots.robot import Robot
from rewards.base import RewardTerm
from rewards.regularizers import action_rate_penalty, joint_vel_penalty
from rewards.tracking import effector_success_bonus, track_effector_orientation, track_effector_position
from sim.spatial import quat_conj, quat_mul, quat_rotate_inv
from sim.types import SimData

RIGHT_ARM_JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


@dataclass(frozen=True)
class ReachConfig:
    site: str = "right_palm"
    torso_body: str = "torso_link"
    workspace_offset: tuple[float, float, float] = (0.12, -0.05, 0.05)  # relative to rest pos
    workspace_half_extent: tuple[float, float, float] = (0.12, 0.12, 0.12)
    success_pos_tol: float = 0.05
    success_ori_tol: float = 0.3
    success_hold_steps: int = 10
    reach_sigma_pos: float = 0.15
    reach_sigma_ori: float = 0.6
    goal_ori_range: float = 0.3  # rad; rotation-vector component sampled in [-range, range]
    joint_init_noise: float = 0.05
    base_height_min: float = 0.5
    tilt_max_rad: float = 0.8


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ReachCommand:
    goal_pos: Float[Array, "B 3"]
    goal_quat: Float[Array, "B 4"]
    hold_steps: Float[Array, "B"]
    elapsed_steps: Float[Array, "B"]  # monotonic, RNG entropy only


def _sample_goal(
    cfg: ReachConfig, rest_pos: Float[Array, "3"], key: jax.Array
) -> tuple[Float[Array, "B 3"], Float[Array, "B 4"]]:
    """key: (B,)-batched per-env key."""

    def one(k):
        kp, kq = jax.random.split(k)
        offset = jax.random.uniform(
            kp, (3,), minval=-jnp.asarray(cfg.workspace_half_extent), maxval=jnp.asarray(cfg.workspace_half_extent)
        )
        pos = rest_pos + jnp.asarray(cfg.workspace_offset) + offset
        rotvec = jax.random.uniform(kq, (3,), minval=-cfg.goal_ori_range, maxval=cfg.goal_ori_range)
        angle = jnp.linalg.norm(rotvec)
        axis = rotvec / jnp.maximum(angle, 1e-8)
        quat = jnp.concatenate([jnp.cos(angle / 2)[None], jnp.sin(angle / 2) * axis])
        return pos, quat

    return jax.vmap(one)(key)


class ManipulationReach:
    supported_controllers = frozenset(
        {"joint_position", "joint_velocity", "joint_torque", "diff_ik", "osc"}
    )

    def __init__(self, cfg: ReachConfig) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------- obs/reward

    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]:
        cfg = self._cfg
        arm_idx = robot.joint_indices(RIGHT_ARM_JOINTS)

        def arm_joint_pos(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            return jnp.take(robot.joint_pos(ctx.data), arm_idx, axis=1)

        def arm_joint_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            return jnp.take(robot.joint_vel(ctx.data), arm_idx, axis=1)

        def hand_pose(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            return robot.site_pose(ctx.data, cfg.site)

        def goal_in_torso(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            torso = robot.body_pose(ctx.data, cfg.torso_body)
            torso_pos, torso_quat = torso[:, :3], torso[:, 3:]
            rel_pos = jax.vmap(quat_rotate_inv)(torso_quat, ctx.task.command.goal_pos - torso_pos)
            rel_quat = jax.vmap(quat_mul)(jax.vmap(quat_conj)(torso_quat), ctx.task.command.goal_quat)
            return jnp.concatenate([rel_pos, rel_quat], axis=-1)

        def last_action(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return ctx.last_action

        def goal_error(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return robot.site_pose(ctx.data, cfg.site)[:, :3] - ctx.task.command.goal_pos

        return (
            ObsTerm("arm_joint_pos", 7, arm_joint_pos),
            ObsTerm("arm_joint_vel", 7, arm_joint_vel),
            ObsTerm("hand_pose", 7, hand_pose),
            ObsTerm("goal_in_torso", 7, goal_in_torso),
            ObsTerm("last_action", action_size, last_action),
            ObsTerm("goal_error", 3, goal_error, privileged=True),
        )

    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]:
        cfg = self._cfg
        return (
            RewardTerm(
                "reach_pos",
                track_effector_position(cfg.site, cfg.reach_sigma_pos, lambda ctx: ctx.task.command.goal_pos),
            ),
            RewardTerm(
                "reach_ori",
                track_effector_orientation(
                    cfg.site, cfg.reach_sigma_ori, lambda ctx: ctx.task.command.goal_quat
                ),
            ),
            RewardTerm(
                "success_bonus",
                effector_success_bonus(
                    cfg.site,
                    cfg.success_pos_tol,
                    cfg.success_ori_tol,
                    lambda ctx: ctx.task.command.goal_pos,
                    lambda ctx: ctx.task.command.goal_quat,
                ),
            ),
            RewardTerm("action_rate", action_rate_penalty(), penalty=True),
            RewardTerm("joint_vel", joint_vel_penalty(), penalty=True),
        )

    # ------------------------------------------------------------- lifecycle

    def _sample_state(
        self, robot: Robot, data: SimData, key: jax.Array
    ) -> tuple[SimData, TaskState]:
        cfg = self._cfg
        batch = data.qpos.shape[0]
        k_pose, k_goal = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
        noise = jax.vmap(
            lambda k: jax.random.uniform(k, (robot.nj,), minval=-cfg.joint_init_noise, maxval=cfg.joint_init_noise)
        )(k_pose)
        q = jnp.clip(robot.default_joint_pos + noise, robot.q_lo, robot.q_hi)
        qpos = jnp.broadcast_to(robot.default_qpos, (batch, robot.nq)).at[:, robot.q_adr].set(q)
        data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))

        rest_pos = robot.nominal_site_pos(cfg.site)
        goal_pos, goal_quat = _sample_goal(cfg, rest_pos, k_goal)
        command = ReachCommand(
            goal_pos=goal_pos,
            goal_quat=goal_quat,
            hold_steps=jnp.zeros((batch,), jnp.float32),
            elapsed_steps=jnp.zeros((batch,), jnp.float32),
        )
        state = TaskState(
            command=command,
            steps_since_resample=jnp.zeros((batch,), jnp.int32),
            curriculum=jnp.zeros((batch,), jnp.int32),
            metrics={"pos_error": jnp.zeros((batch,), jnp.float32)},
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
        cmd: ReachCommand = state.command
        batch = data.qpos.shape[0]

        pose = robot.site_pose(data, cfg.site)
        pos_err = jnp.linalg.norm(pose[:, :3] - cmd.goal_pos, axis=-1)
        ori_err = jnp.linalg.norm(orientation_error(cmd.goal_quat, pose[:, 3:]), axis=-1)
        within = (pos_err < cfg.success_pos_tol) & (ori_err < cfg.success_ori_tol)
        # Monotonic (never reset to 0 on a brief exit from tolerance): a
        # reward-hacking guard flagged by adversarial review -- resetting to
        # 0 on every exit lets a policy dodge in/out of tolerance to keep
        # collecting success_bonus at the CURRENT (already-solved) goal
        # forever, since it never accumulates the streak needed to trigger
        # `due` and advance to a new, harder goal.
        hold_next = jnp.where(within, cmd.hold_steps + 1.0, cmd.hold_steps)
        due = hold_next >= cfg.success_hold_steps

        rest_pos = robot.nominal_site_pos(cfg.site)
        resample_key = jax.vmap(jax.random.fold_in)(key, cmd.elapsed_steps.astype(jnp.uint32))
        fresh_pos, fresh_quat = _sample_goal(cfg, rest_pos, resample_key)
        goal_pos_next = jnp.where(due[:, None], fresh_pos, cmd.goal_pos)
        goal_quat_next = jnp.where(due[:, None], fresh_quat, cmd.goal_quat)
        hold_next = jnp.where(due, 0.0, hold_next)

        new_command = ReachCommand(
            goal_pos=goal_pos_next,
            goal_quat=goal_quat_next,
            hold_steps=hold_next,
            elapsed_steps=cmd.elapsed_steps + 1.0,
        )
        return TaskState(
            command=new_command,
            steps_since_resample=state.steps_since_resample + 1,
            curriculum=state.curriculum,
            metrics={"pos_error": pos_err},
        )

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        base_pose = robot.root_pose(ctx.data)
        height = base_pose[:, 2]
        gravity_z = robot.gravity_in_base(ctx.data)[:, 2]
        tilted = gravity_z > -jnp.cos(self._cfg.tilt_max_rad)
        fallen = height < self._cfg.base_height_min
        return fallen | tilted


@register_task("manipulation_reach")
def _make_manipulation_reach(policy_dt: float) -> ManipulationReach:
    del policy_dt  # unused: reach has no real-time bookkeeping
    return ManipulationReach(ReachConfig())
