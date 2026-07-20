"""ManipulationGrasp: right-hand picks up a box off a table (DESIGN.md
section 10b) -- the contact variant `reach.py` deferred. Runs on
``g1_hands_grasp_robot_config()`` (43-DoF G1-with-hands + table + box),
NOT the bare no-hands G1 the other reference tasks share.

Deviation from DESIGN.md flagged (same one `reach.py` already flags, and for
the same reason): the design text says "pelvis welded"; this uses G1's
normal floating base with the same fall-detection termination as
locomotion/reach, avoiding a THIRD G1 scene/Robot variant. Single-hand
(right) grasp only in v1, matching `reach.py`'s own scope precedent.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import mujoco
from jaxtyping import Array, Bool, Float

from envs.obs_spec import ObsTerm
from envs.registry import register_task
from envs.task import default_auto_reset
from envs.types import StepContext, TaskState
from robots.robot import Robot
from rewards.base import RewardTerm
from rewards.regularizers import action_rate_penalty, joint_vel_penalty
from sim.spatial import quat_conj, quat_mul, quat_rotate_inv
from sim.types import SimData

RIGHT_ARM_AND_HAND_JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    "right_hand_thumb_0_joint",
    "right_hand_thumb_1_joint",
    "right_hand_thumb_2_joint",
    "right_hand_middle_0_joint",
    "right_hand_middle_1_joint",
    "right_hand_index_0_joint",
    "right_hand_index_1_joint",
)


@dataclass(frozen=True)
class GraspConfig:
    site: str = "right_palm"
    torso_body: str = "torso_link"
    object_body: str = "grasp_object"
    object_joint: str = "grasp_object_joint"
    # Fingertip sensors that count as "grasping" (RobotConfig.contact_sensors,
    # right hand only -- v1 is single-hand).
    contact_sensors: tuple[str, ...] = (
        "right_hand_thumb_2_link_touch_sensor",
        "right_hand_middle_1_link_touch_sensor",
        "right_hand_index_1_link_touch_sensor",
    )
    min_grasp_contacts: int = 2  # of the 3 right-hand sensors above
    lift_height: float = 0.10  # m above the object's spawn height counted as "lifted"
    object_xy_noise: float = 0.03  # m, uniform +/- jitter at reset (stays on the table)
    joint_init_noise: float = 0.05
    base_height_min: float = 0.5
    tilt_max_rad: float = 0.8
    # Table top is at world z=0.5 (scene_hands_grasp.xml); the object spawns
    # resting on it at z=0.53. This threshold sits well below the table
    # surface so it only fires on a genuine drop/roll-off, never on normal
    # lift/settle motion.
    min_object_height: float = 0.3


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class GraspCommand:
    initial_object_z: Float[Array, "B"]  # spawn height, the +lift reward's baseline


def _object_qpos_adr(robot: Robot, joint_name: str) -> int:
    jid = mujoco.mj_name2id(robot.mj_model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if jid < 0:
        raise KeyError(f"joint '{joint_name}' not in model")
    return int(robot.mj_model.jnt_qposadr[jid])


def _right_hand_contact_flags(robot: Robot, data: SimData, cfg: GraspConfig) -> Bool[Array, "B 3"]:
    """Flags for exactly `cfg.contact_sensors` (the 3 right-hand fingertip
    sensors) -- NOT `robot.contact_flags`, which covers all of
    `RobotConfig.contact_sensors` (both hands, 6 sensors): a v1 single-hand
    grasp task must not reward/gate on an incidental LEFT-hand touch."""
    norms = jnp.stack(
        [jnp.linalg.norm(robot.sensor(data, n), axis=-1) for n in cfg.contact_sensors], axis=-1
    )
    return norms > robot.cfg.contact_force_threshold


class ManipulationGrasp:
    supported_controllers = frozenset(
        {"joint_position", "joint_velocity", "joint_torque", "diff_ik", "osc"}
    )

    def __init__(self, cfg: GraspConfig) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------- obs/reward

    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]:
        cfg = self._cfg
        arm_idx = robot.joint_indices(RIGHT_ARM_AND_HAND_JOINTS)

        def arm_joint_pos(robot: Robot, ctx: StepContext) -> Float[Array, "B 14"]:
            return jnp.take(robot.joint_pos(ctx.data), arm_idx, axis=1)

        def arm_joint_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B 14"]:
            return jnp.take(robot.joint_vel(ctx.data), arm_idx, axis=1)

        def hand_pose(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            return robot.site_pose(ctx.data, cfg.site)

        def object_in_torso(robot: Robot, ctx: StepContext) -> Float[Array, "B 7"]:
            # Object pose is treated as deployable (a stand-in for a
            # perception module's output), matching reach.py's goal_in_torso
            # precedent -- knowing where the object is is the whole point of
            # a grasp policy, the same way knowing the goal is for reach.
            torso = robot.body_pose(ctx.data, cfg.torso_body)
            torso_pos, torso_quat = torso[:, :3], torso[:, 3:]
            obj = robot.body_pose(ctx.data, cfg.object_body)
            rel_pos = jax.vmap(quat_rotate_inv)(torso_quat, obj[:, :3] - torso_pos)
            rel_quat = jax.vmap(quat_mul)(jax.vmap(quat_conj)(torso_quat), obj[:, 3:])
            return jnp.concatenate([rel_pos, rel_quat], axis=-1)

        def last_action(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return ctx.last_action

        def grasp_contact_flags(robot: Robot, ctx: StepContext) -> Float[Array, "B 3"]:
            return _right_hand_contact_flags(robot, ctx.data, cfg).astype(jnp.float32)

        def lift_error(robot: Robot, ctx: StepContext) -> Float[Array, "B 1"]:
            z = robot.body_pose(ctx.data, cfg.object_body)[:, 2]
            return (z - ctx.task.command.initial_object_z)[:, None]

        return (
            ObsTerm("arm_joint_pos", 14, arm_joint_pos),
            ObsTerm("arm_joint_vel", 14, arm_joint_vel),
            ObsTerm("hand_pose", 7, hand_pose),
            ObsTerm("object_in_torso", 7, object_in_torso),
            ObsTerm("last_action", action_size, last_action),
            ObsTerm("grasp_contact_flags", 3, grasp_contact_flags, privileged=True),
            ObsTerm("lift_error", 1, lift_error, privileged=True),
        )

    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]:
        cfg = self._cfg

        def lift_fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            """Positive; fraction of `lift_height` gained above spawn,
            clipped to [0, 1] and GATED on an active grasp (>= min_grasp_
            contacts fingertip sensors). Reward-hacking guard, PARTIAL (see
            DECISIONS.md grasp section, adversarial review): self-collision
            pruning already makes a forearm-shove impossible (only palm/
            wrist and hand-region geoms can touch anything), and
            scene_hands_grasp.xml excludes contact between each hand's 3
            sensor-bearing fingertip links so a policy can't curl them
            against EACH OTHER to fake the gate with nothing in hand. NOT
            closed: MuJoCo touch sensors are zone-based, not geom-pair
            specific (DESIGN.md), so a fingertip resting on the TABLE
            (which sits at the same height as the object) still satisfies
            this gate without touching the object -- an accepted v1
            limitation, flagged rather than silently left implicit."""
            z = robot.body_pose(ctx.data, cfg.object_body)[:, 2]
            gained = jnp.clip((z - ctx.task.command.initial_object_z) / cfg.lift_height, 0.0, 1.0)
            n_contacts = jnp.sum(_right_hand_contact_flags(robot, ctx.data, cfg).astype(jnp.int32), axis=-1)
            gated = n_contacts >= cfg.min_grasp_contacts
            return jnp.where(gated, gained, 0.0)

        def grasp_contact_fn(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            """Positive; fraction of the 3 right-hand fingertip sensors
            currently in contact (force norm > threshold). Rewards
            establishing/maintaining contact independent of whether a lift
            has happened yet, so the policy gets signal before it has
            learned to lift at all. Shares `lift_fn`'s partial-gate
            limitation (table contact, not just object contact, can
            satisfy this) -- same accepted v1 scope, see DECISIONS.md."""
            return jnp.mean(_right_hand_contact_flags(robot, ctx.data, cfg).astype(jnp.float32), axis=-1)

        return (
            RewardTerm("lift", lift_fn),
            RewardTerm("grasp_contact", grasp_contact_fn),
            RewardTerm("action_rate", action_rate_penalty(), penalty=True),
            RewardTerm("joint_vel", joint_vel_penalty(), penalty=True),
        )

    # ------------------------------------------------------------- lifecycle

    def _sample_state(
        self, robot: Robot, data: SimData, key: jax.Array
    ) -> tuple[SimData, TaskState]:
        cfg = self._cfg
        batch = data.qpos.shape[0]
        k_pose, k_obj = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
        noise = jax.vmap(
            lambda k: jax.random.uniform(k, (robot.nj,), minval=-cfg.joint_init_noise, maxval=cfg.joint_init_noise)
        )(k_pose)
        q = jnp.clip(robot.default_joint_pos + noise, robot.q_lo, robot.q_hi)
        qpos = jnp.broadcast_to(robot.default_qpos, (batch, robot.nq)).at[:, robot.q_adr].set(q)

        obj_adr = _object_qpos_adr(robot, cfg.object_joint)
        xy_noise = jax.vmap(
            lambda k: jax.random.uniform(k, (2,), minval=-cfg.object_xy_noise, maxval=cfg.object_xy_noise)
        )(k_obj)
        obj_xy0 = qpos[:, obj_adr:obj_adr + 2]
        qpos = qpos.at[:, obj_adr:obj_adr + 2].set(obj_xy0 + xy_noise)
        data = data.replace(qpos=qpos, qvel=jnp.zeros_like(data.qvel))

        initial_object_z = jnp.full((batch,), robot.default_qpos[obj_adr + 2], jnp.float32)
        command = GraspCommand(initial_object_z=initial_object_z)
        state = TaskState(
            command=command,
            steps_since_resample=jnp.zeros((batch,), jnp.int32),
            curriculum=jnp.zeros((batch,), jnp.int32),
            metrics={"lift_height": jnp.zeros((batch,), jnp.float32)},
        )
        return data, state

    def reset(self, robot: Robot, data: SimData, key: jax.Array) -> tuple[SimData, TaskState]:
        return self._sample_state(robot, data, key)

    def auto_reset(
        self, robot: Robot, data: SimData, key: jax.Array, prev: TaskState
    ) -> tuple[SimData, TaskState]:
        return default_auto_reset(self, robot, data, key, prev)

    def update(self, robot: Robot, data: SimData, state: TaskState, key: jax.Array) -> TaskState:
        del key  # grasp has no per-step command resampling
        z = robot.body_pose(data, self._cfg.object_body)[:, 2]
        return TaskState(
            command=state.command,
            steps_since_resample=state.steps_since_resample + 1,
            curriculum=state.curriculum,
            metrics={"lift_height": z - state.command.initial_object_z},
        )

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        base_pose = robot.root_pose(ctx.data)
        height = base_pose[:, 2]
        gravity_z = robot.gravity_in_base(ctx.data)[:, 2]
        tilted = gravity_z > -jnp.cos(self._cfg.tilt_max_rad)
        fallen = height < self._cfg.base_height_min
        object_z = robot.body_pose(ctx.data, self._cfg.object_body)[:, 2]
        dropped = object_z < self._cfg.min_object_height
        return fallen | tilted | dropped


@register_task("manipulation_grasp")
def _make_manipulation_grasp(policy_dt: float) -> ManipulationGrasp:
    del policy_dt  # unused: grasp has no real-time bookkeeping
    return ManipulationGrasp(GraspConfig())
