"""Shared multi-effector plumbing for DiffIK and OSC.

Two things live here, both operating on **static** config (the loops below
unroll at trace time — no per-env Python loops anywhere):

1. ``group_by_priority`` buckets a task list into ascending priority levels
   at controller-construction time.
2. ``stack_effector_rows`` gathers, for one level, the Jacobian rows / task
   error / task velocity of every task at that level, stacked into one
   ``(B, m_l, ...)`` block — same-level tasks (e.g. two hands) couple
   through a single shared solve this way, per CLAUDE.md's "stacking
   Jacobians with priority/nullspace, not separate controllers" rule.

``effector_command_from_action`` is the other shared piece: turning a
normalized action vector into an :class:`EffectorCommand`, identical for
diff_ik and osc.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jaxtyping import Array, Float
from mujoco import mjx

from configs.control import EffectorTaskCfg
from controllers.base import EffectorCommand, broadcast_param
from controllers.orientation import orientation_error, quat_exp
from robots.robot import Robot
from sim.spatial import quat_mul
from sim.types import SimData

_IDENTITY_QUAT = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32)


def validate_tasks(tasks: tuple[EffectorTaskCfg, ...], robot: Robot) -> None:
    if not tasks:
        raise ValueError("diff_ik/osc requires at least one EffectorTaskCfg; got an empty tuple")
    for task in tasks:
        if task.site not in robot.cfg.ee_sites:
            raise ValueError(
                f"effector task site '{task.site}' not in RobotConfig.ee_sites "
                f"{robot.cfg.ee_sites}"
            )
        if task.priority < 0:
            raise ValueError(f"effector task priority must be >= 0, got {task.priority}")
        if task.target_mode == "absolute_box":
            for name in ("workspace_center", "workspace_half_extent"):
                value = getattr(task, name)
                if value is None or len(value) != 3:
                    raise ValueError(
                        f"effector task '{task.site}' has target_mode='absolute_box' "
                        f"but {name}={value!r}; it must be a 3-tuple"
                    )


@dataclass(frozen=True)
class LevelGroup:
    """One priority level: the tasks in it, and their index into the
    declared (config-order) task tuple / EffectorCommand arrays."""

    level: int
    indices: tuple[int, ...]
    tasks: tuple[EffectorTaskCfg, ...]

    @property
    def size(self) -> int:
        return sum(t.dims for t in self.tasks)


def group_by_priority(tasks: tuple[EffectorTaskCfg, ...]) -> tuple[LevelGroup, ...]:
    """Ascending-priority grouping, computed once at construction time."""
    levels = sorted({t.priority for t in tasks})
    groups = []
    for lvl in levels:
        idx = tuple(i for i, t in enumerate(tasks) if t.priority == lvl)
        groups.append(LevelGroup(level=lvl, indices=idx, tasks=tuple(tasks[i] for i in idx)))
    return tuple(groups)


def task_gains(tasks: tuple[EffectorTaskCfg, ...]) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Concatenated (m,) kp/kd for one level's tasks, in group order —
    precomputed once at construction, not per step."""
    kp = jnp.concatenate([broadcast_param(t.kp_task, t.dims, "kp_task") for t in tasks])
    kd = jnp.concatenate([broadcast_param(t.kd_task, t.dims, "kd_task") for t in tasks])
    return kp, kd


def _task_rows(
    robot: Robot,
    model: mjx.Model,
    data: SimData,
    task: EffectorTaskCfg,
    pos_des: Float[Array, "B 3"],
    quat_des: Float[Array, "B 4"],
) -> tuple[Float[Array, "B m nv"], Float[Array, "B m"], Float[Array, "B m"]]:
    """One task's rows: (J, e, xdot), m = task.dims (3 or 6)."""
    j6 = robot.site_jacobian(model, data, task.site)  # (B, 6, nv)
    pose = robot.site_pose(data, task.site)  # (B, 7)
    pos_cur, quat_cur = pose[..., :3], pose[..., 3:]
    xdot6 = jnp.einsum("bij,bj->bi", j6, data.qvel)  # (B, 6): [lin; ang]
    e_pos = pos_des - pos_cur
    e_rot = orientation_error(quat_des, quat_cur)
    if task.mode == "position":
        return j6[:, :3], e_pos, xdot6[:, :3]
    if task.mode == "orientation":
        return j6[:, 3:], e_rot, xdot6[:, 3:]
    return j6, jnp.concatenate([e_pos, e_rot], axis=-1), xdot6  # pose


def stack_effector_rows(
    robot: Robot,
    model: mjx.Model,
    data: SimData,
    group: LevelGroup,
    command: EffectorCommand,
) -> tuple[Float[Array, "B m nv"], Float[Array, "B m"], Float[Array, "B m"]]:
    """All tasks at ``group.level``, stacked: J (B, m_l, nv), e (B, m_l),
    xdot (B, m_l). m_l = sum(task.dims) over that level's tasks — static,
    known at trace time. Quaternions (w, x, y, z); orientation rows are
    world-frame axis-angle."""
    js, es, xs = [], [], []
    for idx, task in zip(group.indices, group.tasks):  # static: unrolls at trace time
        j, e, xd = _task_rows(robot, model, data, task, command.pos[:, idx], command.quat[:, idx])
        js.append(j)
        es.append(e)
        xs.append(xd)
    return jnp.concatenate(js, axis=1), jnp.concatenate(es, axis=1), jnp.concatenate(xs, axis=1)


def effector_command_from_action(
    tasks: tuple[EffectorTaskCfg, ...],
    action: Float[Array, "B A"],
    robot: Robot,
    model: mjx.Model,
    data: SimData,
) -> EffectorCommand:
    """[-1, 1] action -> EffectorCommand. Per-task slice determined by
    declared config order + task.dims (3 or 6); ALL scaling from config.

    ``relative_current``: p_des = p_cur + pos_scale*a_pos,
    q_des = exp(rot_scale*a_rot) (x) q_cur.
    ``absolute_box``: p_des = workspace_center + a_pos*workspace_half_extent
    (position only — orientation always uses the relative_current formula
    above regardless of target_mode; DESIGN.md does not specify an absolute
    orientation convention, see DECISIONS.md).
    """
    batch = action.shape[0]
    pos_list, quat_list = [], []
    offset = 0
    for task in tasks:  # static: unrolls at trace time
        d = task.dims
        a = action[:, offset : offset + d]
        offset += d
        pose = robot.site_pose(data, task.site)
        p_cur, q_cur = pose[..., :3], pose[..., 3:]

        if task.mode == "position":
            a_pos, a_rot = a[:, :3], None
        elif task.mode == "orientation":
            a_pos, a_rot = None, a[:, :3]
        else:  # pose: first 3 dims position, last 3 rotation
            a_pos, a_rot = a[:, :3], a[:, 3:]

        if a_pos is not None:
            if task.target_mode == "absolute_box":
                center = jnp.asarray(task.workspace_center, jnp.float32)
                half = jnp.asarray(task.workspace_half_extent, jnp.float32)
                p_des = center + a_pos * half
            else:
                p_des = p_cur + task.pos_scale * a_pos
        else:
            p_des = p_cur  # orientation-only: position unused (DESIGN.md §5.1)

        if a_rot is not None:
            q_des = quat_mul(quat_exp(task.rot_scale * a_rot), q_cur)
        else:
            q_des = jnp.broadcast_to(_IDENTITY_QUAT, (batch, 4))  # position-only: unused

        pos_list.append(p_des)
        quat_list.append(q_des)
    return EffectorCommand(pos=jnp.stack(pos_list, axis=1), quat=jnp.stack(quat_list, axis=1))
