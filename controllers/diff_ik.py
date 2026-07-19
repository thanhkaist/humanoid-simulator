"""DifferentialIKController: damped least-squares IK -> joint-position
targets, tracked by the same PD law as JointPositionController.

Per controller update, with per-level kinematic recursion (levels shared
with OSC via priority.py):

    dq = 0; N = I_nc
    for level l in ascending priority:
        J_l = stack_level(l)[..., controlled_cols]      # (B, m_l, nc)
        v_l = clip(k_ik * e_l, +/- v_max)
        Jp  = J_l @ N
        Jp+ = Jp^T (Jp Jp^T + lambda^2 I)^-1            # damped pinv, linear solve
        dq += Jp+ (v_l - J_l @ dq);  N = N (I - Jp+ Jp)
    dq += N @ (posture_kp * (q_default - q)[controlled]) # velocity-level posture
    dq  = clip(dq, +/- dq_max)
    q_target[controlled] = clamp(leash(q_target + dq*ctrl_dt), q_lo, q_hi)
    tau = clamp(to_actuator_order(kp*(q_target - q) - kd*qvel), +/- tau_lim)

Uncontrolled joints hold ``robot.default_joint_pos`` forever (never written
by the recursion) — a humanoid's legs/base typically should not move under
an arm IK command.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from mujoco import mjx

from configs.control import DiffIKCfg
from controllers.base import ActionTerm, EffectorCommand, broadcast_param, finalize_torques
from controllers.priority import (
    effector_command_from_action,
    group_by_priority,
    stack_effector_rows,
    validate_tasks,
)
from robots.robot import Robot
from sim.types import SimData


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DiffIKState:
    q_target: Float[Array, "B nj"]  # full-width; only controlled cols ever change
    kp_eff: Float[Array, "B nj"]
    kd_eff: Float[Array, "B nj"]


class DifferentialIKController:
    def __init__(self, cfg: DiffIKCfg, robot: Robot, ctrl_dt: float) -> None:
        validate_tasks(cfg.tasks, robot)
        self._groups = group_by_priority(cfg.tasks)
        self._damping = float(cfg.damping)
        self._k_ik = float(cfg.k_ik)
        self._v_max = float(cfg.v_max)
        self._dq_max = float(cfg.dq_max)
        self._posture_kp = float(cfg.posture_kp)
        self._leash = float(cfg.leash)
        self._ctrl_dt = float(ctrl_dt)
        self._tasks = cfg.tasks
        self._action_size = sum(t.dims for t in cfg.tasks)
        self._action_terms = tuple(
            ActionTerm(f"eff{i}_{t.site}_{t.mode}", t.dims) for i, t in enumerate(cfg.tasks)
        )

        names = cfg.controlled_joints if cfg.controlled_joints is not None else robot.cfg.joint_names
        if not names:
            raise ValueError(
                "DiffIKCfg.controlled_joints is empty: an IK controller with zero "
                "controlled dofs makes every effector task a permanent no-op"
            )
        self._controlled_canon = robot.joint_indices(names)  # (nc,) canonical joint indices
        self._dof_cols = robot.v_adr[self._controlled_canon]  # (nc,) columns into nv
        self._nc = len(names)
        self._q_default_c = robot.default_joint_pos[self._controlled_canon]
        self._q_lo_c = robot.q_lo[self._controlled_canon]
        self._q_hi_c = robot.q_hi[self._controlled_canon]

        nj = robot.nj
        self._kp = broadcast_param(cfg.kp, nj, "kp")
        self._kd = broadcast_param(cfg.kd, nj, "kd")

    @property
    def action_size(self) -> int:
        return self._action_size

    @property
    def action_terms(self) -> tuple[ActionTerm, ...]:
        return self._action_terms

    def reset(
        self, robot: Robot, model: mjx.Model, data: SimData, gain_scale: Float[Array, "B nj"]
    ) -> DiffIKState:
        batch = data.qpos.shape[0]
        return DiffIKState(
            q_target=jnp.broadcast_to(robot.default_joint_pos, (batch, robot.nj)),
            kp_eff=self._kp * gain_scale,
            kd_eff=self._kd * gain_scale,
        )

    def command_from_action(
        self, action: Float[Array, "B A"], robot: Robot, model: mjx.Model, data: SimData
    ) -> EffectorCommand:
        return effector_command_from_action(self._tasks, action, robot, model, data)

    def compute_torques(
        self,
        robot: Robot,
        model: mjx.Model,
        data: SimData,
        command: EffectorCommand,
        ctrl_state: DiffIKState,
    ) -> tuple[Float[Array, "B nu"], DiffIKState]:
        q = robot.joint_pos(data)
        batch = q.shape[0]
        dtype = q.dtype

        dq = jnp.zeros((batch, self._nc), dtype)
        eye_nc = jnp.broadcast_to(jnp.eye(self._nc, dtype=dtype), (batch, self._nc, self._nc))
        n_proj = eye_nc
        for group in self._groups:  # static: ascending priority, unrolls at trace time
            j_full, e, _xdot = stack_effector_rows(robot, model, data, group, command)
            j_l = jnp.take(j_full, self._dof_cols, axis=2)  # (B, m, nc)
            v_l = jnp.clip(self._k_ik * e, -self._v_max, self._v_max)
            jp = j_l @ n_proj  # (B, m, nc)
            m = group.size
            lam2_i = (self._damping**2) * jnp.eye(m, dtype=dtype)
            inner = jp @ jnp.swapaxes(jp, -1, -2) + lam2_i  # (B, m, m)
            jp_pinv_t = jnp.linalg.solve(inner, jp)  # = Jp+^T, (B, m, nc)
            jp_pinv = jnp.swapaxes(jp_pinv_t, -1, -2)  # (B, nc, m)
            resid = v_l - jnp.einsum("bmc,bc->bm", j_l, dq)
            dq = dq + jnp.einsum("bcm,bm->bc", jp_pinv, resid)
            n_proj = n_proj @ (eye_nc - jp_pinv @ jp)

        q_c = jnp.take(q, self._controlled_canon, axis=1)
        posture_vel = self._posture_kp * (self._q_default_c - q_c)
        dq = dq + jnp.einsum("bij,bj->bi", n_proj, posture_vel)
        dq = jnp.clip(dq, -self._dq_max, self._dq_max)

        q_target_c = jnp.take(ctrl_state.q_target, self._controlled_canon, axis=1)
        raw = q_target_c + dq * self._ctrl_dt
        leashed = q_c + jnp.clip(raw - q_c, -self._leash, self._leash)
        q_target_c_new = jnp.clip(leashed, self._q_lo_c, self._q_hi_c)
        q_target_new = ctrl_state.q_target.at[:, self._controlled_canon].set(q_target_c_new)

        tau_j = ctrl_state.kp_eff * (q_target_new - q) - ctrl_state.kd_eff * robot.joint_vel(data)
        tau = finalize_torques(robot, tau_j)
        return tau, replace(ctrl_state, q_target=q_target_new)
