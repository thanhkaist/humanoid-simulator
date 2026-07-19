"""OperationalSpaceController: task-space impedance + dynamically consistent
nullspace posture control.

Multi-effector priority stacking (shared with diff_ik via priority.py):

    N = I_nv;  tau = qfrc_bias
    for level l in ascending priority:      # k same-level tasks stack to (B, 6k, nv)
        J_l, e_l, xdot_l = stack_effector_rows(level=l)
        Jp   = J_l @ N                       # projected into remaining nullspace
        Lambda_l = (Jp M^-1 Jp^T + lambda_reg^2 I)^-1   # regularized task-space inertia
        Jbar_l   = M^-1 Jp^T Lambda_l                     # dynamically consistent inverse
        tau  += Jp^T Lambda_l (Kp_l * e_l - Kd_l * xdot_l)
        N     = N (I - Jbar_l Jp)
    tau += N^T tau_posture
    tau_posture = kp_post * (q_default - q) - kd_post * qvel   # zero on unactuated base dofs
    tau_cmd = clamp(S(tau), +/- torque_limit)   # S = actuated-dof selection . to_actuator_order

M^-1 products use linear solves (never an explicit inverse of M); Lambda_l
is a small (m_l, m_l) matrix (m_l <= a handful of task rows) and is formed
via solve-against-identity, which is what DESIGN.md's Lambda = (...)^-1
literally specifies -- only the large (nv, nv) M^-1 operations avoid
inversion.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from mujoco import mjx

from configs.control import OSCCfg
from controllers.base import ActionTerm, EffectorCommand, broadcast_param, finalize_torques
from controllers.priority import (
    effector_command_from_action,
    group_by_priority,
    stack_effector_rows,
    task_gains,
    validate_tasks,
)
from robots.robot import Robot
from sim.types import SimData


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class OSCState:
    kp_eff_posture: Float[Array, "B nj"]
    kd_eff_posture: Float[Array, "B nj"]


class OperationalSpaceController:
    def __init__(self, cfg: OSCCfg, robot: Robot, ctrl_dt: float) -> None:
        del ctrl_dt  # no rate-dependent terms (no integrator/filter)
        validate_tasks(cfg.tasks, robot)
        self._groups = group_by_priority(cfg.tasks)
        self._level_gains = {g.level: task_gains(g.tasks) for g in self._groups}
        self._lambda_reg = float(cfg.lambda_reg)
        self._tasks = cfg.tasks
        self._action_size = sum(t.dims for t in cfg.tasks)
        self._action_terms = tuple(
            ActionTerm(f"eff{i}_{t.site}_{t.mode}", t.dims) for i, t in enumerate(cfg.tasks)
        )
        nj = robot.nj
        self._posture_kp = broadcast_param(cfg.posture_kp, nj, "posture_kp")
        self._posture_kd = broadcast_param(cfg.posture_kd, nj, "posture_kd")

    @property
    def action_size(self) -> int:
        return self._action_size

    @property
    def action_terms(self) -> tuple[ActionTerm, ...]:
        return self._action_terms

    def reset(
        self, robot: Robot, model: mjx.Model, data: SimData, gain_scale: Float[Array, "B nj"]
    ) -> OSCState:
        return OSCState(
            kp_eff_posture=self._posture_kp * gain_scale,
            kd_eff_posture=self._posture_kd * gain_scale,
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
        ctrl_state: OSCState,
    ) -> tuple[Float[Array, "B nu"], OSCState]:
        q = robot.joint_pos(data)
        batch = q.shape[0]
        nv = robot.nv
        dtype = q.dtype

        mass = robot.mass_matrix(model, data)  # (B, nv, nv)
        eye_nv = jnp.broadcast_to(jnp.eye(nv, dtype=dtype), (batch, nv, nv))
        n_proj = eye_nv
        tau_full = robot.bias_forces(data)  # (B, nv)

        for group in self._groups:  # static: ascending priority, unrolls at trace time
            j_full, e, xdot = stack_effector_rows(robot, model, data, group, command)  # (B,m,nv)
            m = group.size
            jp = j_full @ n_proj  # (B, m, nv)
            jp_t = jnp.swapaxes(jp, -1, -2)  # (B, nv, m)
            minv_jpt = jnp.linalg.solve(mass, jp_t)  # (B, nv, m) = M^-1 Jp^T
            reg = (self._lambda_reg**2) * jnp.eye(m, dtype=dtype)
            inner = jp @ minv_jpt + reg  # (B, m, m)
            eye_m = jnp.broadcast_to(jnp.eye(m, dtype=dtype), inner.shape)
            lam = jnp.linalg.solve(inner, eye_m)  # (B, m, m) task-space inertia

            kp_l, kd_l = self._level_gains[group.level]
            rhs = kp_l * e - kd_l * xdot  # (B, m)
            force = jnp.einsum("bij,bj->bi", lam, rhs)  # (B, m)
            tau_full = tau_full + jnp.einsum("bij,bj->bi", jp_t, force)

            jbar = jnp.einsum("bij,bjk->bik", minv_jpt, lam)  # (B, nv, m)
            n_proj = n_proj @ (eye_nv - jnp.einsum("bij,bjk->bik", jbar, jp))

        tau_posture_j = ctrl_state.kp_eff_posture * (
            robot.default_joint_pos - q
        ) - ctrl_state.kd_eff_posture * robot.joint_vel(data)
        tau_posture_full = jnp.zeros((batch, nv), dtype).at[:, robot.v_adr].set(tau_posture_j)
        n_t = jnp.swapaxes(n_proj, -1, -2)
        tau_full = tau_full + jnp.einsum("bij,bj->bi", n_t, tau_posture_full)

        tau_actuated = jnp.take(tau_full, robot.v_adr, axis=1)  # (B, nj) canonical
        tau = finalize_torques(robot, tau_actuated)
        return tau, ctrl_state
