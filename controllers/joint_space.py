"""Joint-space controllers: PD position, PI velocity, direct torque.

All math is in canonical joint order; the last step of every
``compute_torques`` is ``finalize_torques`` (actuator-order mapping + clamp).
Everything captured at construction is static config; per-env quantities
(effective gains, integrators, filtered targets) live in the state pytrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from mujoco import mjx

from configs.control import (
    ControlConfig,
    JointPositionCfg,
    JointTorqueCfg,
    JointVelocityCfg,
)
from controllers.base import (
    ActionTerm,
    JointCommand,
    broadcast_param,
    finalize_torques,
)
from controllers.registry import register_controller
from robots.robot import Robot
from sim.types import SimData

# --------------------------------------------------------------------- states


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class JointPosState:
    q_target_filt: Float[Array, "B nj"]  # last filtered target (== raw when filter off)
    kp_eff: Float[Array, "B nj"]         # config kp * DR gain_scale
    kd_eff: Float[Array, "B nj"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class JointVelState:
    err_int: Float[Array, "B nj"]        # anti-windup-clamped velocity-error integral
    kp_eff: Float[Array, "B nj"]
    ki_eff: Float[Array, "B nj"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EmptyState:
    """Placeholder for controllers with genuinely no per-env state."""


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TorqueState:
    gain_scale: Float[Array, "B nj"]  # per-env actuator-strength DR multiplier (ones when off)


# ---------------------------------------------------------------- controllers


class JointPositionController:
    """PD to a commanded joint-position target (target velocity = 0).

    tau_j = kp_eff * (q_filt - q) - kd_eff * qvel, canonical order.
    Targets are clamped to joint limits at command time; the optional
    one-pole low-pass runs at the controller rate.
    """

    def __init__(self, cfg: JointPositionCfg, robot: Robot, ctrl_dt: float) -> None:
        if cfg.filter_cutoff_hz is not None and cfg.filter_cutoff_hz <= 0.0:
            raise ValueError(
                f"filter_cutoff_hz must be None (off) or > 0, got {cfg.filter_cutoff_hz}: "
                "0.0 freezes the target forever and a negative value diverges."
            )
        nj = robot.nj
        self._kp = broadcast_param(cfg.kp, nj, "kp")
        self._kd = broadcast_param(cfg.kd, nj, "kd")
        self._scale = broadcast_param(cfg.action_scale, nj, "action_scale")
        self._mode = cfg.target_mode
        self._q_mid = (robot.q_lo + robot.q_hi) / 2.0
        self._q_half = (robot.q_hi - robot.q_lo) / 2.0
        # One-pole low-pass: y' = y + coef * (x - y), coef from cutoff at ctrl rate.
        self._filter_coef = (
            None
            if cfg.filter_cutoff_hz is None
            else float(1.0 - math.exp(-2.0 * math.pi * cfg.filter_cutoff_hz * ctrl_dt))
        )
        self._nj = nj

    @property
    def action_size(self) -> int:
        return self._nj

    @property
    def action_terms(self) -> tuple[ActionTerm, ...]:
        return (ActionTerm("joint_pos_targets", self._nj),)

    def reset(
        self, robot: Robot, model: mjx.Model, data: SimData, gain_scale: Float[Array, "B nj"]
    ) -> JointPosState:
        return JointPosState(
            q_target_filt=robot.joint_pos(data),
            kp_eff=self._kp * gain_scale,
            kd_eff=self._kd * gain_scale,
        )

    def command_from_action(
        self, action: Float[Array, "B A"], robot: Robot, model: mjx.Model, data: SimData
    ) -> JointCommand:
        if self._mode == "relative_default":
            q_des = robot.default_joint_pos + self._scale * action
        else:  # absolute_range
            q_des = self._q_mid + action * self._q_half
        return JointCommand(target=jnp.clip(q_des, robot.q_lo, robot.q_hi))

    def compute_torques(
        self,
        robot: Robot,
        model: mjx.Model,
        data: SimData,
        command: JointCommand,
        ctrl_state: JointPosState,
    ) -> tuple[Float[Array, "B nu"], JointPosState]:
        q = robot.joint_pos(data)
        qd = robot.joint_vel(data)
        if self._filter_coef is None:
            q_f = command.target
        else:
            q_f = ctrl_state.q_target_filt + self._filter_coef * (
                command.target - ctrl_state.q_target_filt
            )
        tau_j = ctrl_state.kp_eff * (q_f - q) - ctrl_state.kd_eff * qd
        return finalize_torques(robot, tau_j), replace(ctrl_state, q_target_filt=q_f)


class JointVelocityController:
    """PI on joint-velocity error; integral anti-windup clamped to config."""

    def __init__(self, cfg: JointVelocityCfg, robot: Robot, ctrl_dt: float) -> None:
        nj = robot.nj
        self._kp = broadcast_param(cfg.kp, nj, "kp")
        self._ki = broadcast_param(cfg.ki, nj, "ki")
        self._scale = broadcast_param(cfg.action_scale, nj, "action_scale")
        self._int_limit = float(cfg.int_limit)
        self._ctrl_dt = float(ctrl_dt)
        self._nj = nj

    @property
    def action_size(self) -> int:
        return self._nj

    @property
    def action_terms(self) -> tuple[ActionTerm, ...]:
        return (ActionTerm("joint_vel_targets", self._nj),)

    def reset(
        self, robot: Robot, model: mjx.Model, data: SimData, gain_scale: Float[Array, "B nj"]
    ) -> JointVelState:
        batch = data.qpos.shape[0]
        return JointVelState(
            err_int=jnp.zeros((batch, self._nj), jnp.float32),
            kp_eff=self._kp * gain_scale,
            ki_eff=self._ki * gain_scale,
        )

    def command_from_action(
        self, action: Float[Array, "B A"], robot: Robot, model: mjx.Model, data: SimData
    ) -> JointCommand:
        return JointCommand(target=self._scale * action)  # rad/s

    def compute_torques(
        self,
        robot: Robot,
        model: mjx.Model,
        data: SimData,
        command: JointCommand,
        ctrl_state: JointVelState,
    ) -> tuple[Float[Array, "B nu"], JointVelState]:
        err = command.target - robot.joint_vel(data)
        err_int = jnp.clip(
            ctrl_state.err_int + err * self._ctrl_dt, -self._int_limit, self._int_limit
        )
        tau_j = ctrl_state.kp_eff * err + ctrl_state.ki_eff * err_int
        return finalize_torques(robot, tau_j), replace(ctrl_state, err_int=err_int)


class JointTorqueController:
    """Direct torque command; scaling per config, clamp via finalize.

    ``gain_scale`` (DESIGN.md §7's ``actuator_gain`` DR field) is honored as
    a per-env actuator-strength multiplier applied in ``compute_torques``,
    so gain domain randomization composes uniformly across all three
    joint-space modes (DECISIONS.md, Phase 2).
    """

    def __init__(self, cfg: JointTorqueCfg, robot: Robot, ctrl_dt: float) -> None:
        del ctrl_dt  # no rate-dependent terms
        nj = robot.nj
        scale = broadcast_param(cfg.action_scale, nj, "action_scale")
        if cfg.scale_mode == "fraction_of_limit":
            # Canonical-order torque limit: actuator-order limit un-permuted.
            tau_lim_canonical = robot.torque_limit[robot.joint_to_act]
            self._scale = scale * tau_lim_canonical
        else:  # absolute, action_scale in N*m
            self._scale = scale
        self._nj = nj

    @property
    def action_size(self) -> int:
        return self._nj

    @property
    def action_terms(self) -> tuple[ActionTerm, ...]:
        return (ActionTerm("joint_torques", self._nj),)

    def reset(
        self, robot: Robot, model: mjx.Model, data: SimData, gain_scale: Float[Array, "B nj"]
    ) -> TorqueState:
        return TorqueState(gain_scale=gain_scale)

    def command_from_action(
        self, action: Float[Array, "B A"], robot: Robot, model: mjx.Model, data: SimData
    ) -> JointCommand:
        return JointCommand(target=self._scale * action)  # N*m, canonical order, un-DR'd

    def compute_torques(
        self,
        robot: Robot,
        model: mjx.Model,
        data: SimData,
        command: JointCommand,
        ctrl_state: TorqueState,
    ) -> tuple[Float[Array, "B nu"], TorqueState]:
        tau_j = command.target * ctrl_state.gain_scale
        return finalize_torques(robot, tau_j), ctrl_state


# ------------------------------------------------------------------ factories


def _require(block, name: str, cfg_type: str):
    if block is None:
        raise ValueError(f"control.type='{cfg_type}' requires the '{name}' config block")
    return block


@register_controller("joint_position")
def _make_joint_position(cfg: ControlConfig, robot: Robot, ctrl_dt: float):
    return JointPositionController(
        _require(cfg.joint_position, "joint_position", cfg.type), robot, ctrl_dt
    )


@register_controller("joint_velocity")
def _make_joint_velocity(cfg: ControlConfig, robot: Robot, ctrl_dt: float):
    return JointVelocityController(
        _require(cfg.joint_velocity, "joint_velocity", cfg.type), robot, ctrl_dt
    )


@register_controller("joint_torque")
def _make_joint_torque(cfg: ControlConfig, robot: Robot, ctrl_dt: float):
    return JointTorqueController(
        _require(cfg.joint_torque, "joint_torque", cfg.type), robot, ctrl_dt
    )
