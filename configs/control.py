"""Control-mode configuration.

``ControlConfig.type`` is the ONLY thing that selects a controller — switching
control mode is a config change, never a code change (CLAUDE.md). All scaling
from normalized [-1, 1] actions to physical units lives in these dataclasses;
controllers contain no literals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class JointPositionCfg:
    """PD to a commanded joint-position target.

    kp/kd: (nj,) tuples in canonical joint order, or a scalar broadcast to
    all joints. N*m/rad and N*m*s/rad.
    action_scale: rad per unit action (relative_default mode).
    target_mode:
        relative_default: q_des = default_pose + action_scale * a
        absolute_range:   q_des = q_mid + a * (q_hi - q_lo) / 2
    filter_cutoff_hz: optional one-pole low-pass on the target (None = off).
    """

    kp: tuple[float, ...] | float
    kd: tuple[float, ...] | float
    action_scale: tuple[float, ...] | float = 0.5
    target_mode: Literal["relative_default", "absolute_range"] = "relative_default"
    filter_cutoff_hz: float | None = None


@dataclass(frozen=True)
class JointVelocityCfg:
    """PI on joint-velocity error. v_des = action_scale * a (rad/s)."""

    kp: tuple[float, ...] | float
    ki: tuple[float, ...] | float = 0.0
    action_scale: tuple[float, ...] | float = 4.0
    int_limit: float = 1.0  # rad; anti-windup clamp on the error integral


@dataclass(frozen=True)
class JointTorqueCfg:
    """Direct torque.

    fraction_of_limit: tau = a * action_scale * torque_limit (unitless scale)
    absolute:          tau = a * action_scale (action_scale in N*m)
    """

    scale_mode: Literal["fraction_of_limit", "absolute"] = "fraction_of_limit"
    action_scale: tuple[float, ...] | float = 0.25


@dataclass(frozen=True)
class ControlConfig:
    """Top-level control selection. ``ctrl_decimation`` = physics steps per
    controller update (one of the three ground-truth timing integers)."""

    type: str
    ctrl_decimation: int = 1
    joint_position: JointPositionCfg | None = None
    joint_velocity: JointVelocityCfg | None = None
    joint_torque: JointTorqueCfg | None = None
    # Phase 3: diff_ik / osc config blocks are added here.
