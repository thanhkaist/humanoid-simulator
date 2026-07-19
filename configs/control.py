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
class EffectorTaskCfg:
    """One task-space effector target, consumed by diff_ik and osc alike.

    ``site`` must be one of ``RobotConfig.ee_sites``. ``priority`` (0 =
    highest) groups tasks into levels: same-level tasks stack Jacobian rows
    (coupled through one shared damped-pinv / task-space inertia); lower
    levels act only through the accumulated nullspace of higher levels.
    """

    site: str
    mode: Literal["pose", "position", "orientation"]
    priority: int = 0
    pos_scale: float = 0.1        # m per unit action (relative_current)
    rot_scale: float = 0.5        # rad per unit action (axis-angle magnitude)
    target_mode: Literal["relative_current", "absolute_box"] = "relative_current"
    workspace_center: tuple[float, float, float] | None = None
    workspace_half_extent: tuple[float, float, float] | None = None
    kp_task: tuple[float, ...] | float = 200.0   # OSC task-space impedance gains
    kd_task: tuple[float, ...] | float = 20.0

    @property
    def dims(self) -> int:
        return {"pose": 6, "position": 3, "orientation": 3}[self.mode]


@dataclass(frozen=True)
class DiffIKCfg:
    """Damped least-squares IK -> joint-position targets, tracked by the same
    PD law as joint_position (kp/kd here, canonical order or scalar)."""

    tasks: tuple[EffectorTaskCfg, ...]
    damping: float = 0.1           # lambda, DLS singularity damping
    k_ik: float = 4.0              # 1/s, task error -> velocity-command gain
    v_max: float = 2.0             # clip on the task-space velocity command
    dq_max: float = 3.0            # rad/s, clip on the total joint-velocity command
    posture_kp: float = 2.0        # 1/s, velocity-level nullspace posture gain
    leash: float = 0.5             # rad, max |held target - measured q| per joint
    controlled_joints: tuple[str, ...] | None = None  # canonical names; None = all
    kp: tuple[float, ...] | float = 60.0    # tracking PD, canonical order
    kd: tuple[float, ...] | float = 4.0


@dataclass(frozen=True)
class OSCCfg:
    """Operational-space control: task-space impedance + nullspace posture."""

    tasks: tuple[EffectorTaskCfg, ...]
    lambda_reg: float = 0.01       # task-space inertia regularization
    posture_kp: tuple[float, ...] | float = 20.0
    posture_kd: tuple[float, ...] | float = 4.0


@dataclass(frozen=True)
class ControlConfig:
    """Top-level control selection. ``ctrl_decimation`` = physics steps per
    controller update (one of the three ground-truth timing integers)."""

    type: str
    ctrl_decimation: int = 1
    joint_position: JointPositionCfg | None = None
    joint_velocity: JointVelocityCfg | None = None
    joint_torque: JointTorqueCfg | None = None
    diff_ik: DiffIKCfg | None = None
    osc: OSCCfg | None = None
