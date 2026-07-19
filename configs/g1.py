"""Unitree G1 (29-DoF) configuration.

The canonical joint order below is THE order for all obs/action indexing —
it is pinned here in config and validated against the model at build time;
it is never derived from the model file at runtime.

Asset: robots/g1/menagerie/scene_mjx_torque.xml — the Menagerie MJX scene
with actuators converted to pure torque motors (D4; regenerate with
``python robots/g1/make_torque_variant.py``). Torque limits come from the
joint-level ``actuatorfrcrange`` values (Unitree spec, hardware-validated via
MuJoCo Playground).
"""

from __future__ import annotations

from pathlib import Path

from typing import TYPE_CHECKING

from configs.robot import RobotConfig
from configs.sim import SimConfig

if TYPE_CHECKING:
    from configs.control import ControlConfig

_REPO = Path(__file__).resolve().parent.parent

G1_JOINT_NAMES: tuple[str, ...] = (
    # left leg
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # right leg
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # waist
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # left arm
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # right arm
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def g1_robot_config() -> RobotConfig:
    return RobotConfig(
        name="g1",
        mjcf_path=str(_REPO / "robots" / "g1" / "menagerie" / "scene_mjx_torque.xml"),
        joint_names=G1_JOINT_NAMES,
        root_joint="floating_base_joint",
        default_pose="home",
        ee_sites=("left_palm", "right_palm"),
        contact_sensors=("left_foot_touch", "right_foot_touch"),
        contact_force_threshold=1.0,
    )


def g1_control_config(
    type: str = "joint_position", ctrl_decimation: int = 1
) -> "ControlConfig":
    """G1 control defaults for all three joint-space modes.

    kp/kd for joint_position are the hardware-validated Menagerie MJX servo
    gains (kp=75 for hips/knees/waist/shoulders/elbows, kp=20 for ankles and
    wrists, kd=2 everywhere), ported verbatim when the position servos were
    converted to torque motors (DECISIONS.md, D4). Velocity/torque values are
    scaffolding defaults, tuned only enough for smoke tests.
    """
    from configs.control import (
        ControlConfig,
        JointPositionCfg,
        JointTorqueCfg,
        JointVelocityCfg,
    )

    kp_leg = (75.0, 75.0, 75.0, 75.0, 20.0, 20.0)  # hip x3, knee, ankle x2
    kp_arm = (75.0, 75.0, 75.0, 75.0, 20.0, 20.0, 20.0)  # shoulder x3, elbow, wrist x3
    kp = kp_leg + kp_leg + (75.0, 75.0, 75.0) + kp_arm + kp_arm  # legs, waist, arms

    return ControlConfig(
        type=type,
        ctrl_decimation=ctrl_decimation,
        joint_position=JointPositionCfg(kp=kp, kd=2.0, action_scale=0.5),
        joint_velocity=JointVelocityCfg(kp=5.0, ki=0.0, action_scale=4.0, int_limit=1.0),
        joint_torque=JointTorqueCfg(scale_mode="fraction_of_limit", action_scale=0.25),
    )


def g1_sim_config(
    impl: str = "warp",
    physics_dt: float = 0.004,
    iterations: int = 5,
    ls_iterations: int = 8,
    **overrides,
) -> SimConfig:
    """Defaults match the hardware-validated tuning of the Menagerie MJX
    scene (dt=0.004, Newton, 5/8 iterations). SimConfig always overrides the
    MJCF <option>, so the tuned values are restated here on purpose."""
    return SimConfig(
        physics_dt=physics_dt,
        impl=impl,  # type: ignore[arg-type]
        iterations=iterations,
        ls_iterations=ls_iterations,
        **overrides,
    )
