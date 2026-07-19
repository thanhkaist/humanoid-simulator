"""A small fixed-base, multi-effector fixture for Phase-3 task-space tests.

Shape: a torso with a 2-dof spine (yaw, pitch) attached to the world, and
two 3-dof arms (shoulder pitch/roll, elbow) branching off it, each ending in
a hand site. A ``torso_site`` sits on the torso itself.

This is deliberately NOT two independent chains: both arms share the spine
dofs (moving the spine moves both hands), so a same-level two-hand task
genuinely couples through one shared solve, and a higher-priority torso
task genuinely competes with the hands for the spine dofs — exercising
real multi-effector Jacobian stacking and cross-level nullspace priority,
not a degenerate case where the tasks never interact.

Gravity is off: convergence tests isolate the IK/OSC math from gravity
compensation (already covered by OSC's qfrc_bias term / Phase 2's PD tests).
"""

from __future__ import annotations

from configs.robot import RobotConfig
from configs.sim import SimConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim

ARM_JOINT_NAMES = (
    "spine_yaw",
    "spine_pitch",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_elbow",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_elbow",
)

_FORCERANGE = "-10 10"


def _arm_body(side: str, y_offset: float) -> str:
    # Masses are deliberately heavier than they look (1.0-1.5 kg on a 0.03m-
    # radius, 0.2m capsule): MuJoCo computes only ~0.006 kg*m^2 of hinge
    # inertia for a 0.4 kg segment this size, and a saturated 50 N*m torque
    # against that produces ~8300 rad/s^2 -- the arm goes numerically
    # unstable within one 0.002s timestep regardless of any controller or
    # gains (caught via a plain, already-validated Phase-2 PD diverging on
    # this fixture; see DECISIONS.md, Phase 3). These masses + the reduced
    # _FORCERANGE above keep saturated acceleration to a sane ~100 rad/s^2.
    return f"""
      <body name="{side}_upper_arm" pos="0.15 {y_offset} 0.05">
        <joint name="{side}_shoulder_pitch" type="hinge" axis="0 1 0" range="-3.0 3.0"/>
        <joint name="{side}_shoulder_roll" type="hinge" axis="1 0 0" range="-2.0 2.0"/>
        <geom type="capsule" size="0.03" fromto="0 0 0 0 0 -0.2" mass="1.5"/>
        <body name="{side}_forearm" pos="0 0 -0.2">
          <joint name="{side}_elbow" type="hinge" axis="0 1 0" range="-2.5 0.1"/>
          <geom type="capsule" size="0.03" fromto="0 0 0 0 0 -0.2" mass="1.0"/>
          <site name="{side}_hand" pos="0 0 -0.2"/>
        </body>
      </body>"""


_XML = f"""
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 0"/>
  <worldbody>
    <body name="torso" pos="0 0 1">
      <joint name="spine_yaw" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
      <joint name="spine_pitch" type="hinge" axis="0 1 0" range="-1.0 1.0"/>
      <geom type="capsule" size="0.06" fromto="0 0 -0.06 0 0 0.06" mass="2.0"/>
      <site name="torso_site" pos="0 0 0.1"/>
      {_arm_body("left", 0.18)}
      {_arm_body("right", -0.18)}
    </body>
  </worldbody>
  <actuator>
    {"".join(f'<motor name="{j}" joint="{j}" gear="1" forcerange="{_FORCERANGE}"/>' for j in ARM_JOINT_NAMES)}
  </actuator>
</mujoco>
"""


def build_arm_robot(
    tmp_path, physics_dt: float = 0.002, impl: str = "jax", dr_fields: tuple[str, ...] = ()
):
    """Write the fixture MJCF and build (robot, sim)."""
    path = tmp_path / "arm_fixture.xml"
    path.write_text(_XML)
    robot_cfg = RobotConfig(
        name="arm_fixture",
        mjcf_path=str(path),
        joint_names=ARM_JOINT_NAMES,
        root_joint="",
        ee_sites=("torso_site", "left_hand", "right_hand"),
    )
    sim_cfg = SimConfig(physics_dt=physics_dt, impl=impl)
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model, dr_fields=dr_fields)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim
