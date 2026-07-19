"""A minimal floating-base fixture for Phase-5 domain-randomization / push
tests -- needs a free/root joint (unlike the fixed-base arm fixture) but
should stay cheap to compile, so it is deliberately tiny: one free-floating
body with a single actuated hinge "tail" joint.
"""

from __future__ import annotations

from configs.robot import RobotConfig
from configs.sim import SimConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim

FLOAT_JOINT_NAMES = ("tail",)

_XML = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep="0.004" gravity="0 0 0"/>
  <worldbody>
    <body name="root" pos="0 0 1">
      <joint name="floating" type="free"/>
      <geom type="sphere" size="0.1" mass="5.0"/>
      <site name="root_site" pos="0 0 0"/>
      <body name="tail_link" pos="0.1 0 0">
        <joint name="tail" type="hinge" axis="0 1 0" range="-1.5 1.5"/>
        <geom type="capsule" size="0.02" fromto="0 0 0 0.15 0 0" mass="0.3"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="tail" joint="tail" gear="1" forcerange="-5 5"/>
  </actuator>
</mujoco>
"""


def build_floating_robot(tmp_path, physics_dt: float = 0.004, impl: str = "jax", dr_fields: tuple[str, ...] = ()):
    """Write the fixture MJCF and build (robot, sim)."""
    path = tmp_path / "floating_fixture.xml"
    path.write_text(_XML)
    robot_cfg = RobotConfig(
        name="floating_fixture",
        mjcf_path=str(path),
        joint_names=FLOAT_JOINT_NAMES,
        root_joint="floating",
        ee_sites=("root_site",),
    )
    sim_cfg = SimConfig(physics_dt=physics_dt, impl=impl)
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model, dr_fields=dr_fields)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim
