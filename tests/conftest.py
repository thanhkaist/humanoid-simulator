"""Shared fixtures. The reference suite runs on impl='jax' + CPU.

JAX_PLATFORMS is set before jax is imported anywhere so these tests never
touch a GPU (CLAUDE.md: the reference suite is GPU-free).
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import pytest

from configs.g1 import g1_robot_config, g1_sim_config
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim
from tests.tolerances import CITestConfig, Tolerances


@pytest.fixture(scope="session")
def tol() -> Tolerances:
    return Tolerances()


@pytest.fixture(scope="session")
def ci() -> CITestConfig:
    return CITestConfig()


@pytest.fixture(scope="session")
def g1(ci: CITestConfig) -> tuple[Robot, MjxSim]:
    """The shared G1 robot + jax-impl sim. Session-scoped: XLA compiles, not
    steps, dominate test runtime — reuse this everywhere possible."""
    robot_cfg = g1_robot_config()
    sim_cfg = g1_sim_config(impl="jax", physics_dt=ci.physics_dt)
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim
