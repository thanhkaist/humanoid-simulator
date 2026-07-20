"""Phase-4 smoke matrix: registry x supported_controllers, 5 policy steps of
uniform random actions, finite outputs; unsupported combinations must fail
loudly at env construction (CLAUDE.md).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import envs  # noqa: F401  (populates the task registry)
from configs.control import ControlConfig
from configs.env import EnvConfig
from configs.g1 import g1_control_config, g1_robot_config, g1_sim_config
from configs.g1_hands import (
    g1_hands_control_config,
    g1_hands_grasp_robot_config,
    g1_hands_sim_config,
)
from envs.env import Env
from envs.registry import make_task, registered_tasks
from envs.rng import SeedConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim

ALL_CONTROLLERS = ("joint_position", "joint_velocity", "joint_torque", "diff_ik", "osc")
B = 2

# manipulation_grasp runs on a structurally different robot (43-DoF
# G1-with-hands + table + box, not the shared no-hands G1) via its own
# fixture/matrix below -- see test_smoke_grasp.
_GRASP_TASK = "manipulation_grasp"


@pytest.fixture(scope="module")
def g1_robot_sim():
    robot_cfg = g1_robot_config()
    sim_cfg = g1_sim_config(impl="jax")
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim


@pytest.fixture(scope="module")
def g1_hands_grasp_robot_sim():
    robot_cfg = g1_hands_grasp_robot_config()
    sim_cfg = g1_hands_sim_config(impl="jax")
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim


def _control_cfg_for(task_name: str, controller_type: str) -> ControlConfig:
    if controller_type in ("joint_position", "joint_velocity", "joint_torque"):
        return g1_control_config(type=controller_type)
    # diff_ik / osc: a single right-hand pose task, reasonable for any task
    # that supports task-space control (manipulation_reach, and
    # loco_manipulation_walk_hold's "osc").
    from configs.control import DiffIKCfg, EffectorTaskCfg, OSCCfg

    site = "right_palm"
    if controller_type == "diff_ik":
        return ControlConfig(
            type="diff_ik",
            ctrl_decimation=1,
            diff_ik=DiffIKCfg(tasks=(EffectorTaskCfg(site=site, mode="pose", priority=0),)),
        )
    return ControlConfig(
        type="osc",
        ctrl_decimation=1,
        osc=OSCCfg(tasks=(EffectorTaskCfg(site=site, mode="pose", priority=0, kp_task=150.0, kd_task=20.0),)),
    )


_MATRIX = [
    (task_name, controller_type)
    for task_name in registered_tasks()
    if task_name != _GRASP_TASK
    for controller_type in ALL_CONTROLLERS
]

# manipulation_grasp's model (43-DoF hands + table + box, ~28 active
# self-collision geoms) pays a real, measured JIT-compile cost under
# impl='jax' for mjx.forward's contact resolution the first time it's
# traced (~15 minutes end-to-end, see DECISIONS.md's grasp section) --
# EACH controller type in Env.step's fused jaxpr triggers its own fresh
# compile of that same expensive contact-solving path, so sweeping all 5
# controllers here would cost 5x that, for marginal extra assurance beyond
# what one (its primary, expected training-time) controller already gives a
# scaffolding/reference task. joint_position only, by design -- not an
# oversight.
_GRASP_MATRIX = [(_GRASP_TASK, "joint_position")]


def _run_smoke(robot: Robot, sim: MjxSim, task_name: str, controller_type: str, control_cfg: ControlConfig) -> None:
    task = make_task(task_name, policy_dt=sim.physics_dt * 4)
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=4,
        episode_len_s=5.0,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={t.name: (-1.0 if t.penalty else 1.0) for t in task.reward_terms(robot)},
    )

    if controller_type not in task.supported_controllers:
        with pytest.raises(ValueError, match="not supported"):
            Env(robot, sim, task, control_cfg, env_cfg)
        return

    env = Env(robot, sim, task, control_cfg, env_cfg)
    state, obs = env.reset(jax.random.key(0))
    step = jax.jit(env.step)
    key = jax.random.key(1)
    for _ in range(5):
        key, k = jax.random.split(key)
        action = jax.random.uniform(k, (B, env.action_size), minval=-1.0, maxval=1.0)
        state, obs, reward, terminated, truncated, info = step(state, action)
        assert np.isfinite(np.asarray(obs.deployable)).all()
        assert np.isfinite(np.asarray(obs.privileged)).all()
        assert np.isfinite(np.asarray(reward)).all()
        assert np.isfinite(np.asarray(state.data.qpos)).all()


@pytest.mark.parametrize("task_name,controller_type", _MATRIX, ids=[f"{t}-{c}" for t, c in _MATRIX])
def test_smoke_matrix(g1_robot_sim, task_name: str, controller_type: str) -> None:
    robot, sim = g1_robot_sim
    control_cfg = _control_cfg_for(task_name, controller_type)
    _run_smoke(robot, sim, task_name, controller_type, control_cfg)


@pytest.mark.skipif(
    not os.environ.get("RUN_GRASP_SMOKE"),
    reason=(
        "env.step's first JIT compile for the grasp scene has, on this shared host, "
        "intermittently CRASHED THE WHOLE PYTHON PROCESS ('Fatal Python error: Aborted') "
        "during LLVM code generation -- traced to system-wide virtual-memory overcommit "
        "from other tenants' concurrent jobs (Committed_AS ~2x CommitLimit; see "
        "DECISIONS.md's grasp section), not a bug in this repo. A hard process abort "
        "corrupts the whole pytest run's results (not just this test), so it's opt-in "
        "here: set RUN_GRASP_SMOKE=1 to run it (ideally on a quieter host/CI runner). "
        "tests/test_grasp_task.py exercises the same reward/termination/reset logic "
        "eagerly, without needing this compile, and runs unconditionally."
    ),
)
@pytest.mark.parametrize(
    "task_name,controller_type", _GRASP_MATRIX, ids=[f"{t}-{c}" for t, c in _GRASP_MATRIX]
)
def test_smoke_grasp(g1_hands_grasp_robot_sim, task_name: str, controller_type: str) -> None:
    robot, sim = g1_hands_grasp_robot_sim
    control_cfg = g1_hands_control_config(type=controller_type)
    _run_smoke(robot, sim, task_name, controller_type, control_cfg)
