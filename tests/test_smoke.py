"""Phase-4 smoke matrix: registry x supported_controllers, 5 policy steps of
uniform random actions, finite outputs; unsupported combinations must fail
loudly at env construction (CLAUDE.md).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import envs  # noqa: F401  (populates the task registry)
from configs.control import ControlConfig
from configs.env import EnvConfig
from configs.g1 import g1_control_config, g1_robot_config, g1_sim_config
from envs.env import Env
from envs.registry import make_task, registered_tasks
from envs.rng import SeedConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim

ALL_CONTROLLERS = ("joint_position", "joint_velocity", "joint_torque", "diff_ik", "osc")
B = 2


@pytest.fixture(scope="module")
def g1_robot_sim():
    robot_cfg = g1_robot_config()
    sim_cfg = g1_sim_config(impl="jax")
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
    for controller_type in ALL_CONTROLLERS
]


@pytest.mark.parametrize("task_name,controller_type", _MATRIX, ids=[f"{t}-{c}" for t, c in _MATRIX])
def test_smoke_matrix(g1_robot_sim, task_name: str, controller_type: str) -> None:
    robot, sim = g1_robot_sim
    task = make_task(task_name, policy_dt=sim.physics_dt * 4)
    control_cfg = _control_cfg_for(task_name, controller_type)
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
