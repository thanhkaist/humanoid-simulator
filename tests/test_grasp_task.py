"""ManipulationGrasp logic tests: reward gating, termination thresholds.

Deliberately EAGER (no ``jax.jit(env.step)``): ``env.reset`` alone is enough
to get a real, forwarded ``SimData`` to build test states from, and every
check here calls ``task.reward_terms``/``termination``/``update`` directly
-- these are plain per-step functions, not part of the fused step graph.
This sidesteps a real, observed instability on this host: env.step's first
JIT compile for this model has intermittently failed with an LLVM "Unable
to allocate section memory" error under system-wide memory overcommit from
other tenants' jobs (``Committed_AS`` ~2x ``CommitLimit`` -- not a bug in
this code; see DECISIONS.md's grasp section). The full integration path
(env.reset + jit(env.step)) is still exercised by
``tests/test_smoke.py::test_smoke_grasp``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import envs  # noqa: F401  (populates the task registry)
from configs.env import EnvConfig
from configs.g1_hands import g1_hands_control_config, g1_hands_grasp_robot_config, g1_hands_sim_config
from envs.env import Env
from envs.manipulation.grasp import GraspConfig
from envs.registry import make_task
from envs.rng import SeedConfig
from envs.types import StepContext
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim

B = 2


@pytest.fixture(scope="module")
def grasp_env_and_reset():
    robot_cfg = g1_hands_grasp_robot_config()
    sim_cfg = g1_hands_sim_config(impl="jax")
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    task = make_task("manipulation_grasp", policy_dt=sim.physics_dt * 4)
    control_cfg = g1_hands_control_config(type="joint_position")
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=4,
        episode_len_s=5.0,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={t.name: (-1.0 if t.penalty else 1.0) for t in task.reward_terms(robot)},
    )
    env = Env(robot, sim, task, control_cfg, env_cfg)
    state, obs = env.reset(jax.random.key(0))
    return robot, sim, task, state


def _ctx(robot: Robot, sim: MjxSim, state, **overrides) -> StepContext:
    zero_action = jnp.zeros((B, robot.nu), jnp.float32)
    kwargs = dict(
        model=sim.nominal_model,
        data=state.data,
        prev_data=None,
        task=state.task,
        ctrl=state.ctrl,
        dr=state.dr,
        command=state.task.command,
        action=zero_action,
        last_action=zero_action,
        tau_sq_mean=jnp.zeros((B, robot.nu), jnp.float32),
    )
    kwargs.update(overrides)
    return StepContext(**kwargs)


def _set_sensor(robot: Robot, data, sensor_name: str, value: float):
    adr, dim = robot._sensor_slices[sensor_name]  # test-only: direct slice write
    filled = data.sensordata.at[:, adr:adr + dim].set(value)
    return data.replace(sensordata=filled)


def _set_object_z(robot: Robot, data, z):
    """Set the object body's WORLD z directly via xpos, not qpos: body_pose
    (what lift_fn/termination actually read) is forward-kinematics output,
    not a raw qpos slice -- editing qpos alone would leave xpos stale
    without a fresh sim.forward call (expensive to repeat here; see the
    module docstring). Injecting xpos directly tests the reward/termination
    LOGIC in isolation from kinematics, which env.reset already proved
    correct separately."""
    bid = robot.body_id("grasp_object")
    xpos = data.xpos.at[:, bid, 2].set(z)
    return data.replace(xpos=xpos)


def test_reset_places_object_at_scene_spawn_height(grasp_env_and_reset) -> None:
    robot, sim, task, state = grasp_env_and_reset
    z = np.asarray(robot.body_pose(state.data, "grasp_object"))[:, 2]
    np.testing.assert_allclose(z, 0.53, atol=1e-2)
    np.testing.assert_allclose(np.asarray(state.task.command.initial_object_z), z, atol=1e-6)


def test_termination_false_in_nominal_reset_state(grasp_env_and_reset) -> None:
    robot, sim, task, state = grasp_env_and_reset
    ctx = _ctx(robot, sim, state)
    term = task.termination(robot, ctx)
    assert not bool(np.any(np.asarray(term)))


def test_termination_true_when_object_dropped(grasp_env_and_reset) -> None:
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    low_data = _set_object_z(robot, state.data, cfg.min_object_height - 0.05)
    ctx = _ctx(robot, sim, state, data=low_data)
    term = task.termination(robot, ctx)
    assert bool(np.all(np.asarray(term)))


def test_termination_true_when_robot_fallen(grasp_env_and_reset) -> None:
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    low_qpos = state.data.qpos.at[:, robot.root_q_adr + 2].set(cfg.base_height_min - 0.1)
    low_data = state.data.replace(qpos=low_qpos)
    ctx = _ctx(robot, sim, state, data=low_data)
    term = task.termination(robot, ctx)
    assert bool(np.all(np.asarray(term)))


def test_lift_reward_gated_off_without_contact(grasp_env_and_reset) -> None:
    """Reward-hacking guard: raising the object without finger contact
    (e.g. batting it with a forearm) must NOT earn +lift."""
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    lifted_z = state.task.command.initial_object_z + cfg.lift_height  # full lift_height gained
    lifted_data = _set_object_z(robot, state.data, lifted_z)  # sensordata untouched: no contact
    ctx = _ctx(robot, sim, state, data=lifted_data)

    lift_term = next(t for t in task.reward_terms(robot) if t.name == "lift")
    reward = np.asarray(lift_term.fn(robot, ctx))
    np.testing.assert_allclose(reward, 0.0)


def test_lift_reward_positive_with_sufficient_contact(grasp_env_and_reset) -> None:
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    half_lift_z = state.task.command.initial_object_z + cfg.lift_height / 2
    lifted_data = _set_object_z(robot, state.data, half_lift_z)
    # min_grasp_contacts=2: trigger exactly 2 of the 3 right-hand sensors,
    # well above robot.cfg.contact_force_threshold.
    for name in cfg.contact_sensors[:2]:
        lifted_data = _set_sensor(robot, lifted_data, name, robot.cfg.contact_force_threshold + 5.0)
    ctx = _ctx(robot, sim, state, data=lifted_data)

    lift_term = next(t for t in task.reward_terms(robot) if t.name == "lift")
    reward = np.asarray(lift_term.fn(robot, ctx))
    np.testing.assert_allclose(reward, 0.5, atol=1e-4)


def test_lift_reward_gated_off_with_insufficient_contact(grasp_env_and_reset) -> None:
    """Exactly 1 of 3 sensors (below min_grasp_contacts=2) must still gate
    the lift reward off -- a single incidental brush isn't a grasp."""
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    lifted_z = state.task.command.initial_object_z + cfg.lift_height
    lifted_data = _set_object_z(robot, state.data, lifted_z)
    lifted_data = _set_sensor(robot, lifted_data, cfg.contact_sensors[0], robot.cfg.contact_force_threshold + 5.0)
    ctx = _ctx(robot, sim, state, data=lifted_data)

    lift_term = next(t for t in task.reward_terms(robot) if t.name == "lift")
    reward = np.asarray(lift_term.fn(robot, ctx))
    np.testing.assert_allclose(reward, 0.0)


def test_lift_reward_clipped_above_lift_height(grasp_env_and_reset) -> None:
    """Reward-hacking guard: flinging the object far above lift_height must
    not earn more than the capped 1.0 -- prevents an unbounded-height
    exploit."""
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    way_above_z = state.task.command.initial_object_z + cfg.lift_height * 10.0
    lifted_data = _set_object_z(robot, state.data, way_above_z)
    for name in cfg.contact_sensors[:2]:
        lifted_data = _set_sensor(robot, lifted_data, name, robot.cfg.contact_force_threshold + 5.0)
    ctx = _ctx(robot, sim, state, data=lifted_data)

    lift_term = next(t for t in task.reward_terms(robot) if t.name == "lift")
    reward = np.asarray(lift_term.fn(robot, ctx))
    np.testing.assert_allclose(reward, 1.0, atol=1e-4)


def test_grasp_contact_reward_is_fraction_of_right_hand_sensors(grasp_env_and_reset) -> None:
    robot, sim, task, state = grasp_env_and_reset
    cfg = GraspConfig()
    data = state.data
    for name in cfg.contact_sensors[:2]:
        data = _set_sensor(robot, data, name, robot.cfg.contact_force_threshold + 5.0)
    ctx = _ctx(robot, sim, state, data=data)

    contact_term = next(t for t in task.reward_terms(robot) if t.name == "grasp_contact")
    reward = np.asarray(contact_term.fn(robot, ctx))
    np.testing.assert_allclose(reward, 2.0 / 3.0, atol=1e-4)


def test_grasp_contact_reward_ignores_left_hand(grasp_env_and_reset) -> None:
    """The 3 right-hand-only sensors must not be affected by a LEFT-hand
    touch -- v1 is single-hand grasp (see module docstring deviation note)."""
    robot, sim, task, state = grasp_env_and_reset
    data = _set_sensor(
        robot, state.data, "left_hand_thumb_2_link_touch_sensor", robot.cfg.contact_force_threshold + 5.0
    )
    ctx = _ctx(robot, sim, state, data=data)

    contact_term = next(t for t in task.reward_terms(robot) if t.name == "grasp_contact")
    reward = np.asarray(contact_term.fn(robot, ctx))
    np.testing.assert_allclose(reward, 0.0)
