"""Phase-5 domain-randomization + push tests (DESIGN.md section 11, Phase 5
entry): same-seed bit-equal DR fields, per-episode resampling actually
changes fields (the closure-capture-bug regression test), stream isolation
(extra draws from one stream leave another unperturbed), gain-scale
sampling, and the push mechanism (schedule, kick, no-op-when-disabled)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from configs.control import ControlConfig, JointPositionCfg
from configs.env import EnvConfig
from configs.randomization import RandomizationConfig, RangeCfg
from envs.env import Env
from envs.rng import SeedConfig, Stream, env_indices, episode_key, step_key
from randomization.model_dr import dr_field_names, sample_dr_state, sample_gain_scale
from randomization.pushes import PushConfig, apply_push, sample_push_schedule
from tests.fixtures_arm import build_arm_robot
from tests.fixtures_floating import build_floating_robot
from tests.toy_task import ToyTask

B = 4
_DR_CFG = RandomizationConfig(
    enable=True,
    body_mass=RangeCfg(0.8, 1.2),
    dof_damping=RangeCfg(0.9, 1.1),
    qpos0_offset=RangeCfg(-0.05, 0.05),
    actuator_gain=RangeCfg(0.9, 1.1),
)


def _control_cfg() -> ControlConfig:
    return ControlConfig(
        type="joint_position",
        ctrl_decimation=1,
        joint_position=JointPositionCfg(kp=60.0, kd=4.0, action_scale=1.0),
    )


def _build_env(tmp_path, randomization_cfg: RandomizationConfig, episode_len_steps: int = 1000) -> Env:
    dr_fields = dr_field_names(randomization_cfg)
    robot, sim = build_arm_robot(tmp_path, dr_fields=dr_fields)
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=2,
        episode_len_s=episode_len_steps * 2 * sim.physics_dt,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={"stay_near_default": 1.0},
        randomization=randomization_cfg,
    )
    return Env(robot, sim, ToyTask(term_threshold=1e9), _control_cfg(), env_cfg)


# --------------------------------------------------------------- rng.py unit


def test_stream_isolation_extra_draws_leave_other_streams_unchanged() -> None:
    seed_cfg = SeedConfig(env=0, randomization=1, policy=2)
    env_idx = env_indices(B)
    episode = jnp.zeros(B, jnp.int32)

    dr_before = episode_key(seed_cfg, Stream.DOMAIN_RANDOMIZATION, env_idx, episode)
    # Extra draws from other streams -- however many, however consumed --
    # must not perturb the DOMAIN_RANDOMIZATION stream, since every key is a
    # pure function of (seed, stream, env, episode[, step]).
    for _ in range(5):
        _ = episode_key(seed_cfg, Stream.TASK_GOALS, env_idx, episode)
        _ = step_key(seed_cfg, Stream.OBS_NOISE, env_idx, episode, jnp.arange(B))
        _ = jax.random.split(episode_key(seed_cfg, Stream.TASK_GOALS, env_idx, episode)[0])
    dr_after = episode_key(seed_cfg, Stream.DOMAIN_RANDOMIZATION, env_idx, episode)

    assert np.array_equal(jax.random.key_data(dr_before), jax.random.key_data(dr_after))


# ------------------------------------------------------------- model fields


def test_model_fields_bit_equal_same_seed(tmp_path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_a = _build_env(tmp_path / "a", _DR_CFG)
    env_b = _build_env(tmp_path / "b", _DR_CFG)
    state_a, _ = env_a.reset(jax.random.key(0))
    state_b, _ = env_b.reset(jax.random.key(0))
    for name in sorted(state_a.dr.model_fields):
        assert np.array_equal(
            np.asarray(state_a.dr.model_fields[name]), np.asarray(state_b.dr.model_fields[name])
        )
    assert np.array_equal(np.asarray(state_a.dr.gain_scale), np.asarray(state_b.dr.gain_scale))


def test_model_fields_differ_across_seeds(tmp_path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_a = _build_env(tmp_path / "a", _DR_CFG)
    env_cfg_b = EnvConfig(
        num_envs=B,
        policy_decimation=2,
        episode_len_s=2.0,
        seed=SeedConfig(env=7, randomization=8, policy=9),
        reward_weights={"stay_near_default": 1.0},
        randomization=_DR_CFG,
    )
    robot_b, sim_b = build_arm_robot(tmp_path / "b", dr_fields=dr_field_names(_DR_CFG))
    env_b = Env(robot_b, sim_b, ToyTask(term_threshold=1e9), _control_cfg(), env_cfg_b)
    state_a, _ = env_a.reset(jax.random.key(0))
    state_b, _ = env_b.reset(jax.random.key(0))
    assert not np.array_equal(
        np.asarray(state_a.dr.model_fields["body_mass"]), np.asarray(state_b.dr.model_fields["body_mass"])
    )


def test_model_fields_disabled_is_empty(tmp_path) -> None:
    env = _build_env(tmp_path, RandomizationConfig())
    state, _ = env.reset(jax.random.key(0))
    assert state.dr.model_fields == {}
    assert np.array_equal(np.asarray(state.dr.gain_scale), np.ones((B, env.robot.nj), np.float32))


def test_per_episode_resampling_changes_model_fields(tmp_path) -> None:
    """Regression test for the closure-capture bug class DESIGN.md sec 7
    warns about: DR values must be traced EnvState inputs, resampled fresh
    at every auto-reset -- not baked into the jaxpr as constants."""
    env = _build_env(tmp_path, _DR_CFG, episode_len_steps=3)
    step_fn = jax.jit(env.step)
    state, _ = env.reset(jax.random.key(0))
    episode0_mass = np.asarray(state.dr.model_fields["body_mass"])
    action = jnp.zeros((B, env.action_size), jnp.float32)
    for _ in range(3):
        state, *_ = step_fn(state, action)
    assert np.all(np.asarray(state.episode) == 1)  # confirm auto-reset actually fired
    episode1_mass = np.asarray(state.dr.model_fields["body_mass"])
    assert not np.array_equal(episode0_mass, episode1_mass)


def test_qpos0_offset_leaves_free_joint_untouched(tmp_path) -> None:
    """qpos0_offset perturbs actuated joints only; the arm fixture is
    fixed-base so this exercises the "no free-joint block" branch trivially,
    but the offset itself must be nonzero on the actuated joints."""
    env = _build_env(tmp_path, _DR_CFG)
    state, _ = env.reset(jax.random.key(0))
    qpos0 = np.asarray(state.dr.model_fields["qpos0"])
    nominal = np.asarray(env.sim.nominal_model.qpos0)
    assert not np.array_equal(qpos0, np.broadcast_to(nominal, qpos0.shape))


# --------------------------------------------------------------- gain scale


def test_gain_scale_ones_when_disabled(tmp_path) -> None:
    robot, sim = build_arm_robot(tmp_path)
    key = jax.vmap(lambda k: k)(jax.random.split(jax.random.key(0), B))
    scale = sample_gain_scale(RandomizationConfig(), robot, key, B)
    assert np.array_equal(np.asarray(scale), np.ones((B, robot.nj), np.float32))


def test_gain_scale_sampled_within_range(tmp_path) -> None:
    robot, sim = build_arm_robot(tmp_path)
    key = jax.random.split(jax.random.key(0), B)
    scale = np.asarray(sample_gain_scale(_DR_CFG, robot, key, B))
    assert np.all(scale >= 0.9 - 1e-6) and np.all(scale <= 1.1 + 1e-6)
    assert not np.allclose(scale, 1.0)  # actually varies, not a no-op


# --------------------------------------------------------------------- push


def test_apply_push_noop_when_disabled(tmp_path) -> None:
    robot, sim = build_floating_robot(tmp_path)
    data = sim.init_data(B)
    key = jax.random.split(jax.random.key(0), B)
    push = sample_push_schedule(PushConfig(enable=False), key, B, policy_dt=0.02)
    step_count = jnp.zeros(B, jnp.int32)
    out = apply_push(robot, data, push, step_count)
    assert np.array_equal(np.asarray(out.qvel), np.asarray(data.qvel))


def test_push_fires_and_reschedules_in_a_rollout(tmp_path) -> None:
    push_cfg = PushConfig(enable=True, interval_range_s=(0.02, 0.03), magnitude_range_mps=(1.0, 1.0))
    randomization_cfg = RandomizationConfig(enable=True, push=push_cfg)
    robot, sim = build_floating_robot(tmp_path, dr_fields=dr_field_names(randomization_cfg))
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=1,
        episode_len_s=1000 * sim.physics_dt,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={"stay_near_default": 1.0},
        randomization=randomization_cfg,
    )
    env = Env(robot, sim, ToyTask(term_threshold=1e9), _control_cfg(), env_cfg)
    step_fn = jax.jit(env.step)
    state, _ = env.reset(jax.random.key(0))
    action = jnp.zeros((B, env.action_size), jnp.float32)
    fired = 0
    for _ in range(60):
        due = state.step_count == state.dr.push.next_push_step
        state, *_ = step_fn(state, action)
        fired += int(np.asarray(due)[0])
    assert fired >= 3
    speed = float(jnp.linalg.norm(state.dr.push.push_vel[0]))
    assert abs(speed - 1.0) < 1e-4
    assert float(state.dr.push.push_vel[0, 2]) == 0.0


def test_push_disabled_requires_no_root_joint_check(tmp_path) -> None:
    """A fixed-base robot with push enabled must fail loudly at construction,
    not silently no-op or crash deep inside step()."""
    robot, sim = build_arm_robot(tmp_path, dr_fields=())
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=2,
        episode_len_s=2.0,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={"stay_near_default": 1.0},
        randomization=RandomizationConfig(enable=True, push=PushConfig(enable=True)),
    )
    with pytest.raises(ValueError, match="free/root joint"):
        Env(robot, sim, ToyTask(term_threshold=1e9), _control_cfg(), env_cfg)


def test_sim_dr_fields_mismatch_rejected_at_construction(tmp_path) -> None:
    """Sim built with the WRONG dr_fields for the given RandomizationConfig
    must fail loudly at Env construction, not deep inside bind()."""
    robot, sim = build_arm_robot(tmp_path, dr_fields=())  # no dr_fields configured
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=2,
        episode_len_s=2.0,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={"stay_near_default": 1.0},
        randomization=_DR_CFG,  # implies non-empty dr_field_names
    )
    with pytest.raises(ValueError, match="dr_fields"):
        Env(robot, sim, ToyTask(term_threshold=1e9), _control_cfg(), env_cfg)
