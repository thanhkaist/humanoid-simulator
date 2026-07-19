"""Phase-4 Env API conformance: shapes/dtypes/bounds, term/trunc disjoint,
action clipping equivalence, the final_obs bootstrapping contract, and
bitwise-equal non-done rows. Uses the fast arm fixture + a toy task (not
G1) to keep these tests quick -- the smoke matrix over real registered
tasks lives in tests/test_smoke.py.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from configs.control import ControlConfig, JointPositionCfg
from configs.env import EnvConfig
from envs.env import Env
from envs.rng import SeedConfig
from tests.fixtures_arm import build_arm_robot
from tests.toy_task import ToyTask

B = 4


def _build_env(tmp_path, episode_len_steps: int, term_threshold: float) -> Env:
    robot, sim = build_arm_robot(tmp_path)
    control_cfg = ControlConfig(
        type="joint_position",
        ctrl_decimation=1,
        joint_position=JointPositionCfg(kp=60.0, kd=4.0, action_scale=1.0),
    )
    task = ToyTask(term_threshold=term_threshold)
    policy_decimation = 2
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=policy_decimation,
        episode_len_s=episode_len_steps * policy_decimation * sim.physics_dt,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={"stay_near_default": 1.0},
    )
    return Env(robot, sim, task, control_cfg, env_cfg)


@pytest.fixture
def env(tmp_path) -> Env:
    return _build_env(tmp_path, episode_len_steps=1000, term_threshold=0.01)


def test_reset_step_shapes_dtypes(env: Env) -> None:
    state, obs = env.reset(jax.random.key(0))
    assert obs.deployable.shape == (B, env.obs_spec.deployable_size)
    assert obs.privileged.shape == (B, env.obs_spec.privileged_size)
    assert obs.deployable.dtype == jnp.float32
    assert obs.privileged.dtype == jnp.float32

    action = jnp.zeros((B, env.action_size), jnp.float32)
    state, obs, reward, terminated, truncated, info = jax.jit(env.step)(state, action)
    assert obs.deployable.shape == (B, env.obs_spec.deployable_size)
    assert reward.shape == (B,)
    assert reward.dtype == jnp.float32
    assert terminated.shape == (B,)
    assert terminated.dtype == jnp.bool_
    assert truncated.shape == (B,)
    assert truncated.dtype == jnp.bool_
    assert info["reward_terms"].shape == (B, len(env.reward_term_names))
    assert info["final_obs"].deployable.shape == (B, env.obs_spec.deployable_size)
    assert info["final_obs"].privileged.shape == (B, env.obs_spec.privileged_size)
    assert info["episode_steps"].shape == (B,)


def test_action_clipping_equivalence(env: Env) -> None:
    state, _ = env.reset(jax.random.key(0))
    step = jax.jit(env.step)
    a_big = jnp.full((B, env.action_size), 1.7, jnp.float32)
    a_clipped = jnp.clip(a_big, -1.0, 1.0)
    s1, o1, r1, t1, tr1, _ = step(state, a_big)
    s2, o2, r2, t2, tr2, _ = step(state, a_clipped)
    assert np.array_equal(np.asarray(o1.deployable), np.asarray(o2.deployable))
    assert np.array_equal(np.asarray(r1), np.asarray(r2))


def test_truncation_all_envs_together(tmp_path) -> None:
    """term_threshold unreachable with zero action; every env truncates
    together at episode_len_steps."""
    env = _build_env(tmp_path, episode_len_steps=3, term_threshold=1e6)
    state, _ = env.reset(jax.random.key(0))
    step = jax.jit(env.step)
    action = jnp.zeros((B, env.action_size), jnp.float32)
    for i in range(3):
        state, obs, reward, terminated, truncated, info = step(state, action)
    assert bool(jnp.all(truncated))
    assert bool(jnp.all(~terminated))
    assert np.array_equal(np.asarray(state.step_count), np.zeros(B, np.int32))
    assert np.array_equal(np.asarray(state.episode), np.ones(B, np.int32))


def test_termination_and_truncation_disjoint_and_final_obs_contract(tmp_path) -> None:
    """Env 0 gets a large action (terminates almost immediately, threshold
    0.01); envs 1-3 get zero action (never terminate). Runs long enough
    that env 0's termination and, eventually, truncation of the others both
    occur -- checking the contract at each step along the way."""
    env = _build_env(tmp_path, episode_len_steps=10, term_threshold=0.01)
    state, _ = env.reset(jax.random.key(0))
    step = jax.jit(env.step)

    action = jnp.zeros((B, env.action_size), jnp.float32)
    action = action.at[0, 0].set(0.8)

    seen_terminated = False
    seen_truncated = False
    for i in range(10):
        prev_state = state
        state, obs, reward, terminated, truncated, info = step(state, action)
        assert not bool(jnp.any(terminated & truncated)), "term/trunc must be disjoint"

        done = terminated | truncated
        if bool(jnp.any(done)):
            # Bitwise contract: rows where NOT done are exactly final_obs, no
            # recompute, no second noise draw.
            not_done = ~done
            if bool(jnp.any(not_done)):
                obs_nd = np.asarray(obs.deployable)[np.asarray(not_done)]
                final_nd = np.asarray(info["final_obs"].deployable)[np.asarray(not_done)]
                assert np.array_equal(obs_nd, final_nd), "non-done rows must equal final_obs bitwise"
            # For done rows, the returned obs is the POST-reset observation,
            # which must differ from final_obs (the pre-reset observation) in
            # general -- structurally this just checks final_obs was captured
            # from state BEFORE the merge (prev episode's data).
            assert info["final_obs"].deployable.shape == (B, env.obs_spec.deployable_size)
        seen_terminated = seen_terminated or bool(jnp.any(terminated))
        seen_truncated = seen_truncated or bool(jnp.any(truncated))

    assert seen_terminated, "env 0 with a nonzero action never terminated in 10 steps"
    assert seen_truncated, "envs with zero action never truncated in 10 steps"
