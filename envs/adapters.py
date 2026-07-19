"""Gymnasium adapters: the stateful shell around the pure functional Env
core. These own the ONLY mutable EnvState and the single intentional
device->host sync per step (DESIGN.md section 9.4).

High-throughput training should bypass these and ``lax.scan`` over
``Env.step`` directly (scripts/train_collector.py) -- they exist for eval,
replay, external trainers expecting the Gymnasium API, and conformance
tests.
"""

from __future__ import annotations

import jax
import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv

from envs.env import Env


class GymnasiumVectorAdapter(VectorEnv):
    """SAME_STEP autoreset: exactly what in-graph masked-where reset is --
    the returned obs at a done step is the new episode's first observation,
    and the true final observation of the ending episode rides
    ``info["final_obs"]``/``info["final_privileged_obs"]``."""

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, env: Env, seed: int) -> None:
        self._env = env
        self.num_envs = env.num_envs
        self.single_observation_space = spaces.Box(
            -np.inf, np.inf, shape=(env.obs_spec.deployable_size,), dtype=np.float32
        )
        self.single_action_space = spaces.Box(
            -1.0, 1.0, shape=(env.action_size,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(env.num_envs, env.obs_spec.deployable_size), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(env.num_envs, env.action_size), dtype=np.float32
        )

        self._reset_fn = jax.jit(env.reset)
        self._step_fn = jax.jit(env.step, donate_argnums=(0,))
        self._state = None
        self._root_key = jax.random.key(seed)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            # Env.reset() takes no rng: every PRNG stream derives from
            # EnvConfig.seed, fixed at Env construction (envs/rng.py) --
            # by design, so an env's i-th episode is bit-identical
            # regardless of when other batch lanes reset. A per-call
            # `reset(seed=...)` therefore cannot actually reseed anything
            # downstream; silently accepting and ignoring it (as an earlier
            # version did) would violate Gymnasium's VectorEnv contract with
            # no error. Construct a new Env (and adapter) with the desired
            # EnvConfig.seed instead of reseeding an existing one.
            raise ValueError(
                "GymnasiumVectorAdapter.reset(seed=...) is not supported: this "
                "Env's determinism is fixed by EnvConfig.seed at construction, "
                "not by a per-call reset seed. Build a new Env/adapter with "
                "the desired SeedConfig instead."
            )
        self._state, obs = self._reset_fn(self._root_key)
        info = {"privileged_obs": np.asarray(obs.privileged)}
        return np.asarray(obs.deployable), info

    def step(self, actions: np.ndarray):
        action = jax.numpy.asarray(actions, dtype=jax.numpy.float32)
        self._state, obs, reward, terminated, truncated, info = self._step_fn(
            self._state, action
        )
        host = jax.device_get((obs, reward, terminated, truncated, info))
        obs_h, reward_h, terminated_h, truncated_h, info_h = host
        out_info = {
            "final_obs": np.asarray(info_h["final_obs"].deployable),
            "final_privileged_obs": np.asarray(info_h["final_obs"].privileged),
            "privileged_obs": np.asarray(obs_h.privileged),
            "reward_terms": np.asarray(info_h["reward_terms"]),
            "metrics": info_h["metrics"],
            "episode_steps": np.asarray(info_h["episode_steps"]),
        }
        return (
            np.asarray(obs_h.deployable),
            np.asarray(reward_h),
            np.asarray(terminated_h),
            np.asarray(truncated_h),
            out_info,
        )


class GymnasiumEnvAdapter:
    """B=1 through the IDENTICAL batched path -- never a separate codepath.
    Because the core auto-resets in-graph, ``step`` after done is defined
    and continues the new episode: a documented superset of the
    ``gymnasium.Env`` contract."""

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, env: Env, seed: int) -> None:
        if env.num_envs != 1:
            raise ValueError(f"GymnasiumEnvAdapter requires num_envs == 1, got {env.num_envs}")
        self._vec = GymnasiumVectorAdapter(env, seed)
        self.observation_space = self._vec.single_observation_space
        self.action_space = self._vec.single_action_space

    @staticmethod
    def _squeeze_info(info: dict) -> dict:
        def squeeze(v):
            if isinstance(v, dict):
                return {k: squeeze(vv) for k, vv in v.items()}
            return v[0] if isinstance(v, np.ndarray) else v

        return {k: squeeze(v) for k, v in info.items()}

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        obs, info = self._vec.reset(seed=seed, options=options)
        return obs[0], self._squeeze_info(info)

    def step(self, action: np.ndarray):
        obs, reward, terminated, truncated, info = self._vec.step(action[None, :])
        return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), self._squeeze_info(info)
