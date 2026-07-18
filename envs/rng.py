"""Deterministic PRNG streams.

Every random key in the stack is a PURE FUNCTION of
``(seed, stream, env_idx, episode[, step])`` via ``jax.random.fold_in`` —
there is no key chaining and no PRNG key stored in ``EnvState``. This makes
an env's i-th episode bit-identical regardless of when other batch lanes
reset, and gives provable stream isolation: extra draws from one stream can
never perturb another.

Bit-reproducibility is guaranteed (and CI-tested) on the ``impl='jax'`` CPU
reference path; MuJoCo-Warp GPU runs are same-seed statistically
reproducible (accepted 2026-07-18, see DECISIONS.md).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int


class Stream(enum.IntEnum):
    """Named PRNG streams. Values are folded into keys; never reorder."""

    ENV_RESET = 0            # initial-state perturbation at (auto-)reset
    DOMAIN_RANDOMIZATION = 1  # model fields, gain multipliers, delays, pushes
    TASK_GOALS = 2           # command / goal sampling
    OBS_NOISE = 3            # per-step observation noise
    POLICY = 4               # reserved for training code; the env never consumes


@dataclass(frozen=True)
class SeedConfig:
    """Separate root seeds for the env, the randomization, and the policy
    (CLAUDE.md non-negotiable)."""

    env: int
    randomization: int
    policy: int

    def root_for(self, stream: Stream) -> int:
        if stream is Stream.DOMAIN_RANDOMIZATION:
            return self.randomization
        if stream is Stream.POLICY:
            return self.policy
        return self.env


def stream_root(seeds: SeedConfig, stream: Stream) -> jax.Array:
    """Base key for a stream: fold_in(PRNGKey(root seed), stream id)."""
    return jax.random.fold_in(jax.random.key(seeds.root_for(stream)), int(stream))


def episode_key(
    seeds: SeedConfig,
    stream: Stream,
    env_idx: Int[Array, "B"],
    episode: Int[Array, "B"],
) -> jax.Array:
    """Per-env keys for one episode: shape (B,) typed PRNG keys.

    Pure in (seed, stream, env, episode); independent of when resets fire in
    other batch lanes.
    """
    base = stream_root(seeds, stream)
    return jax.vmap(lambda e, ep: jax.random.fold_in(jax.random.fold_in(base, e), ep))(
        env_idx, episode
    )


def step_key(
    seeds: SeedConfig,
    stream: Stream,
    env_idx: Int[Array, "B"],
    episode: Int[Array, "B"],
    step: Int[Array, "B"],
) -> jax.Array:
    """Per-env, per-step keys (e.g. observation noise): fold the in-episode
    step counter into the episode key."""
    keys = episode_key(seeds, stream, env_idx, episode)
    return jax.vmap(jax.random.fold_in)(keys, step)


def env_indices(batch_size: int) -> Int[Array, "B"]:
    """The canonical (B,) int32 env index vector."""
    return jnp.arange(batch_size, dtype=jnp.int32)
