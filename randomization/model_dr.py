"""DR state that lives inside EnvState (DESIGN.md section 7).

Phase 4 ships the traced-state SHAPE only: ``sample_model_fields`` always
returns an empty dict (no ``mjx.Model`` leaves are ever randomized yet), and
``gain_scale`` is always ones. This is deliberately NOT a stub that gets
replaced later -- ``MjxSim.bind({})`` already returns the nominal model
unchanged (Phase 1), and ``Controller.reset(..., gain_scale=ones)`` already
means "no gain randomization" (Phase 2/3) -- so Phase 5 only needs to change
what ``sample_model_fields`` returns, never the plumbing that carries it.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from configs.randomization import RandomizationConfig
from robots.robot import Robot


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DRState:
    """``model_fields`` keys are static across the env's lifetime (Phase 4:
    always empty); ``gain_scale`` multiplies controller gains at reset."""

    model_fields: dict[str, jax.Array]
    gain_scale: Float[Array, "B nj"]


def sample_model_fields(
    cfg: RandomizationConfig, robot: Robot, key: jax.Array
) -> dict[str, jax.Array]:
    """Pure; safe to call inside jit. Returns {} when disabled (Phase 4
    default) or always, until Phase 5 implements per-field sampling."""
    del cfg, robot, key
    return {}


def sample_gain_scale(
    cfg: RandomizationConfig, robot: Robot, key: jax.Array, batch_size: int
) -> jax.Array:
    """(B, nj) multiplier for controller gains; ones (no randomization)
    until Phase 5."""
    del cfg, key
    return jnp.ones((batch_size, robot.nj), jnp.float32)
