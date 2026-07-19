"""Observation spec: privileged/deployable split enforced by construction
(DESIGN.md section 6.1).

There is exactly one declared, ordered term list; ``compute`` is the ONLY
producer of :class:`~envs.types.Obs`, and its deployable branch iterates
``deployable_terms`` only. ``ObsSpec`` exposes no combined-vector API — a
privileged term literally cannot reach the policy without editing this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from envs.types import Obs, StepContext
from robots.robot import Robot

ObsFn = Callable[[Robot, StepContext], Float[Array, "B size"]]


@dataclass(frozen=True)
class NoiseConfig:
    kind: str  # "gaussian" | "uniform"
    scale: float | tuple[float, ...]  # PHYSICAL units, applied pre-scaling


@dataclass(frozen=True)
class ObsTerm:
    name: str
    size: int
    fn: ObsFn
    privileged: bool = False
    noise: NoiseConfig | None = None  # build error if set on a privileged term
    scale: float | tuple[float, ...] = 1.0
    clip: tuple[float, float] | None = None


def _apply_noise(raw: jax.Array, term: ObsTerm, key: jax.Array | None) -> jax.Array:
    """``key``, when given, is a (B,)-batched per-env key (envs/rng.py) --
    every jax.random sampling call here must jax.vmap over it; passing it
    straight to fold_in/normal/uniform raises (those require a scalar key)."""
    if term.noise is None or key is None:
        return raw
    scale = jnp.asarray(term.noise.scale, jnp.float32)
    size = raw.shape[1:]
    if term.noise.kind == "gaussian":
        return raw + scale * jax.vmap(lambda k: jax.random.normal(k, size))(key)
    if term.noise.kind == "uniform":
        return raw + jax.vmap(lambda k: jax.random.uniform(k, size, minval=-scale, maxval=scale))(key)
    raise ValueError(f"unknown noise kind '{term.noise.kind}' for term '{term.name}'")


def _scale_clip(raw: jax.Array, term: ObsTerm) -> jax.Array:
    out = raw * jnp.asarray(term.scale, jnp.float32)
    if term.clip is not None:
        out = jnp.clip(out, term.clip[0], term.clip[1])
    return out


class ObsSpec:
    """Frozen at env init from the Task's ordered term list."""

    def __init__(self, terms: tuple[ObsTerm, ...]) -> None:
        names = [t.name for t in terms]
        if len(set(names)) != len(names):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate ObsTerm names: {dupes}")
        for t in terms:
            if t.size <= 0:
                raise ValueError(f"ObsTerm '{t.name}' must have size > 0, got {t.size}")
            if t.privileged and t.noise is not None:
                raise ValueError(
                    f"ObsTerm '{t.name}' is privileged but has noise configured -- "
                    "privileged obs are ground truth for the critic; noising them "
                    "is a config mistake, not a feature"
                )

        self.terms: tuple[ObsTerm, ...] = terms
        self.deployable_terms: tuple[ObsTerm, ...] = tuple(t for t in terms if not t.privileged)
        self.privileged_terms: tuple[ObsTerm, ...] = tuple(t for t in terms if t.privileged)
        self.deployable_size: int = sum(t.size for t in self.deployable_terms)
        self.privileged_size: int = sum(t.size for t in self.privileged_terms)

        self._deployable_slices: dict[str, slice] = {}
        offset = 0
        for t in self.deployable_terms:
            self._deployable_slices[t.name] = slice(offset, offset + t.size)
            offset += t.size
        self._privileged_slices: dict[str, slice] = {}
        offset = 0
        for t in self.privileged_terms:
            self._privileged_slices[t.name] = slice(offset, offset + t.size)
            offset += t.size

    def deployable_slice(self, name: str) -> slice:
        return self._deployable_slices[name]  # KeyError if unknown OR privileged

    def privileged_slice(self, name: str) -> slice:
        return self._privileged_slices[name]

    def compute(
        self, robot: Robot, ctx: StepContext, noise_key: jax.Array | None
    ) -> Obs:
        """Evaluate every term once; build TWO concatenations from the ONE
        list. Deployable: raw -> +noise (physical units) -> *scale -> clip.
        Privileged: raw -> *scale -> clip (never noised)."""
        raw_by_name: dict[str, jax.Array] = {t.name: t.fn(robot, ctx) for t in self.terms}

        deployable_parts = []
        for i, t in enumerate(self.deployable_terms):
            # noise_key is (B,)-batched; fold in the (static, Python-int)
            # term index per-env via vmap, not a bare fold_in on the array.
            key_i = jax.vmap(lambda k: jax.random.fold_in(k, i))(noise_key) if noise_key is not None else None
            noised = _apply_noise(raw_by_name[t.name], t, key_i)
            deployable_parts.append(_scale_clip(noised, t))
        privileged_parts = [_scale_clip(raw_by_name[t.name], t) for t in self.privileged_terms]

        batch = next(iter(raw_by_name.values())).shape[0] if raw_by_name else 0
        deployable = (
            jnp.concatenate(deployable_parts, axis=-1)
            if deployable_parts
            else jnp.zeros((batch, 0), jnp.float32)
        )
        privileged = (
            jnp.concatenate(privileged_parts, axis=-1)
            if privileged_parts
            else jnp.zeros((batch, 0), jnp.float32)
        )
        return Obs(deployable=deployable.astype(jnp.float32), privileged=privileged.astype(jnp.float32))
