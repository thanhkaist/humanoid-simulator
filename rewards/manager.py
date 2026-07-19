"""RewardManager: combines named RewardTerms into one weighted total, with
every term logged separately (CLAUDE.md: no monolithic reward function)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Mapping, Sequence

import jax.numpy as jnp
from jaxtyping import Array, Float
from robots.robot import Robot

from rewards.base import RewardTerm

if TYPE_CHECKING:
    from envs.types import StepContext


class RewardManager:
    def __init__(
        self,
        terms: Sequence[RewardTerm],
        weights: Mapping[str, float],
        policy_dt: float,
        scale_by_dt: bool = True,
    ) -> None:
        term_names = {t.name for t in terms}
        missing = term_names - set(weights)
        if missing:
            raise ValueError(f"reward terms missing a weight: {sorted(missing)}")
        unknown = set(weights) - term_names
        if unknown:
            raise ValueError(f"reward weights reference unknown terms: {sorted(unknown)}")

        sign_errors = [
            f"'{t.name}' is a penalty (magnitude-only); weight must be <= 0, got {weights[t.name]}"
            if t.penalty and weights[t.name] > 0
            else f"'{t.name}' is not a penalty but has a negative weight ({weights[t.name]}); "
            "mark it RewardTerm(..., penalty=True) if that's intentional"
            for t in terms
            if (t.penalty and weights[t.name] > 0) or (not t.penalty and weights[t.name] < 0)
        ]
        if sign_errors:
            raise ValueError(f"reward weight sign mismatch: {'; '.join(sign_errors)}")

        self._terms: tuple[RewardTerm, ...] = tuple(terms)
        self.term_names: tuple[str, ...] = tuple(t.name for t in self._terms)
        self._weights = jnp.asarray([weights[n] for n in self.term_names], jnp.float32)
        self._policy_dt = float(policy_dt)
        self._scale_by_dt = bool(scale_by_dt)

    def __call__(
        self, robot: Robot, ctx: StepContext
    ) -> tuple[Float[Array, "B"], Float[Array, "B n_terms"]]:
        raw = jnp.stack([t.fn(robot, ctx) for t in self._terms], axis=-1)  # (B, n_terms)
        per_term = raw * self._weights  # weighted contribution
        if self._scale_by_dt:
            per_term = per_term * self._policy_dt
        total = jnp.sum(per_term, axis=-1)
        return total, per_term
