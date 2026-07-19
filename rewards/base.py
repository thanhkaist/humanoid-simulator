"""RewardTerm: one named, unweighted reward contribution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from jaxtyping import Array, Float
from robots.robot import Robot

if TYPE_CHECKING:  # avoid a runtime dependency on envs (which depends on rewards)
    from envs.types import StepContext


@dataclass(frozen=True)
class RewardTerm:
    name: str
    fn: Callable[[Robot, StepContext], Float[Array, "B"]]  # UNWEIGHTED
    # fn's docstring MUST state sign and intent, e.g.:
    # "Positive; exp(-|v_xy - cmd|^2 / sigma^2). Rewards tracking the
    # commanded planar velocity."
    penalty: bool = False
    # True for a magnitude-only term (rewards/regularizers.py-style: zero
    # when good, grows when bad) that a NEGATIVE weight turns into a penalty.
    # RewardManager rejects a non-negative weight for penalty=True terms and
    # a negative weight for penalty=False terms -- CLAUDE.md: "if a term is
    # trivially exploitable, say so"; an accidentally-flipped sign is the
    # single most common way to turn a reward-hacking guard into free reward
    # (caught in Phase-4 adversarial review: a demo script's uniform +1.0
    # default weight dict did exactly this to every penalty term).
