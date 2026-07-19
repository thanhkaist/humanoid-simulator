"""Domain-randomization configuration structure.

Phase 4 defines the SHAPE only (``RandomizationConfig`` and the ``dr`` field
it implies in ``EnvState``) so the env core never needs a breaking
retrofit — CLAUDE.md: "build in from the start, don't retrofit." With
``enable=False`` (the default), every range is unused and
``randomization.model_dr.sample_model_fields`` returns an empty dict, which
composes with ``MjxSim.bind`` unchanged (an empty dict binds the nominal
model). Actual sampling distributions, the push mechanism, and per-task
config overlays are Phase 5's job.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RangeCfg:
    """A multiplicative or additive randomization range; semantics are
    defined per-field by the Phase-5 sampler that consumes it."""

    low: float
    high: float


@dataclass(frozen=True)
class RandomizationConfig:
    """Per-task DR toggle. All fields are placeholders until Phase 5 wires
    ``randomization/model_dr.py``'s actual sampling; ``enable=False`` keeps
    them fully inert (see module docstring)."""

    enable: bool = False
    body_mass: RangeCfg | None = None
    body_inertia: RangeCfg | None = None
    geom_friction: RangeCfg | None = None
    dof_damping: RangeCfg | None = None
    dof_armature: RangeCfg | None = None
    dof_frictionloss: RangeCfg | None = None
    actuator_gain: RangeCfg | None = None
    qpos0_offset: RangeCfg | None = None
