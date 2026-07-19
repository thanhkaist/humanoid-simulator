"""Domain-randomization configuration structure (DESIGN.md section 7).

``enable=False`` (the default) keeps every field inert:
``randomization.model_dr.sample_model_fields`` returns ``{}`` (composes with
``MjxSim.bind`` unchanged), ``sample_gain_scale`` returns ones, and
``sample_push_schedule`` returns the all-zero, no-op ``PushState``.

Field semantics (see ``randomization/model_dr.py``): ``body_mass``,
``body_inertia``, ``geom_friction``, ``dof_damping``, ``dof_armature``,
``dof_frictionloss`` are MULTIPLICATIVE ranges around the nominal model
value (e.g. ``RangeCfg(0.8, 1.2)`` -> +/-20%); ``qpos0_offset`` is an
ADDITIVE range (radians/meters) applied only to the canonical actuated
joints, never the free-joint block; ``actuator_gain`` is a multiplicative
range on the controller's PD gains (model-adjacent but consumed by
``Controller.reset``, since Phase 1's D4 made every actuator a pure motor).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from randomization.pushes import PushConfig


@dataclass(frozen=True)
class RangeCfg:
    """A multiplicative or additive randomization range; semantics are
    defined per-field by the sampler that consumes it (see module docstring).
    Field-specific validity (e.g. strictly positive for a multiplicative
    field) is checked by ``randomization.model_dr.validate_randomization_config``
    at ``Env`` construction, since that check depends on which config field
    this range is attached to; only the generic ``low <= high`` shape is
    checked here."""

    low: float
    high: float

    def __post_init__(self) -> None:
        if self.low > self.high:
            raise ValueError(f"RangeCfg: low ({self.low}) must be <= high ({self.high})")


@dataclass(frozen=True)
class RandomizationConfig:
    """Per-task DR toggle."""

    enable: bool = False
    body_mass: RangeCfg | None = None
    body_inertia: RangeCfg | None = None
    geom_friction: RangeCfg | None = None
    dof_damping: RangeCfg | None = None
    dof_armature: RangeCfg | None = None
    dof_frictionloss: RangeCfg | None = None
    actuator_gain: RangeCfg | None = None
    qpos0_offset: RangeCfg | None = None
    push: PushConfig = field(default_factory=PushConfig)
