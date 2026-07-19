"""DR state that lives inside EnvState (DESIGN.md section 7).

``sample_model_fields`` samples the whitelisted ``mjx.Model`` leaves
multiplicatively around their nominal values (except ``qpos0_offset``,
which is additive and touches only the canonical actuated joints -- never
the free-joint quaternion block, which a naive addition would denormalize).
``sample_gain_scale`` samples the per-joint PD-gain multiplier consumed by
``Controller.reset`` (gains live in the controller, not the model, since
Phase 1's D4 made every actuator a pure motor).

``dr_field_names(cfg)`` is the STATIC set of actual ``mjx.Model`` attribute
names ``sample_model_fields`` will produce for a given config -- it must
match the ``dr_fields`` a ``MjxSim`` was constructed with (``MjxSim.bind``
requires the key set to be fixed at construction; changing WHICH fields are
randomized is a reconfiguration that recompiles, never a per-step choice).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from randomization.pushes import PushConfig, PushState, sample_push_schedule
from robots.robot import Robot

if TYPE_CHECKING:  # avoid a runtime dependency on configs.randomization (which
    # imports randomization.pushes, triggering this package's __init__ first)
    from configs.randomization import RandomizationConfig

# Config field name -> actual mjx.Model attribute name (differs only for
# qpos0_offset, whose target is the model's ``qpos0`` leaf).
_MODEL_ATTR = {
    "body_mass": "body_mass",
    "body_inertia": "body_inertia",
    "geom_friction": "geom_friction",
    "dof_damping": "dof_damping",
    "dof_armature": "dof_armature",
    "dof_frictionloss": "dof_frictionloss",
    "qpos0_offset": "qpos0",
}
# The 6 multiplicative model fields + actuator_gain: physically a mass,
# inertia, friction, damping, armature, frictionloss, or PD-gain multiplier
# must be strictly positive (a zero-or-negative sample silently produces an
# invalid physical model with no error). qpos0_offset is additive and
# excluded -- negative offsets are physically meaningful.
_MULTIPLICATIVE_FIELDS = (
    "body_mass",
    "body_inertia",
    "geom_friction",
    "dof_damping",
    "dof_armature",
    "dof_frictionloss",
    "actuator_gain",
)
# Distinct per-sub-sampler tags folded into the DOMAIN_RANDOMIZATION-stream
# key before any further splitting, so independent consumers of the same
# per-episode k_dr key (model fields, gain scale, pushes) can never draw
# correlated randomness from each other (provable stream isolation, tested).
_MODEL_FIELDS_TAG = 1
_GAIN_SCALE_TAG = 2


def validate_randomization_config(cfg: RandomizationConfig) -> None:
    """Fail loudly at construction (Env.__init__) rather than silently
    producing a physically-invalid (negative mass/inertia/friction/damping/
    armature/frictionloss/gain) model or a NaN-prone solver deep inside a
    jitted step. No-op when DR is disabled."""
    if not cfg.enable:
        return
    for field in _MULTIPLICATIVE_FIELDS:
        rng = getattr(cfg, field)
        if rng is not None and rng.low <= 0.0:
            raise ValueError(
                f"RandomizationConfig.{field} is a multiplicative range around the "
                f"nominal value; low must be > 0 (got low={rng.low}, high={rng.high}) "
                "-- a zero or negative sample silently produces an invalid physical "
                "model (negative mass/inertia/friction/damping/armature/frictionloss/gain)."
            )


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class DRState:
    """``model_fields`` keys are static across the env's lifetime (the
    ``dr_field_names(cfg)`` set); ``gain_scale`` multiplies controller gains
    at reset; ``push`` is the current push-recovery schedule (see
    ``randomization/pushes.py``)."""

    model_fields: dict[str, jax.Array]
    gain_scale: Float[Array, "B nj"]
    push: PushState


def dr_field_names(cfg: RandomizationConfig) -> tuple[str, ...]:
    """The static set of mjx.Model attribute names ``sample_model_fields``
    produces for this config -- pass this as ``MjxSim(..., dr_fields=...)``.
    Empty whenever DR is disabled or no per-field range is set (matching
    ``sample_model_fields``'s ``{}`` return in that case)."""
    if not cfg.enable:
        return ()
    names = [
        attr
        for field, attr in _MODEL_ATTR.items()
        if getattr(cfg, field) is not None
    ]
    return tuple(sorted(names))


def dr_model_fields_size(robot: Robot, field_names: tuple[str, ...]) -> int:
    """Total flattened width of the ``model_fields`` dict for the given
    static field-name set -- used to size the generic ``dr_model_fields``
    privileged observation term ``Env.__init__`` attaches whenever DR model
    fields are configured (DESIGN.md sec 10(a): "DR params ... from
    ctx.dr.model_fields" is a privileged locomotion observation)."""
    nbody = robot.mj_model.nbody
    ngeom = robot.mj_model.ngeom
    sizes = {
        "body_mass": nbody,
        "body_inertia": nbody * 3,
        "geom_friction": ngeom * 3,
        "dof_damping": robot.nv,
        "dof_armature": robot.nv,
        "dof_frictionloss": robot.nv,
        "qpos0": robot.nq,
    }
    return sum(sizes[name] for name in field_names)


def _sample_multiplicative(nominal: jax.Array, key: jax.Array, low: float, high: float) -> jax.Array:
    """(B, *nominal.shape); nominal * per-(env, leaf-element) uniform factor."""
    mult = jax.vmap(lambda k: jax.random.uniform(k, nominal.shape, minval=low, maxval=high))(key)
    return nominal[None, ...] * mult


def _sample_qpos0_offset(
    robot: Robot, nominal_qpos0: jax.Array, key: jax.Array, low: float, high: float
) -> jax.Array:
    """(B, nq); additive offset on the canonical actuated joints ONLY -- the
    free-joint block (position + quaternion), if present, is left exactly at
    nominal, since a naive additive perturbation would denormalize a unit
    quaternion and silently corrupt orientation."""
    batch = key.shape[0]
    delta = jax.vmap(lambda k: jax.random.uniform(k, (robot.nj,), minval=low, maxval=high))(key)
    base = jnp.broadcast_to(nominal_qpos0, (batch, nominal_qpos0.shape[0]))
    return base.at[:, robot.q_adr].add(delta)


def sample_model_fields(
    cfg: RandomizationConfig, robot: Robot, key: jax.Array
) -> dict[str, jax.Array]:
    """Pure; safe to call inside jit. ``key`` is a (B,)-batched per-env key
    (the DOMAIN_RANDOMIZATION-stream episode key). Returns {} when disabled
    or no field has a configured range -- composes with ``MjxSim.bind({})``
    unchanged (nominal model)."""
    field_names = dr_field_names(cfg)
    if not field_names:
        return {}
    robot._need_sim()
    model = robot.sim.nominal_model  # type: ignore[union-attr]

    key = jax.vmap(lambda k: jax.random.fold_in(k, _MODEL_FIELDS_TAG))(key)
    subkeys = jax.vmap(lambda k: jax.random.split(k, len(field_names)))(key)

    out: dict[str, jax.Array] = {}
    for i, attr in enumerate(field_names):
        k_i = subkeys[:, i]
        if attr == "qpos0":
            rng = cfg.qpos0_offset
            out[attr] = _sample_qpos0_offset(robot, model.qpos0, k_i, rng.low, rng.high)
        else:
            cfg_field = next(f for f, a in _MODEL_ATTR.items() if a == attr)
            rng = getattr(cfg, cfg_field)
            out[attr] = _sample_multiplicative(getattr(model, attr), k_i, rng.low, rng.high)
    return out


def sample_gain_scale(
    cfg: RandomizationConfig, robot: Robot, key: jax.Array, batch_size: int
) -> jax.Array:
    """(B, nj) multiplier for controller gains; ones (no randomization) when
    disabled or ``actuator_gain`` is unset."""
    if not cfg.enable or cfg.actuator_gain is None:
        return jnp.ones((batch_size, robot.nj), jnp.float32)
    key = jax.vmap(lambda k: jax.random.fold_in(k, _GAIN_SCALE_TAG))(key)
    low, high = cfg.actuator_gain.low, cfg.actuator_gain.high
    return jax.vmap(lambda k: jax.random.uniform(k, (robot.nj,), minval=low, maxval=high))(key)


def effective_push_config(cfg: RandomizationConfig) -> PushConfig:
    """``RandomizationConfig.enable=False`` is the documented master switch
    ("keeps every field inert") -- it must override a nested
    ``push.enable=True`` too, not just be silently ignored by it."""
    if cfg.enable:
        return cfg.push
    return dataclasses.replace(cfg.push, enable=False)


def sample_dr_state(
    cfg: RandomizationConfig, robot: Robot, key: jax.Array, batch_size: int, policy_dt: float
) -> DRState:
    """Convenience bundle: one call for the three DR-stream sub-samplers,
    used identically at cold reset and every in-graph auto-reset."""
    return DRState(
        model_fields=sample_model_fields(cfg, robot, key),
        gain_scale=sample_gain_scale(cfg, robot, key, batch_size),
        push=sample_push_schedule(effective_push_config(cfg), key, batch_size, policy_dt),
    )
