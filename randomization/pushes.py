"""Push-recovery domain randomization (DESIGN.md section 7).

Only the default ``velocity_kick`` mode is implemented: at the policy-step
boundary, ``qvel[root_lin] += push_vel`` exactly when ``step_count ==
next_push_step``, then a fresh interval + velocity is drawn for the next
kick (a recurring, per-episode-resampled schedule, not a one-shot). The
design's optional ``force_window`` mode (a sustained ``xfrc_applied`` force
held for a sampled duration) is NOT implemented -- it would need per-
physics-substep state threaded through ``Env.step``'s inner ``lax.scan``
carry, a materially larger change than this reference hook needs; see
DECISIONS.md, Phase 5. ``PushState.steps_left`` is reserved for that mode
and stays zero under ``velocity_kick``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

# Distinct tags so the initial per-episode schedule and each in-episode
# reschedule draw from provably independent randomness, even though both
# ultimately derive from the same DOMAIN_RANDOMIZATION-stream key.
_SCHEDULE_TAG = 3
_RESCHEDULE_TAG = 4


@dataclass(frozen=True)
class PushConfig:
    enable: bool = False
    interval_range_s: tuple[float, float] = (2.0, 6.0)
    magnitude_range_mps: tuple[float, float] = (0.0, 1.0)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class PushState:
    next_push_step: Int[Array, "B"]
    push_vel: Float[Array, "B 3"]
    steps_left: Int[Array, "B"]  # reserved for a future force_window mode


def _sample_push_vel(key: jax.Array, low: float, high: float) -> jax.Array:
    """A horizontal shove: uniform random heading, magnitude in [low, high]
    m/s, zero vertical component (the standard legged-robot push-recovery
    disturbance; a vertical kick is not a meaningful recovery test)."""
    k_ang, k_mag = jax.random.split(key)
    angle = jax.random.uniform(k_ang, (), minval=0.0, maxval=2.0 * jnp.pi)
    mag = jax.random.uniform(k_mag, (), minval=low, maxval=high)
    return jnp.array([mag * jnp.cos(angle), mag * jnp.sin(angle), 0.0])


def _sample_interval_steps(key: jax.Array, low_s: float, high_s: float, policy_dt: float) -> jax.Array:
    lo = max(1, round(low_s / policy_dt))
    hi = max(lo, round(high_s / policy_dt))
    return jax.random.randint(key, (), lo, hi + 1)


def sample_push_schedule(
    cfg: PushConfig, key: jax.Array, batch_size: int, policy_dt: float
) -> PushState:
    """Fresh per-episode schedule. Disabled: all-zero state, which
    ``apply_push``/``reschedule_push`` treat as an exact no-op (adding 0.0
    velocity is bitwise-neutral)."""
    if not cfg.enable:
        return PushState(
            next_push_step=jnp.zeros((batch_size,), jnp.int32),
            push_vel=jnp.zeros((batch_size, 3), jnp.float32),
            steps_left=jnp.zeros((batch_size,), jnp.int32),
        )
    key = jax.vmap(lambda k: jax.random.fold_in(k, _SCHEDULE_TAG))(key)
    k_int, k_vel = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
    lo_s, hi_s = cfg.interval_range_s
    lo_v, hi_v = cfg.magnitude_range_mps
    interval = jax.vmap(lambda k: _sample_interval_steps(k, lo_s, hi_s, policy_dt))(k_int)
    vel = jax.vmap(lambda k: _sample_push_vel(k, lo_v, hi_v))(k_vel)
    return PushState(
        next_push_step=interval.astype(jnp.int32),
        push_vel=vel,
        steps_left=jnp.zeros((batch_size,), jnp.int32),
    )


def apply_push(robot, data, push: PushState, step_count: jax.Array):
    """``qvel[root_lin] += push_vel`` where ``step_count == next_push_step``.

    Called unconditionally every ``Env.step`` regardless of whether push is
    enabled for this task, so a fixed-base robot with push disabled (the
    common/default case) must be a safe no-op here, not an error --
    ``Env.__init__`` is what rejects ``push.enable=True`` on a fixed-base
    robot at construction (randomization/model_dr.py). This still guards
    (rather than doing what every other root accessor on ``Robot`` does,
    which is raise) so that a direct caller bypassing that construction
    check on a fixed-base robot gets a harmless no-op instead of
    ``dynamic_slice_in_dim`` silently wrapping a negative ``root_v_adr``
    into the end of the array."""
    if robot.root_v_adr < 0:
        return data
    due = step_count == push.next_push_step
    root_lin = jax.lax.dynamic_slice_in_dim(data.qvel, robot.root_v_adr, 3, axis=1)
    kicked = root_lin + jnp.where(due[:, None], push.push_vel, 0.0)
    qvel = jax.lax.dynamic_update_slice_in_dim(data.qvel, kicked, robot.root_v_adr, axis=1)
    return data.replace(qvel=qvel)


def reschedule_push(
    cfg: PushConfig, push: PushState, key: jax.Array, step_count: jax.Array, policy_dt: float
) -> PushState:
    """Where a push just fired this step, draw a fresh interval + velocity
    for the next one; a no-op everywhere else (and everywhere, when
    disabled -- ``push`` is already the all-zero state from
    ``sample_push_schedule``, so ``due`` can only ever be trivially true
    against a zero velocity)."""
    if not cfg.enable:
        return push
    due = step_count == push.next_push_step
    key = jax.vmap(lambda k: jax.random.fold_in(k, _RESCHEDULE_TAG))(key)
    k_int, k_vel = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
    lo_s, hi_s = cfg.interval_range_s
    lo_v, hi_v = cfg.magnitude_range_mps
    fresh_interval = jax.vmap(lambda k: _sample_interval_steps(k, lo_s, hi_s, policy_dt))(k_int)
    fresh_vel = jax.vmap(lambda k: _sample_push_vel(k, lo_v, hi_v))(k_vel)
    next_push_step = jnp.where(due, step_count + 1 + fresh_interval, push.next_push_step)
    push_vel = jnp.where(due[:, None], fresh_vel, push.push_vel)
    return PushState(
        next_push_step=next_push_step.astype(jnp.int32), push_vel=push_vel, steps_left=push.steps_left
    )
