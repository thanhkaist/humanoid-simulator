"""Action/observation latency ring buffers (DESIGN.md section 6.3).

Buffer depths are static (config-determined), so shapes never change under
domain randomization; only the per-env delay within that fixed depth varies.
With ``(0, 0)`` ranges (Phase 4's default -- Phase 5 wires nonzero DR-sampled
delays) the buffers degenerate to a depth-1 pass-through: the same code path,
no branch, per DESIGN.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int


@dataclass(frozen=True)
class LatencyConfig:
    obs_delay_range: tuple[int, int] = (0, 0)  # inclusive, policy steps
    act_delay_range: tuple[int, int] = (0, 0)

    @property
    def obs_depth(self) -> int:
        return self.obs_delay_range[1] + 1

    @property
    def act_depth(self) -> int:
        return self.act_delay_range[1] + 1


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class LatencyState:
    obs_buf: Float[Array, "B L_obs D"]  # deployable obs only
    act_buf: Float[Array, "B L_act A"]  # normalized actions
    obs_delay: Int[Array, "B"]  # per-env, resampled at every reset (DR stream)
    act_delay: Int[Array, "B"]


def sample_latency_delays(
    cfg: LatencyConfig, key: jax.Array, batch_size: int
) -> tuple[Int[Array, "B"], Int[Array, "B"]]:
    """Per-env delay (policy steps), uniform over the configured inclusive
    range -- the DR-stream sampler ``reset_latency_state``'s docstring
    promises but that, until now, no function actually implemented (every
    caller hardcoded zero regardless of the configured range). With the
    Phase-4 default ``(0, 0)`` this always returns zeros: same code path,
    no branch, identical behavior to before this existed."""
    del batch_size  # shape comes from `key`, already (B,)-batched
    _LATENCY_TAG = 0xBA7E17  # isolates this draw from other DR-stream sub-samplers sharing k_dr
    key = jax.vmap(lambda k: jax.random.fold_in(k, _LATENCY_TAG))(key)
    k_obs, k_act = jax.vmap(lambda k: tuple(jax.random.split(k)))(key)
    obs_delay = jax.vmap(
        lambda k: jax.random.randint(k, (), cfg.obs_delay_range[0], cfg.obs_delay_range[1] + 1)
    )(k_obs)
    act_delay = jax.vmap(
        lambda k: jax.random.randint(k, (), cfg.act_delay_range[0], cfg.act_delay_range[1] + 1)
    )(k_act)
    return obs_delay.astype(jnp.int32), act_delay.astype(jnp.int32)


def init_latency_state(
    cfg: LatencyConfig, batch_size: int, obs_dim: int, action_dim: int
) -> LatencyState:
    """Zeroed buffers / zero delay; callers overwrite obs_buf with the true
    first observation and resample delays at each (auto-)reset."""
    return LatencyState(
        obs_buf=jnp.zeros((batch_size, cfg.obs_depth, obs_dim), jnp.float32),
        act_buf=jnp.zeros((batch_size, cfg.act_depth, action_dim), jnp.float32),
        obs_delay=jnp.zeros((batch_size,), jnp.int32),
        act_delay=jnp.zeros((batch_size,), jnp.int32),
    )


def _ring_push(buf: jax.Array, slot: Int[Array, "B"], value: jax.Array) -> jax.Array:
    """buf: (B, L, ...), slot: (B,) int32 in [0, L). Batched scatter."""
    batch = jnp.arange(buf.shape[0])
    return buf.at[batch, slot].set(value)


def _ring_read(buf: jax.Array, idx: Int[Array, "B"]) -> jax.Array:
    """buf: (B, L, ...), idx: (B,) int32 in [0, L). Batched gather."""
    batch = jnp.arange(buf.shape[0])
    return buf[batch, idx]


def push_action(
    state: LatencyState, step_count: Int[Array, "B"], action: Float[Array, "B A"]
) -> LatencyState:
    depth = state.act_buf.shape[1]
    slot = step_count % depth
    return LatencyState(
        obs_buf=state.obs_buf,
        act_buf=_ring_push(state.act_buf, slot, action),
        obs_delay=state.obs_delay,
        act_delay=state.act_delay,
    )


def read_action(state: LatencyState, step_count: Int[Array, "B"]) -> Float[Array, "B A"]:
    depth = state.act_buf.shape[1]
    idx = (step_count - state.act_delay) % depth
    return _ring_read(state.act_buf, idx)


def push_obs(
    state: LatencyState, step_count: Int[Array, "B"], obs: Float[Array, "B D"]
) -> LatencyState:
    depth = state.obs_buf.shape[1]
    slot = step_count % depth
    return LatencyState(
        obs_buf=_ring_push(state.obs_buf, slot, obs),
        act_buf=state.act_buf,
        obs_delay=state.obs_delay,
        act_delay=state.act_delay,
    )


def read_obs(state: LatencyState, step_count: Int[Array, "B"]) -> Float[Array, "B D"]:
    depth = state.obs_buf.shape[1]
    idx = (step_count - state.obs_delay) % depth
    return _ring_read(state.obs_buf, idx)


def reset_latency_state(
    cfg: LatencyConfig,
    first_obs: Float[Array, "B D"],
    action_dim: int,
    obs_delay: Int[Array, "B"],
    act_delay: Int[Array, "B"],
) -> LatencyState:
    """Reset contract: obs_buf filled by BROADCASTING the first post-reset
    observation across all depth slots (never stale prior-episode data, never
    zeros-as-fake-history); act_buf zeros (the neutral normalized action);
    delays come from the caller (DR stream; zero when DR is off)."""
    batch, depth_obs = first_obs.shape[0], cfg.obs_depth
    obs_buf = jnp.broadcast_to(first_obs[:, None, :], (batch, depth_obs, first_obs.shape[-1]))
    act_buf = jnp.zeros((batch, cfg.act_depth, action_dim), jnp.float32)
    return LatencyState(obs_buf=obs_buf, act_buf=act_buf, obs_delay=obs_delay, act_delay=act_delay)
