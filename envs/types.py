"""Core value types shared by the Task protocol and the Env core.

Quaternions ``(w, x, y, z)``, SI units, radians throughout. All pytree
dataclasses are registered so they flow through ``lax.scan`` carries and the
in-graph auto-reset merge (``jax.tree.map(where, ...)`` / ``data.where``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
from jaxtyping import Array, Float, Int

from envs.latency import LatencyState
from randomization.model_dr import DRState
from sim.types import SimData


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Obs:
    """The only thing ``ObsSpec.compute`` ever produces (envs/obs_spec.py)."""

    deployable: Float[Array, "B D"]  # policy input; noised + delayed
    privileged: Float[Array, "B P"]  # critic-only; always clean, always current


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class TaskState:
    """Shared by every task -- task-specific data lives entirely in
    ``command`` (a task-defined pytree), not in per-task TaskState
    subclasses. All leaves lead with B."""

    command: Any  # task-specific command pytree, (B, ...) leaves
    steps_since_resample: Int[Array, "B"]
    curriculum: Any  # e.g. level (B,) int32; survives auto-reset
    metrics: dict[str, Float[Array, "B"]]  # episodic diagnostics, logged via info


@dataclass(frozen=True)
class StepContext:
    """Everything reward/obs/termination terms may read. Built once per
    policy step; NOT a registered pytree (constructed and consumed entirely
    within one already-traced ``Env.step`` call, never a scan carry)."""

    model: Any  # mjx.Model; ACTIVE model (DR-bound), traced
    data: SimData  # post-physics state
    prev_data: SimData | None  # pre-step state; None unless cfg.keep_prev_data
    task: TaskState
    ctrl: Any  # ControllerState of whichever controller the env uses
    dr: DRState
    command: Any  # the held Command for this policy step
    action: Float[Array, "B A"]  # in [-1, 1]
    last_action: Float[Array, "B A"]
    tau_sq_mean: Float[Array, "B nu"]  # mean squared torque over the policy step


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EnvState:
    """The full carry: everything needed to resume stepping bit-identically.
    No PRNG key here -- every key is a pure function of
    (seed, stream, env_idx, episode[, step]) (envs/rng.py)."""

    data: SimData
    ctrl: Any
    task: TaskState
    dr: DRState
    latency: LatencyState
    episode: Int[Array, "B"]
    step_count: Int[Array, "B"]  # policy steps within the current episode
    last_action: Float[Array, "B A"]
