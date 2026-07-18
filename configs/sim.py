"""Simulation backend configuration.

Physics options set here always win over the MJCF ``<option>`` element so
solver settings are never split across two files (see DECISIONS.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SimConfig:
    """Backend configuration for the batched MJX simulation.

    ``impl='warp'`` (MuJoCo-Warp) is the primary backend for GPU training and
    the contact-heavy test suite; ``impl='jax'`` is the CPU-capable
    correctness/determinism reference.
    """

    physics_dt: float
    impl: Literal["warp", "jax"] = "warp"
    solver: Literal["newton", "cg"] = "newton"
    iterations: int = 4
    ls_iterations: int = 8
    jacobian: Literal["dense", "sparse", "auto"] = "dense"

    # --- warp-impl allocation & CUDA-graph capture (ignored by impl='jax') ---
    # Max contacts TOTAL across all B worlds -- scale by batch size.
    naconmax: int | None = None
    # Max constraint rows PER world.
    njmax: int | None = None
    # 'warp' is fastest steady-state but XLA buffer-pointer changes force CUDA
    # graph recaptures; 'warp_staged' uses staging buffers and is immune to
    # pointer churn (the fallback if EnvState donation causes recaptures).
    graph_mode: Literal["warp", "warp_staged"] = "warp"

    # Static trace-time flag: gates jax.debug.* diagnostics in traced code.
    debug_checks: bool = False
