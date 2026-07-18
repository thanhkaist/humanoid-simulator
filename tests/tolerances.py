"""All test thresholds live here — tests never inline tolerance literals."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tolerances:
    # Joint-limit checks are two-regime because MuJoCo limits are soft
    # (solref/solimp): impacts during a passive collapse legally overshoot
    # by a few degrees, while gross violations (wrong indexing, ignored
    # limits) are radian-scale. At rest the penetration must be tiny.
    joint_limit_transient_slack: float = 0.15  # rad, anywhere in the rollout
    joint_limit_settled_slack: float = 2e-2    # rad, over the settle window
    settle_window_steps: int = 100             # last N physics steps
    # rad: max |joint angle| perturbation applied to initial poses in tests.
    init_joint_noise: float = 5e-2
    # rad: named-space trajectory agreement across permuted MJCF declaration
    # orders. Bitwise is unattainable — MJX runs global reductions over dofs
    # (CRB, constraint assembly), so dof reordering changes f32 rounding;
    # measured divergence is ~6e-8 over 100 steps. A real ordering bug is
    # radian-scale.
    permutation_traj_atol: float = 1e-6


@dataclass(frozen=True)
class CITestConfig:
    """Shared env shape for the CPU reference suite — one config, one XLA
    compile, reused by every test that can."""

    batch_size: int = 4
    physics_dt: float = 0.004
    passive_steps: int = 2000       # 8 s simulated
    determinism_steps: int = 200
