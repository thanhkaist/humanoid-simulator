"""Batched physics backend (MJX: impl='warp' primary, impl='jax' reference)."""

from sim._warp_compat import install as _install_warp_compat

_install_warp_compat()  # must precede any mujoco.mjx import (see module docs)

from sim.loading import load_model
from sim.mjx_sim import MjxSim
from sim.types import SimData

__all__ = ["MjxSim", "SimData", "load_model"]
