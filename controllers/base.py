"""Controller protocol and shared pytrees.

Contract (DESIGN.md §5.1):
- Controllers are pure. The ONLY state is the explicit ControllerState
  pytree returned by ``reset`` and threaded through ``compute_torques``
  (anything on ``self`` is a trace-time constant and must be static config).
- ``command_from_action`` performs ALL scaling from normalized [-1, 1]
  actions to physical units, using config values only. Called once per
  policy step on pre-step data; the Command is held for the policy step.
- ``compute_torques`` is called once per controller update on fresh
  post-physics data and returns ``tau`` in ACTUATOR order (mapped via
  ``robot.to_actuator_order`` as the last step), clamped to
  ``robot.torque_limit``. The torque is held for ``ctrl_decimation``
  physics steps by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
from mujoco import mjx

from robots.robot import Robot
from sim.types import SimData


@dataclass(frozen=True)
class ActionTerm:
    """Named slice of the action vector; sizes over all terms sum to A."""

    name: str
    size: int


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class JointCommand:
    """Joint-space command in canonical joint order.

    ``target`` is rad (position), rad/s (velocity), or N*m (torque)
    depending on the controller that produced it.
    """

    target: Float[Array, "B nj"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class EffectorCommand:
    """Task-space command; K = number of configured effector tasks, in
    declared config order (not priority order).

    Position-only tasks carry an identity quat in ``quat`` (statically
    ignored per config mode); orientation-only tasks carry the current
    position in ``pos``. World frame throughout.
    """

    pos: Float[Array, "B K 3"]
    quat: Float[Array, "B K 4"]  # (w, x, y, z)


@runtime_checkable
class Controller(Protocol):
    """See module docstring for the full contract."""

    @property
    def action_size(self) -> int: ...

    @property
    def action_terms(self) -> tuple[ActionTerm, ...]: ...

    def reset(
        self,
        robot: Robot,
        model: mjx.Model,
        data: SimData,
        gain_scale: Float[Array, "B nj"],
    ) -> Any:
        """Fresh ControllerState. ``gain_scale`` is the per-env domain-
        randomization gain multiplier (ones when DR is off); effective gains
        live in the state so per-env auto-reset and DR compose."""
        ...

    def command_from_action(
        self,
        action: Float[Array, "B A"],
        robot: Robot,
        model: mjx.Model,
        data: SimData,
    ) -> Any: ...

    def compute_torques(
        self,
        robot: Robot,
        model: mjx.Model,
        data: SimData,
        command: Any,
        ctrl_state: Any,
    ) -> tuple[Float[Array, "B nu"], Any]: ...


def broadcast_param(
    value: tuple[float, ...] | float, n: int, name: str
) -> jax.Array:
    """Config scalar-or-tuple -> (n,) float32 device constant."""
    if isinstance(value, (int, float)):
        return jnp.full((n,), float(value), jnp.float32)
    if len(value) != n:
        raise ValueError(f"{name}: expected {n} values, got {len(value)}")
    return jnp.asarray(value, jnp.float32)


def finalize_torques(robot: Robot, tau_canonical: Float[Array, "B nj"]) -> Float[Array, "B nu"]:
    """Canonical-order joint torques -> clamped actuator-order tau.

    The single sanctioned exit path for every controller (joint-ordering
    non-negotiable: actuator order may be any permutation of canonical)."""
    tau = robot.to_actuator_order(tau_canonical)
    return jnp.clip(tau, -robot.torque_limit, robot.torque_limit)


def require_block(block, name: str, cfg_type: str):
    """Hard error if a controller's mode-specific config block is missing."""
    if block is None:
        raise ValueError(f"control.type='{cfg_type}' requires the '{name}' config block")
    return block
