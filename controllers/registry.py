"""Controller registry: a config string selects the control mode.

Envs touch only the ``Controller`` protocol; no task file ever names a
controller class — that is what makes mode switching config-only.
"""

from __future__ import annotations

import warnings
from typing import Callable

from configs.control import ControlConfig
from controllers.base import Controller
from robots.robot import Robot

ControllerFactory = Callable[[ControlConfig, Robot, float], Controller]

_REGISTRY: dict[str, ControllerFactory] = {}

_JOINT_SPACE_TYPES = frozenset({"joint_position", "joint_velocity", "joint_torque"})


def register_controller(name: str) -> Callable[[ControllerFactory], ControllerFactory]:
    """Decorator registering a factory under a config key. Import-time
    duplicate registration is a hard error."""

    def deco(factory: ControllerFactory) -> ControllerFactory:
        if name in _REGISTRY:
            raise ValueError(f"controller '{name}' already registered")
        _REGISTRY[name] = factory
        return factory

    return deco


def registered_controllers() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def make_controller(cfg: ControlConfig, robot: Robot, physics_dt: float) -> Controller:
    """Build the controller selected by ``cfg.type``.

    ``ctrl_dt = physics_dt * ctrl_decimation`` is passed to the factory —
    integrators and filters must use the controller rate, never the policy
    or physics rate by accident (three-rate rule).
    """
    if cfg.type not in _REGISTRY:
        raise KeyError(
            f"unknown controller type '{cfg.type}'; registered: {registered_controllers()}"
        )
    if cfg.ctrl_decimation < 1:
        raise ValueError(f"ctrl_decimation must be >= 1, got {cfg.ctrl_decimation}")
    if cfg.type in _JOINT_SPACE_TYPES and cfg.ctrl_decimation > 1:
        warnings.warn(
            f"{cfg.type} with ctrl_decimation={cfg.ctrl_decimation}: holding "
            "stiff PD torque across physics steps causes limit-cycle chatter "
            "that looks like a physics bug; joint-space modes should run at "
            "physics rate (ctrl_decimation=1).",
            UserWarning,
            stacklevel=2,
        )
    ctrl_dt = physics_dt * cfg.ctrl_decimation
    return _REGISTRY[cfg.type](cfg, robot, ctrl_dt)
