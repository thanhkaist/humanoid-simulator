"""Controllers. Importing this package populates the registry."""

from controllers import joint_space as _joint_space  # noqa: F401  (registers)
from controllers import registrations as _registrations  # noqa: F401  (registers diff_ik, osc)
from controllers.base import ActionTerm, Controller, EffectorCommand, JointCommand
from controllers.registry import make_controller, register_controller, registered_controllers

__all__ = [
    "ActionTerm",
    "Controller",
    "EffectorCommand",
    "JointCommand",
    "make_controller",
    "register_controller",
    "registered_controllers",
]
