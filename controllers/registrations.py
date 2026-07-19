"""Registry factories for the task-space controllers.

Kept separate from diff_ik.py/osc.py (unlike joint_space.py's inline
factories) only because both controllers share a single config-block name
convention worth keeping in one place; behavior is identical to Phase 2's
pattern otherwise.
"""

from __future__ import annotations

from configs.control import ControlConfig
from controllers.base import require_block
from controllers.diff_ik import DifferentialIKController
from controllers.osc import OperationalSpaceController
from controllers.registry import register_controller
from robots.robot import Robot


@register_controller("diff_ik")
def _make_diff_ik(cfg: ControlConfig, robot: Robot, ctrl_dt: float):
    return DifferentialIKController(require_block(cfg.diff_ik, "diff_ik", cfg.type), robot, ctrl_dt)


@register_controller("osc")
def _make_osc(cfg: ControlConfig, robot: Robot, ctrl_dt: float):
    return OperationalSpaceController(require_block(cfg.osc, "osc", cfg.type), robot, ctrl_dt)
