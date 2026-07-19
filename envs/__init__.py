"""Task environments and the functional Env core. Importing this package
populates the task registry."""

from envs import loco_manipulation as _loco_manipulation  # noqa: F401
from envs import locomotion as _locomotion  # noqa: F401
from envs import manipulation as _manipulation  # noqa: F401
from envs.env import Env
from envs.registry import make_task, register_task, registered_tasks

__all__ = ["Env", "make_task", "register_task", "registered_tasks"]
