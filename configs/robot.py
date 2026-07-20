"""Robot configuration: THE canonical joint ordering lives here.

The ``joint_names`` tuple is the single source of truth for joint order.
Nothing may rely on model-file declaration order or name sorting; all
indexing goes through the named accessors on ``robots.robot.Robot``.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class RobotConfig:
    """Static robot description consumed by ``Robot.build``.

    Attributes:
        name: Short robot identifier, e.g. ``"g1"``.
        mjcf_path: Path to the scene MJCF. The ONLY mjcf path in the config
            tree; ``sim.loading.load_model`` is the single compile site.
        joint_names: Canonical order over actuated 1-DoF (hinge/slide)
            joints. The free-joint root is NOT in this list.
        root_joint: Name of the free joint; ``""`` for a fixed base.
        extra_joint_names: Joints in the scene MJCF that belong to a
            non-robot object (e.g. a graspable box's free joint), not the
            robot itself. Excluded from canonical ordering, actuator
            mapping, and default_pose -- declared here purely so
            ``Robot.build``'s "every model joint is accounted for" check
            doesn't reject them as an omitted robot joint. A ``Task`` reads/
            writes these directly via ``mj_model`` joint addresses.
        default_pose: MJCF keyframe name, or a per-joint-name mapping of
            positions (radians / meters). A keyframe only overwrites the
            robot's own qpos entries (canonical joints + root, if any);
            any ``extra_joint_names`` keep their MJCF body-default (qpos0)
            pose, never the keyframe's value for that slot.
        torque_limits: Per-joint-name override, required for any actuator
            whose MJCF lacks ``forcerange`` (build refuses to guess).
        velocity_limits: Per-joint-name velocity limits (rad/s); joints not
            listed default to +inf.
        contact_sensors: MJCF touch/force sensor names (feet, palms, torso,
            fingertips). Sensors are the ONLY task-facing contact channel.
        ee_sites: Sites task-space controllers may target.
        contact_force_threshold: Force norm (N) above which a contact sensor
            reads as "in contact" for ``Robot.contact_flags``.
    """

    name: str
    mjcf_path: str
    joint_names: tuple[str, ...]
    root_joint: str = ""
    extra_joint_names: tuple[str, ...] = ()
    default_pose: str | dict[str, float] = field(default_factory=dict)
    torque_limits: dict[str, float] | None = None
    velocity_limits: dict[str, float] | None = None
    contact_sensors: tuple[str, ...] = ()
    ee_sites: tuple[str, ...] = ()
    contact_force_threshold: float = 1.0
