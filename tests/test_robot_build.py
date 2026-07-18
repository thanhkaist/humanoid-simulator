"""Robot.build validation: every canonical-ordering violation is a loud,
host-side RobotBuildError — never a warning, never garbage at step time."""

from __future__ import annotations

import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from configs.robot import RobotConfig
from robots.robot import Robot, RobotBuildError


def _pendulum_xml(
    joint_order: tuple[str, ...],
    actuator_order: tuple[str, ...],
    forcerange: str | tuple[str, ...] | None = "-10 10",
    ball_joint: str | None = None,
    gravity: str = "0 0 -9.81",
) -> str:
    """N independent pendulums hanging from the world — sibling bodies, so
    declaration order is freely permutable without changing the physics.

    ``forcerange``: one string applied to every actuator, or a tuple aligned
    with ``actuator_order`` giving each actuator a DISTINCT limit — needed to
    test actuator-order permutation math (a uniform limit can't distinguish
    "correct gather" from "any gather").
    """
    bodies = []
    for i, j in enumerate(joint_order):
        jtype = "ball" if j == ball_joint else "hinge"
        rng = "" if j == ball_joint else 'range="-1.5 1.5"'
        bodies.append(
            f'<body name="b_{j}" pos="{i} 0 1">'
            f'<joint name="{j}" type="{jtype}" axis="0 1 0" {rng}/>'
            f'<geom type="capsule" size="0.02" fromto="0 0 0 0 0 -0.3" mass="1"/>'
            f"</body>"
        )
    frs = forcerange if isinstance(forcerange, tuple) else [forcerange] * len(actuator_order)
    actuators = [
        f'<motor name="m_{j}" joint="{j}" gear="1"' + (f' forcerange="{fr}"' if fr else "") + "/>"
        for j, fr in zip(actuator_order, frs)
    ]
    # compiler angle="radian" is load-bearing: MJCF defaults to DEGREES, which
    # silently turns range="-1.5 1.5" into +/-1.5 degrees (0.026 rad) — the
    # exact units bug class CLAUDE.md's SI/radians rule exists to prevent.
    return (
        '<mujoco><compiler angle="radian"/>'
        f'<option timestep="0.002" gravity="{gravity}"/>'
        f"<worldbody>{''.join(bodies)}</worldbody>"
        f"<actuator>{''.join(actuators)}</actuator></mujoco>"
    )


CANONICAL = ("j_a", "j_b", "j_c")


def _cfg(joint_names=CANONICAL, **kw) -> RobotConfig:
    return RobotConfig(name="test", mjcf_path="<inline>", joint_names=joint_names, **kw)


def _model(xml: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(xml)


def test_build_happy_path_with_permuted_orders() -> None:
    # Model declares joints (j_b, j_c, j_a) and actuators (j_c, j_a, j_b):
    # canonical config order must win everywhere.
    m = _model(_pendulum_xml(("j_b", "j_c", "j_a"), ("j_c", "j_a", "j_b")))
    robot = Robot.build(_cfg(), m)

    assert robot.nj == robot.nu == 3
    for k, name in enumerate(CANONICAL):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert int(robot.q_adr[k]) == m.jnt_qposadr[jid]
        assert int(robot.v_adr[k]) == m.jnt_dofadr[jid]

    # to_actuator_order: actuator i drives joint act_adr[i].
    canonical_vec = jnp.arange(3, dtype=jnp.float32)[None]  # values = canonical index
    act_vec = robot.to_actuator_order(canonical_vec)[0]
    for i in range(3):
        jid = int(m.actuator_trnid[i, 0])
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        assert int(act_vec[i]) == CANONICAL.index(jname)

    # Round trip: joint_to_act inverts act_adr.
    assert np.array_equal(
        np.asarray(robot.act_adr)[np.asarray(robot.joint_to_act)], np.arange(3)
    )
    assert np.allclose(np.asarray(robot.torque_limit), 10.0)


def test_missing_joint_name_is_error() -> None:
    m = _model(_pendulum_xml(CANONICAL, CANONICAL))
    with pytest.raises(RobotBuildError, match="j_zz"):
        Robot.build(_cfg(joint_names=("j_a", "j_b", "j_zz")), m)


def test_duplicate_joint_name_is_error() -> None:
    m = _model(_pendulum_xml(CANONICAL, CANONICAL))
    with pytest.raises(RobotBuildError, match="duplicate"):
        Robot.build(_cfg(joint_names=("j_a", "j_a", "j_b")), m)


def test_uncovered_model_joint_is_error() -> None:
    m = _model(_pendulum_xml(CANONICAL, CANONICAL))
    with pytest.raises(RobotBuildError, match="neither root nor canonical"):
        Robot.build(_cfg(joint_names=("j_a", "j_b")), m)


def test_unactuated_canonical_joint_is_error() -> None:
    m = _model(_pendulum_xml(CANONICAL, ("j_a", "j_b")))  # j_c has no motor
    with pytest.raises(RobotBuildError, match="j_c"):
        Robot.build(_cfg(), m)


def test_ball_joint_is_rejected() -> None:
    m = _model(_pendulum_xml(CANONICAL, ("j_a", "j_b"), ball_joint="j_c"))
    with pytest.raises(RobotBuildError, match="hinge/slide"):
        Robot.build(_cfg(), m)


def test_missing_torque_limit_is_error_and_override_fixes_it() -> None:
    xml = _pendulum_xml(CANONICAL, CANONICAL, forcerange=None)
    with pytest.raises(RobotBuildError, match="torque limit"):
        Robot.build(_cfg(), _model(xml))
    robot = Robot.build(
        _cfg(torque_limits={n: 7.0 for n in CANONICAL}), _model(xml)
    )
    assert np.allclose(np.asarray(robot.torque_limit), 7.0)
