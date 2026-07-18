"""Phase-2: joint-space controllers.

Step response, torque-limit saturation, anti-windup, action scaling,
config-only mode switching, and the G1 smoke — all on impl='jax' CPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import controllers  # populates the registry; tests never import controller classes
from configs.control import (
    ControlConfig,
    JointPositionCfg,
    JointTorqueCfg,
    JointVelocityCfg,
)
from configs.g1 import g1_control_config
from configs.robot import RobotConfig
from configs.sim import SimConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim
from tests.test_robot_build import _pendulum_xml

B = 4
CANONICAL = ("j_a", "j_b", "j_c")
PENDULUM_LIMIT = 10.0  # matches _pendulum_xml forcerange


def _pendulum_control_config(type: str, **overrides) -> ControlConfig:
    kw = dict(
        type=type,
        ctrl_decimation=1,
        joint_position=JointPositionCfg(kp=25.0, kd=2.0, action_scale=1.0),
        joint_velocity=JointVelocityCfg(kp=20.0, ki=10.0, action_scale=1.0, int_limit=0.5),
        joint_torque=JointTorqueCfg(scale_mode="fraction_of_limit", action_scale=0.25),
    )
    kw.update(overrides)
    return ControlConfig(**kw)


def _build_pendulum(tmp_path_factory, tag: str, gravity: str, forcerange="-10 10"):
    # Actuators deliberately permuted vs joints and vs canonical order so the
    # actuator-order tau contract is exercised by every test here.
    xml = _pendulum_xml(
        ("j_b", "j_c", "j_a"), ("j_c", "j_a", "j_b"), forcerange=forcerange, gravity=gravity
    )
    path = tmp_path_factory.mktemp("ctrl") / f"pendulum_{tag}.xml"
    path.write_text(xml)
    robot_cfg = RobotConfig(name=f"pend_{tag}", mjcf_path=str(path), joint_names=CANONICAL)
    sim_cfg = SimConfig(physics_dt=0.002, impl="jax")
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim


@pytest.fixture(scope="module")
def pend_zerog(tmp_path_factory):
    return _build_pendulum(tmp_path_factory, "zerog", gravity="0 0 0")


@pytest.fixture(scope="module")
def pend_grav(tmp_path_factory):
    return _build_pendulum(tmp_path_factory, "grav", gravity="0 0 -9.81")


@pytest.fixture(scope="module")
def pend_distinct_limits(tmp_path_factory):
    """Actuators (declared as j_c, j_a, j_b) get DISTINCT limits 5/7/9 N*m —
    a uniform limit can't catch a flipped actuator<->canonical permutation."""
    return _build_pendulum(
        tmp_path_factory, "distinct", gravity="0 0 0", forcerange=("-5 5", "-7 7", "-9 9")
    )


def _ones_gain(robot) -> jax.Array:
    return jnp.ones((B, robot.nj), jnp.float32)


def _ctrl_rollout(robot, sim, controller, action, n_ctrl: int, ctrl_decimation: int = 1):
    """command once -> scan [compute_torques -> held-tau physics scan].
    Returns (final data, final state, taus (n_ctrl, B, nu), joint_pos traj)."""
    data = sim.make_data(B)
    cs = controller.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    command = controller.command_from_action(action, robot, sim.nominal_model, data)

    @jax.jit
    def roll(data, cs):
        def outer(carry, _):
            d, s = carry
            tau, s = controller.compute_torques(robot, sim.nominal_model, d, command, s)
            def inner(dd, _):
                return sim.step(sim.nominal_model, dd, tau), None
            d, _ = jax.lax.scan(inner, d, None, length=ctrl_decimation)
            return (d, s), (tau, robot.joint_pos(d))
        (d, s), (taus, qs) = jax.lax.scan(outer, (data, cs), None, length=n_ctrl)
        return d, s, taus, qs

    return roll(data, cs)


# -------------------------------------------------------------------- tests


def test_pd_step_response(pend_zerog) -> None:
    """Zero-g so plain PD (no feedforward) must converge exactly; different
    target per batch row catches broadcasting bugs."""
    robot, sim = pend_zerog
    ctrl = controllers.make_controller(
        _pendulum_control_config("joint_position"), robot, physics_dt=sim.physics_dt
    )
    action = jnp.array(
        [[0.5, -0.3, 0.8], [-0.9, 0.2, -0.1], [0.0, 1.0, -1.0], [0.3, 0.3, 0.3]],
        jnp.float32,
    )
    data, _, taus, _ = _ctrl_rollout(robot, sim, ctrl, action, n_ctrl=400)
    # relative_default with default pose 0 and scale 1.0: q_des == action.
    err = np.abs(np.asarray(robot.joint_pos(data)) - np.asarray(action))
    assert err.max() < 2e-2, f"PD settle error {err.max():.4f} rad"
    assert np.isfinite(np.asarray(taus)).all()


def test_torque_limits_respected_and_saturated(pend_grav) -> None:
    """Stiff gains + big step: tau must clamp AT the limit, never beyond.
    The clamp is ours (finalize_torques), so the assert is exact."""
    robot, sim = pend_grav
    cfg = _pendulum_control_config(
        "joint_position", joint_position=JointPositionCfg(kp=500.0, kd=2.0, action_scale=1.0)
    )
    ctrl = controllers.make_controller(cfg, robot, physics_dt=sim.physics_dt)
    action = jnp.full((B, 3), 1.0, jnp.float32)
    _, _, taus, _ = _ctrl_rollout(robot, sim, ctrl, action, n_ctrl=100)
    taus = np.asarray(taus)
    assert (np.abs(taus) <= PENDULUM_LIMIT + 1e-5).all()
    assert (np.abs(taus) >= PENDULUM_LIMIT - 1e-4).any(), "saturation never exercised"


def test_velocity_controller_tracks(pend_zerog) -> None:
    robot, sim = pend_zerog
    ctrl = controllers.make_controller(
        _pendulum_control_config("joint_velocity"), robot, physics_dt=sim.physics_dt
    )
    action = jnp.full((B, 3), 0.5, jnp.float32)  # v_des = 0.5 rad/s (scale 1.0)
    data, _, _, _ = _ctrl_rollout(robot, sim, ctrl, action, n_ctrl=200)
    qd = np.asarray(robot.joint_vel(data))
    assert np.abs(qd - 0.5).max() < 0.05, f"velocity tracking error {np.abs(qd - 0.5).max():.3f}"


def test_velocity_antiwindup_clamps_exactly(pend_zerog) -> None:
    """Pure-function check: an unreachable velocity command must saturate the
    integral at int_limit exactly — and the returned state is the ONLY thing
    that changed (controller purity)."""
    robot, sim = pend_zerog
    cfg = _pendulum_control_config("joint_velocity")
    ctrl = controllers.make_controller(cfg, robot, physics_dt=sim.physics_dt)
    data = sim.make_data(B)  # qvel = 0, never stepped
    cs = ctrl.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    command = controllers.JointCommand(target=jnp.full((B, 3), 100.0, jnp.float32))
    for _ in range(60):
        tau, cs = ctrl.compute_torques(robot, sim.nominal_model, data, command, cs)
    int_limit = cfg.joint_velocity.int_limit
    assert np.allclose(np.asarray(cs.err_int), int_limit), "integral must clamp at int_limit"
    assert np.isfinite(np.asarray(tau)).all()


def test_torque_passthrough_actuator_order(pend_zerog) -> None:
    """fraction_of_limit: tau[i] = a[act_adr[i]] * scale * limit, in ACTUATOR
    order — exercises the to_actuator_order contract end to end."""
    robot, sim = pend_zerog
    ctrl = controllers.make_controller(
        _pendulum_control_config("joint_torque"), robot, physics_dt=sim.physics_dt
    )
    data = sim.make_data(B)
    cs = ctrl.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    action = jnp.array(
        [[0.1, -0.2, 0.3], [1.0, -1.0, 0.5], [0.0, 0.0, -0.4], [0.7, 0.6, -0.9]],
        jnp.float32,
    )
    command = ctrl.command_from_action(action, robot, sim.nominal_model, data)
    tau, _ = ctrl.compute_torques(robot, sim.nominal_model, data, command, cs)
    act_adr = np.asarray(robot.act_adr)
    expected = np.asarray(action)[:, act_adr] * 0.25 * PENDULUM_LIMIT
    assert np.allclose(np.asarray(tau), expected, atol=1e-6)


def test_torque_permutation_direction_with_distinct_limits(pend_distinct_limits) -> None:
    """Same as above but with a NON-uniform per-actuator limit (5/7/9 N*m):
    a uniform limit can't distinguish a correct actuator<->canonical
    permutation from an accidentally flipped one (act_adr vs joint_to_act)."""
    robot, sim = pend_distinct_limits
    limits = np.asarray(robot.torque_limit)
    assert len(set(limits.tolist())) == 3, "fixture must give each actuator a distinct limit"

    ctrl = controllers.make_controller(
        _pendulum_control_config("joint_torque"), robot, physics_dt=sim.physics_dt
    )
    data = sim.make_data(B)
    cs = ctrl.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    action = jnp.ones((B, 3), jnp.float32)  # saturate every joint toward its OWN limit
    command = ctrl.command_from_action(action, robot, sim.nominal_model, data)
    tau, _ = ctrl.compute_torques(robot, sim.nominal_model, data, command, cs)
    # tau is in actuator order; each actuator's torque must equal ITS OWN limit
    # scaled by the fraction — proves the canonical<->actuator round trip.
    expected = np.broadcast_to(0.25 * limits, (B, 3))
    assert np.allclose(np.asarray(tau), expected, atol=1e-6)


def test_torque_controller_honors_gain_scale(pend_zerog) -> None:
    """gain_scale (DESIGN.md §7 actuator_gain DR) must reach tau in torque
    mode too, not just position/velocity — the DR hook is uniform across
    control modes."""
    robot, sim = pend_zerog
    ctrl = controllers.make_controller(
        _pendulum_control_config("joint_torque"), robot, physics_dt=sim.physics_dt
    )
    data = sim.make_data(B)
    gain_scale = jnp.array([[1.0, 1.0, 1.0]] * 3 + [[0.5, 2.0, 0.0]], jnp.float32)
    cs = ctrl.reset(robot, sim.nominal_model, data, gain_scale)
    action = jnp.ones((B, 3), jnp.float32)
    command = ctrl.command_from_action(action, robot, sim.nominal_model, data)
    tau_scaled, _ = ctrl.compute_torques(robot, sim.nominal_model, data, command, cs)
    ones_cs = ctrl.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    tau_unscaled, _ = ctrl.compute_torques(robot, sim.nominal_model, data, command, ones_cs)
    act_adr = np.asarray(robot.act_adr)
    expected = np.asarray(tau_unscaled) * np.asarray(gain_scale)[:, act_adr]
    assert np.allclose(np.asarray(tau_scaled), expected, atol=1e-6)


def test_control_mode_config_switch(pend_zerog) -> None:
    """Only the config string changes; no controller class is named."""
    robot, sim = pend_zerog
    action = jnp.zeros((B, 3), jnp.float32)
    for mode in ("joint_position", "joint_velocity", "joint_torque"):
        ctrl = controllers.make_controller(
            _pendulum_control_config(mode), robot, physics_dt=sim.physics_dt
        )
        assert ctrl.action_size == 3
        assert sum(t.size for t in ctrl.action_terms) == 3
        data, _, taus, _ = _ctrl_rollout(robot, sim, ctrl, action, n_ctrl=5)
        assert np.isfinite(np.asarray(data.qpos)).all()
        assert np.isfinite(np.asarray(taus)).all()
    with pytest.raises(KeyError, match="joint_position"):
        controllers.make_controller(
            _pendulum_control_config("hydraulic"), robot, physics_dt=sim.physics_dt
        )


def test_joint_space_decimation_warns(pend_zerog) -> None:
    robot, sim = pend_zerog
    with pytest.warns(UserWarning, match="ctrl_decimation"):
        controllers.make_controller(
            _pendulum_control_config("joint_position", ctrl_decimation=2),
            robot,
            physics_dt=sim.physics_dt,
        )


@pytest.mark.parametrize("bad_cutoff", [0.0, -1.0, -0.001])
def test_filter_cutoff_hz_rejects_non_positive(pend_zerog, bad_cutoff: float) -> None:
    """0.0 would freeze the target forever; negative diverges. Both must be a
    hard construction-time error, not a silent dead/exploding controller."""
    robot, sim = pend_zerog
    cfg = _pendulum_control_config(
        "joint_position",
        joint_position=JointPositionCfg(
            kp=25.0, kd=2.0, action_scale=1.0, filter_cutoff_hz=bad_cutoff
        ),
    )
    with pytest.raises(ValueError, match="filter_cutoff_hz"):
        controllers.make_controller(cfg, robot, physics_dt=sim.physics_dt)


def test_reset_applies_gain_scale(pend_zerog) -> None:
    """The DR hook: effective gains = config gains * per-env multiplier."""
    robot, sim = pend_zerog
    cfg = _pendulum_control_config("joint_position")
    ctrl = controllers.make_controller(cfg, robot, physics_dt=sim.physics_dt)
    data = sim.make_data(B)
    cs = ctrl.reset(robot, sim.nominal_model, data, 2.0 * _ones_gain(robot))
    assert np.allclose(np.asarray(cs.kp_eff), 2.0 * cfg.joint_position.kp)
    assert np.allclose(np.asarray(cs.kd_eff), 2.0 * cfg.joint_position.kd)


def test_target_filter_first_step(pend_zerog) -> None:
    robot, sim = pend_zerog
    fc, dt = 1.0, sim.physics_dt
    cfg = _pendulum_control_config(
        "joint_position",
        joint_position=JointPositionCfg(kp=25.0, kd=2.0, action_scale=1.0, filter_cutoff_hz=fc),
    )
    ctrl = controllers.make_controller(cfg, robot, physics_dt=dt)
    data = sim.make_data(B)  # q = 0
    cs = ctrl.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    command = ctrl.command_from_action(
        jnp.ones((B, 3), jnp.float32), robot, sim.nominal_model, data
    )
    _, cs = ctrl.compute_torques(robot, sim.nominal_model, data, command, cs)
    coef = 1.0 - np.exp(-2.0 * np.pi * fc * dt)
    assert np.allclose(np.asarray(cs.q_target_filt), coef * 1.0, rtol=1e-5)


def test_g1_joint_position_smoke(g1) -> None:
    """Zero action = hold the default (home) pose under the ported Menagerie
    gains; finite state, torques within Unitree limits."""
    robot, sim = g1
    ctrl = controllers.make_controller(g1_control_config(), robot, physics_dt=sim.physics_dt)
    data = sim.init_data(B, keyframe="home")
    cs = ctrl.reset(robot, sim.nominal_model, data, _ones_gain(robot))
    action = jnp.zeros((B, ctrl.action_size), jnp.float32)
    command = ctrl.command_from_action(action, robot, sim.nominal_model, data)

    @jax.jit
    def roll(data, cs):
        def step(carry, _):
            d, s = carry
            tau, s = ctrl.compute_torques(robot, sim.nominal_model, d, command, s)
            return (sim.step(sim.nominal_model, d, tau), s), tau
        (d, s), taus = jax.lax.scan(step, (data, cs), None, length=25)
        return d, taus

    data, taus = roll(data, cs)
    assert np.isfinite(np.asarray(data.qpos)).all()
    limit = np.asarray(robot.torque_limit)
    assert (np.abs(np.asarray(taus)) <= limit + 1e-4).all()
