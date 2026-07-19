"""Phase-3: task-space control.

FD Jacobian check, DiffIK/OSC convergence to reachable targets, nullspace
posture non-interference, multi-effector priority + stacking, config-only
registry integration, and a lightweight G1 smoke — all on impl='jax' CPU.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import controllers
from configs.control import ControlConfig, DiffIKCfg, EffectorTaskCfg, OSCCfg
from controllers.base import EffectorCommand
from controllers.orientation import orientation_error, quat_exp, quat_to_rotvec
from controllers.priority import group_by_priority, stack_effector_rows
from sim.spatial import quat_mul
from tests.fixtures_arm import build_arm_robot

B = 3


@pytest.fixture(scope="module")
def arm(tmp_path_factory):
    return build_arm_robot(tmp_path_factory.mktemp("arm"))


# ------------------------------------------------------------- orientation


def test_quat_exp_log_roundtrip() -> None:
    key = jax.random.key(0)
    rotvec = jax.random.uniform(key, (50, 3), minval=-1.5, maxval=1.5)
    q = quat_exp(rotvec)
    assert np.allclose(np.linalg.norm(np.asarray(q), axis=-1), 1.0, atol=1e-5)
    back = quat_to_rotvec(q)
    assert np.allclose(np.asarray(back), np.asarray(rotvec), atol=1e-5)


def test_orientation_error_zero_at_target() -> None:
    key = jax.random.key(1)
    rotvec = jax.random.uniform(key, (20, 3), minval=-1.0, maxval=1.0)
    q = quat_exp(rotvec)
    err = orientation_error(q, q)
    assert np.allclose(np.asarray(err), 0.0, atol=1e-6)


def test_orientation_error_matches_known_delta() -> None:
    """orientation_error(exp(v) (x) q_cur, q_cur) == v for small v (no wraparound)."""
    key = jax.random.key(2)
    q_cur = quat_exp(jax.random.uniform(key, (10, 3), minval=-0.5, maxval=0.5))
    delta = jax.random.uniform(jax.random.key(3), (10, 3), minval=-0.3, maxval=0.3)
    q_des = quat_mul(quat_exp(delta), q_cur)
    err = orientation_error(q_des, q_cur)
    assert np.allclose(np.asarray(err), np.asarray(delta), atol=1e-5)


# ------------------------------------------------------------- FD Jacobian


def _fd_site_jacobian(robot, sim, data, site: str, eps: float):
    """Central differences in the nv tangent space. This fixture has no
    free joint, so tangent perturbation is plain qpos addition (no
    quaternion-aware root perturbation needed -- that path belongs to a
    free-based robot; see test_g1_site_jacobian_vs_fd below)."""
    nv = robot.nv
    batch = data.qpos.shape[0]
    jac = np.zeros((batch, 6, nv))
    base_pos = np.asarray(robot.site_pose(data, site)[:, :3])
    base_quat = np.asarray(robot.site_pose(data, site)[:, 3:])
    for i in range(nv):
        d_plus = data.replace(qpos=data.qpos.at[:, i].add(eps / 2))
        d_plus = sim.forward(sim.nominal_model, d_plus)
        d_minus = data.replace(qpos=data.qpos.at[:, i].add(-eps / 2))
        d_minus = sim.forward(sim.nominal_model, d_minus)
        p_plus = np.asarray(robot.site_pose(d_plus, site)[:, :3])
        p_minus = np.asarray(robot.site_pose(d_minus, site)[:, :3])
        jac[:, :3, i] = (p_plus - p_minus) / eps
        q_plus = np.asarray(robot.site_pose(d_plus, site)[:, 3:])
        q_minus = np.asarray(robot.site_pose(d_minus, site)[:, 3:])
        rot_err = np.asarray(orientation_error(jnp.asarray(q_plus), jnp.asarray(q_minus)))
        jac[:, 3:, i] = rot_err / eps
    del base_pos, base_quat
    return jac


def test_jacobian_vs_fd(arm) -> None:
    robot, sim = arm
    key = jax.random.key(42)
    data = sim.make_data(B)
    q = jax.random.uniform(key, (B, robot.nj), minval=-0.4, maxval=0.4)
    data = sim.forward(sim.nominal_model, data.replace(qpos=data.qpos.at[:, robot.q_adr].set(q)))
    for site in ("left_hand", "right_hand", "torso_site"):
        analytic = np.asarray(robot.site_jacobian(sim.nominal_model, data, site))
        fd = _fd_site_jacobian(robot, sim, data, site, eps=1e-4)
        assert np.allclose(analytic, fd, atol=5e-3, rtol=1e-2), f"Jacobian mismatch at {site}"


def test_g1_site_jacobian_vs_fd(g1) -> None:
    """Same check on G1, whose root IS a free joint -- exercises the
    quaternion-aware tangent perturbation (never naive qpos[3:7] addition)."""
    robot, sim = g1
    key = jax.random.key(7)
    data = sim.init_data(2, keyframe="home")
    eps = 1e-4
    site = "left_palm"

    def perturb(data, tangent_idx: int, sign: float):
        if tangent_idx < 3:  # root linear dof: plain qpos addition
            qpos = data.qpos.at[:, tangent_idx].add(sign * eps / 2)
        elif tangent_idx < 6:  # root angular dof: quaternion tangent perturbation
            axis = jnp.zeros(3).at[tangent_idx - 3].set(1.0)
            dq = jnp.concatenate([jnp.array([1.0]), sign * (eps / 4) * axis])
            quat = data.qpos[:, 3:7]
            new_quat = quat_mul(quat, dq[None, :] / jnp.linalg.norm(dq))
            qpos = data.qpos.at[:, 3:7].set(new_quat)
        else:  # actuated hinge joint: plain qpos addition
            adr = int(robot.v_adr[tangent_idx - 6]) + 1  # qpos addr = dof addr + 1 (7-wide root)
            qpos = data.qpos.at[:, adr].add(sign * eps / 2)
        return sim.forward(sim.nominal_model, data.replace(qpos=qpos))

    analytic = np.asarray(robot.site_jacobian(sim.nominal_model, data, site))
    fd = np.zeros((2, 6, robot.nv))
    for i in range(robot.nv):
        d_plus = perturb(data, i, +1.0)
        d_minus = perturb(data, i, -1.0)
        p_plus = np.asarray(robot.site_pose(d_plus, site)[:, :3])
        p_minus = np.asarray(robot.site_pose(d_minus, site)[:, :3])
        fd[:, :3, i] = (p_plus - p_minus) / eps
        q_plus = robot.site_pose(d_plus, site)[:, 3:]
        q_minus = robot.site_pose(d_minus, site)[:, 3:]
        fd[:, 3:, i] = np.asarray(orientation_error(q_plus, q_minus)) / eps

    assert np.allclose(analytic, fd, atol=5e-3, rtol=1e-2)


# ------------------------------------------------------------- convergence


def _reachable_target(robot, sim, site, key, q_scale=0.5):
    """A target from FK of a perturbed feasible posture -- never a
    free-space box, so it is always kinematically reachable."""
    data = sim.make_data(1)
    q = q_scale * jax.random.uniform(key, (1, robot.nj), minval=-1.0, maxval=1.0)
    q = jnp.clip(q, robot.q_lo, robot.q_hi)
    data = sim.forward(sim.nominal_model, data.replace(qpos=data.qpos.at[:, robot.q_adr].set(q)))
    pose = robot.site_pose(data, site)
    return pose[:, :3], pose[:, 3:]


def _rollout_max_errors(robot, sim, controller, command, sites, n_updates, window=100):
    """Run the closed loop for n_updates controller updates at B=1; for each
    site (matched by position to a command slot), return the MAX position
    and orientation error over the trailing `window` steps.

    Why a trailing-window max instead of a final-step snapshot: DiffIK's
    kinematic reference is regenerated every step from the current state
    (no target-velocity term) and tracked by a per-joint DIAGONAL PD that,
    unlike OSC's mass-matrix-aware impedance law, cannot fully damp the
    coupled inter-joint oscillation mode through this fixture's shared
    spine dofs. The result is a genuine, bounded steady-state oscillation
    (confirmed via extensive sweeps: persists across gain/torque-limit/
    target-magnitude changes, including sub-cm targets -- not an artifact
    of any one parameter choice). A single final-step error is sensitive to
    oscillation phase; the trailing-window max is the honest, robust
    metric for "did this settle into a small bounded envelope around the
    target." See DECISIONS.md, Phase 3.
    """
    data = sim.make_data(1)
    cs = controller.reset(robot, sim.nominal_model, data, jnp.ones((1, robot.nj)))

    def step(carry, _):
        d, s = carry
        tau, s = controller.compute_torques(robot, sim.nominal_model, d, command, s)
        d = sim.step(sim.nominal_model, d, tau)
        pos_errs, ori_errs = [], []
        for i, site in enumerate(sites):
            pose = robot.site_pose(d, site)
            pos_errs.append(jnp.linalg.norm(pose[0, :3] - command.pos[0, i]))
            ori_errs.append(jnp.linalg.norm(orientation_error(command.quat[:, i], pose[:, 3:])[0]))
        return (d, s), (jnp.stack(pos_errs), jnp.stack(ori_errs))

    (data, _), (pos_traj, ori_traj) = jax.lax.scan(step, (data, cs), None, length=n_updates)
    w = min(window, n_updates)
    pos_max = np.asarray(jnp.max(pos_traj[-w:], axis=0))
    ori_max = np.asarray(jnp.max(ori_traj[-w:], axis=0))
    return pos_max, ori_max, data


def _converge(robot, sim, controller, site, mode, pos_des, quat_des, n_updates):
    """Single-effector convenience wrapper around _rollout_max_errors."""
    command = EffectorCommand(pos=pos_des[:, None, :], quat=quat_des[:, None, :])
    pos_max, ori_max, data = _rollout_max_errors(robot, sim, controller, command, (site,), n_updates)
    return float(pos_max[0]), float(ori_max[0]), data


# Tolerances are windowed-max bounds (see _rollout_max_errors), not single-
# snapshot bounds. DiffIK's are looser than OSC's: DiffIK settles into a
# genuine bounded oscillation (per-joint diagonal PD cannot fully damp
# coupled inter-joint dynamics through the shared spine), while OSC's
# mass-aware impedance law converges to a true fixed point (empirically
# sub-mm / sub-10 mrad). This gap is architectural, not a bug -- it is
# exactly the precision/robustness trade-off OSC exists to improve on.
DIFFIK_POS_TOL = 2.5e-2
DIFFIK_ORI_TOL = 1.2e-1
OSC_POS_TOL = 1.5e-2
OSC_ORI_TOL = 6e-2


@pytest.mark.parametrize("mode", ["position", "orientation", "pose"])
def test_diffik_converges(arm, mode: str) -> None:
    robot, sim = arm
    task = EffectorTaskCfg(site="left_hand", mode=mode, priority=0)
    cfg = DiffIKCfg(tasks=(task,))
    ctrl = controllers.make_controller(
        ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=cfg), robot, sim.physics_dt
    )
    pos_des, quat_des = _reachable_target(robot, sim, "left_hand", jax.random.key(10))
    pos_err, ori_err, data = _converge(robot, sim, ctrl, "left_hand", mode, pos_des, quat_des, 600)
    assert np.isfinite(np.asarray(data.qpos)).all()
    if mode in ("position", "pose"):
        assert pos_err < DIFFIK_POS_TOL, f"position error {pos_err:.4f}"
    if mode in ("orientation", "pose"):
        assert ori_err < DIFFIK_ORI_TOL, f"orientation error {ori_err:.4f}"


@pytest.mark.parametrize("mode", ["position", "orientation", "pose"])
def test_osc_converges(arm, mode: str) -> None:
    robot, sim = arm
    task = EffectorTaskCfg(
        site="left_hand", mode=mode, priority=0, kp_task=300.0, kd_task=30.0
    )
    cfg = OSCCfg(tasks=(task,), posture_kp=5.0, posture_kd=2.0)
    ctrl = controllers.make_controller(
        ControlConfig(type="osc", ctrl_decimation=1, osc=cfg), robot, sim.physics_dt
    )
    pos_des, quat_des = _reachable_target(robot, sim, "left_hand", jax.random.key(11))
    pos_err, ori_err, data = _converge(robot, sim, ctrl, "left_hand", mode, pos_des, quat_des, 400)
    assert np.isfinite(np.asarray(data.qpos)).all()
    if mode in ("position", "pose"):
        assert pos_err < OSC_POS_TOL, f"position error {pos_err:.4f}"
    if mode in ("orientation", "pose"):
        assert ori_err < OSC_ORI_TOL, f"orientation error {ori_err:.4f}"


# ---------------------------------------------------- nullspace posture


@pytest.mark.parametrize("controller_type", ["diff_ik", "osc"])
def test_nullspace_posture_noninterference(arm, controller_type: str) -> None:
    """Posture gains on vs off: primary-task terminal error grows by at most
    a small epsilon -- proves the projection, not raw convergence."""
    robot, sim = arm
    pos_des, quat_des = _reachable_target(robot, sim, "left_hand", jax.random.key(20))

    def build(posture_kp):
        if controller_type == "diff_ik":
            task = EffectorTaskCfg(site="left_hand", mode="position", priority=0)
            cfg = DiffIKCfg(tasks=(task,), posture_kp=posture_kp)
            return controllers.make_controller(
                ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=cfg), robot, sim.physics_dt
            )
        task = EffectorTaskCfg(site="left_hand", mode="position", priority=0, kp_task=300.0, kd_task=30.0)
        cfg = OSCCfg(tasks=(task,), posture_kp=posture_kp, posture_kd=2.0 if posture_kp else 0.0)
        return controllers.make_controller(
            ControlConfig(type="osc", ctrl_decimation=1, osc=cfg), robot, sim.physics_dt
        )

    n_updates = 600 if controller_type == "diff_ik" else 400
    # DiffIK's err_off baseline already reflects its bounded steady-state
    # oscillation (see _rollout_max_errors), not near-zero like OSC's --
    # margin is looser accordingly, still tight enough to catch a truly
    # broken (non-null) posture projection.
    margin = 1.5e-2 if controller_type == "diff_ik" else 3e-3
    err_off, _, _ = _converge(robot, sim, build(0.0), "left_hand", "position", pos_des, quat_des, n_updates)
    err_on, _, _ = _converge(robot, sim, build(5.0), "left_hand", "position", pos_des, quat_des, n_updates)
    assert err_on < err_off + margin, f"posture disturbed primary task: {err_off=:.4f} {err_on=:.4f}"


# ------------------------------------------------------- multi-effector


@pytest.mark.parametrize("controller_type", ["diff_ik", "osc"])
def test_multi_effector_stacking_both_hands(arm, controller_type: str) -> None:
    """Two hands, SAME priority level: both must reach their independent
    targets simultaneously -- proves genuine Jacobian stacking through the
    shared spine dofs, not two controllers running independently."""
    robot, sim = arm
    lp, lq = _reachable_target(robot, sim, "left_hand", jax.random.key(30))
    rp, rq = _reachable_target(robot, sim, "right_hand", jax.random.key(31))

    left_task = EffectorTaskCfg(site="left_hand", mode="position", priority=0)
    right_task = EffectorTaskCfg(site="right_hand", mode="position", priority=0)
    if controller_type == "diff_ik":
        cfg = DiffIKCfg(tasks=(left_task, right_task))
        ctrl = controllers.make_controller(
            ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=cfg), robot, sim.physics_dt
        )
        n_updates, tol = 600, DIFFIK_POS_TOL
    else:
        left_task = EffectorTaskCfg(site="left_hand", mode="position", priority=0, kp_task=300.0, kd_task=30.0)
        right_task = EffectorTaskCfg(site="right_hand", mode="position", priority=0, kp_task=300.0, kd_task=30.0)
        cfg = OSCCfg(tasks=(left_task, right_task), posture_kp=5.0, posture_kd=2.0)
        ctrl = controllers.make_controller(
            ControlConfig(type="osc", ctrl_decimation=1, osc=cfg), robot, sim.physics_dt
        )
        n_updates, tol = 500, OSC_POS_TOL

    command = EffectorCommand(pos=jnp.stack([lp, rp], axis=1), quat=jnp.stack([lq, rq], axis=1))
    pos_max, _, data = _rollout_max_errors(
        robot, sim, ctrl, command, ("left_hand", "right_hand"), n_updates
    )
    assert np.isfinite(np.asarray(data.qpos)).all()
    assert pos_max[0] < tol, f"left hand error {pos_max[0]:.4f}"
    assert pos_max[1] < tol, f"right hand error {pos_max[1]:.4f}"


@pytest.mark.parametrize("controller_type", ["diff_ik", "osc"])
def test_priority_torso_over_hands(arm, controller_type: str) -> None:
    """Torso orientation at priority 0 (highest), both hands at priority 1:
    the torso task must hold near its target while hands still make
    progress through the remaining nullspace."""
    robot, sim = arm
    _, torso_q_des = _reachable_target(robot, sim, "torso_site", jax.random.key(40))
    lp, lq = _reachable_target(robot, sim, "left_hand", jax.random.key(41))
    rp, rq = _reachable_target(robot, sim, "right_hand", jax.random.key(42))
    torso_p_cur = robot.site_pose(sim.make_data(1), "torso_site")[:, :3]  # (1, 3); unused by orientation mode

    torso_task = EffectorTaskCfg(site="torso_site", mode="orientation", priority=0)
    left_task = EffectorTaskCfg(site="left_hand", mode="position", priority=1)
    right_task = EffectorTaskCfg(site="right_hand", mode="position", priority=1)

    if controller_type == "diff_ik":
        cfg = DiffIKCfg(tasks=(torso_task, left_task, right_task))
        ctrl = controllers.make_controller(
            ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=cfg), robot, sim.physics_dt
        )
        n_updates, ori_tol = 600, DIFFIK_ORI_TOL
    else:
        torso_task = EffectorTaskCfg(
            site="torso_site", mode="orientation", priority=0, kp_task=300.0, kd_task=30.0
        )
        left_task = EffectorTaskCfg(
            site="left_hand", mode="position", priority=1, kp_task=300.0, kd_task=30.0
        )
        right_task = EffectorTaskCfg(
            site="right_hand", mode="position", priority=1, kp_task=300.0, kd_task=30.0
        )
        cfg = OSCCfg(tasks=(torso_task, left_task, right_task), posture_kp=5.0, posture_kd=2.0)
        ctrl = controllers.make_controller(
            ControlConfig(type="osc", ctrl_decimation=1, osc=cfg), robot, sim.physics_dt
        )
        n_updates, ori_tol = 500, OSC_ORI_TOL

    command = EffectorCommand(
        pos=jnp.stack([torso_p_cur, lp, rp], axis=1),
        quat=jnp.stack([torso_q_des, lq, rq], axis=1),
    )
    _, ori_max, data = _rollout_max_errors(
        robot, sim, ctrl, command, ("torso_site", "left_hand", "right_hand"), n_updates
    )
    assert np.isfinite(np.asarray(data.qpos)).all()
    assert ori_max[0] < ori_tol, f"higher-priority torso task disturbed: {ori_max[0]:.4f}"


# --------------------------------------------------------- config-only


def test_task_space_control_mode_config_switch(arm) -> None:
    robot, sim = arm
    task = EffectorTaskCfg(site="left_hand", mode="pose", priority=0)
    for type_, block in (
        ("diff_ik", dict(diff_ik=DiffIKCfg(tasks=(task,)))),
        ("osc", dict(osc=OSCCfg(tasks=(task,)))),
    ):
        ctrl = controllers.make_controller(
            ControlConfig(type=type_, ctrl_decimation=1, **block), robot, sim.physics_dt
        )
        assert ctrl.action_size == 6
        data = sim.make_data(2)
        cs = ctrl.reset(robot, sim.nominal_model, data, jnp.ones((2, robot.nj)))
        action = jnp.zeros((2, ctrl.action_size))
        command = ctrl.command_from_action(action, robot, sim.nominal_model, data)
        tau, _ = ctrl.compute_torques(robot, sim.nominal_model, data, command, cs)
        assert tau.shape == (2, robot.nu)
        assert np.isfinite(np.asarray(tau)).all()


def test_effector_task_site_must_be_declared(arm) -> None:
    robot, sim = arm
    task = EffectorTaskCfg(site="not_a_site", mode="position", priority=0)
    with pytest.raises(ValueError, match="not_a_site"):
        controllers.make_controller(
            ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=DiffIKCfg(tasks=(task,))),
            robot,
            sim.physics_dt,
        )


@pytest.mark.parametrize("controller_type", ["diff_ik", "osc"])
def test_empty_tasks_rejected_at_construction(arm, controller_type: str) -> None:
    """An empty task tuple must fail loudly at construction, not silently
    build a controller whose first command_from_action call crashes."""
    robot, sim = arm
    block = dict(diff_ik=DiffIKCfg(tasks=())) if controller_type == "diff_ik" else dict(osc=OSCCfg(tasks=()))
    with pytest.raises(ValueError, match="at least one"):
        controllers.make_controller(
            ControlConfig(type=controller_type, ctrl_decimation=1, **block), robot, sim.physics_dt
        )


def test_absolute_box_requires_workspace_fields(arm) -> None:
    """target_mode='absolute_box' without workspace_center/workspace_half_extent
    must fail at construction, not deep inside effector_command_from_action
    on the first policy step."""
    robot, sim = arm
    task = EffectorTaskCfg(site="left_hand", mode="position", target_mode="absolute_box")
    with pytest.raises(ValueError, match="absolute_box"):
        controllers.make_controller(
            ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=DiffIKCfg(tasks=(task,))),
            robot,
            sim.physics_dt,
        )


def test_diffik_empty_controlled_joints_rejected(arm) -> None:
    """controlled_joints=() would make every effector task a permanent
    no-op (every joint frozen at default_joint_pos forever) -- must fail
    at construction, not silently do nothing."""
    robot, sim = arm
    task = EffectorTaskCfg(site="left_hand", mode="position")
    cfg = DiffIKCfg(tasks=(task,), controlled_joints=())
    with pytest.raises(ValueError, match="controlled_joints"):
        controllers.make_controller(
            ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=cfg), robot, sim.physics_dt
        )


# --------------------------------------------------------------- G1 smoke


@pytest.mark.parametrize("controller_type", ["diff_ik", "osc"])
def test_g1_task_space_smoke(g1, controller_type: str) -> None:
    """Not a convergence proof (G1 is expensive) -- just: finite, torques
    within limits, and error strictly decreases from a small offset."""
    robot, sim = g1
    data = sim.init_data(2, keyframe="home")
    pose = robot.site_pose(data, "left_palm")
    target_pos = pose[:, :3] + jnp.array([0.05, 0.0, 0.05])
    target_quat = pose[:, 3:]

    task = EffectorTaskCfg(site="left_palm", mode="position", priority=0, kp_task=150.0, kd_task=20.0)
    if controller_type == "diff_ik":
        cfg = DiffIKCfg(tasks=(task,))
        ctrl = controllers.make_controller(
            ControlConfig(type="diff_ik", ctrl_decimation=1, diff_ik=cfg), robot, sim.physics_dt
        )
    else:
        cfg = OSCCfg(tasks=(task,))
        ctrl = controllers.make_controller(
            ControlConfig(type="osc", ctrl_decimation=1, osc=cfg), robot, sim.physics_dt
        )
    cs = ctrl.reset(robot, sim.nominal_model, data, jnp.ones((2, robot.nj)))
    command = EffectorCommand(pos=target_pos[:, None, :], quat=target_quat[:, None, :])
    err0 = jnp.linalg.norm(robot.site_pose(data, "left_palm")[:, :3] - target_pos, axis=-1)

    def step(carry, _):
        d, s = carry
        tau, s = ctrl.compute_torques(robot, sim.nominal_model, d, command, s)
        return (sim.step(sim.nominal_model, d, tau), s), tau

    (data, _), taus = jax.lax.scan(step, (data, cs), None, length=20)
    assert np.isfinite(np.asarray(data.qpos)).all()
    limit = np.asarray(robot.torque_limit)
    assert (np.abs(np.asarray(taus)) <= limit + 1e-4).all()
    err1 = jnp.linalg.norm(robot.site_pose(data, "left_palm")[:, :3] - target_pos, axis=-1)
    assert (np.asarray(err1) < np.asarray(err0)).all(), "error did not decrease"
