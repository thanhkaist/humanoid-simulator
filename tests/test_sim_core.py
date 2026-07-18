"""Phase-1 sim invariants on the impl='jax' CPU reference path:
finite passive rollouts, soft joint limits, bit-identical determinism, and
canonical ordering independent of model-file declaration order."""

from __future__ import annotations

import hashlib

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from configs.robot import RobotConfig
from configs.sim import SimConfig
from envs.rng import SeedConfig, Stream, env_indices, episode_key
from robots.robot import Robot
from sim.mjx_sim import MjxSim
from tests.test_robot_build import _pendulum_xml
from tests.tolerances import CITestConfig, Tolerances

# ---------------------------------------------------------------- helpers


def _perturbed_init(robot: Robot, sim: MjxSim, batch: int, seed: int, scale: float):
    """Keyframe pose + per-env joint noise drawn from the ENV_RESET stream."""
    data = sim.init_data(batch, keyframe="home")
    keys = episode_key(
        SeedConfig(env=seed, randomization=seed + 1, policy=seed + 2),
        Stream.ENV_RESET,
        env_indices(batch),
        jnp.zeros(batch, jnp.int32),
    )
    noise = jax.vmap(
        lambda k: jax.random.uniform(k, (robot.nj,), minval=-scale, maxval=scale)
    )(keys)
    qpos = data.qpos.at[:, robot.q_adr].add(noise)
    return sim.forward(sim.nominal_model, data.replace(qpos=qpos))


def _make_passive_rollout(sim: MjxSim, batch: int, n_steps: int):
    tau = jnp.zeros((batch, sim.nu), jnp.float32)

    def roll(data):
        def step(d, _):
            d = sim.step(sim.nominal_model, d, tau)
            return d, (d.qpos, d.qvel)

        _, traj = jax.lax.scan(step, data, None, length=n_steps)
        return traj  # (qpos (T, B, nq), qvel (T, B, nv))

    return jax.jit(roll)


def _fingerprint(traj) -> str:
    h = hashlib.sha256()
    for leaf in traj:
        h.update(np.asarray(leaf).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="session")
def passive_traj(g1, ci: CITestConfig, tol: Tolerances):
    """One long passive rollout shared by the finite + joint-limit tests."""
    robot, sim = g1
    data = _perturbed_init(robot, sim, ci.batch_size, seed=0, scale=tol.init_joint_noise)
    qpos, qvel = _make_passive_rollout(sim, ci.batch_size, ci.passive_steps)(data)
    return np.asarray(qpos), np.asarray(qvel)


# ------------------------------------------------------------------ tests


def test_loading_applies_config_physics_options(g1, ci: CITestConfig) -> None:
    _, sim = g1
    assert sim.mj_model.opt.timestep == ci.physics_dt
    assert sim.mj_model.opt.solver == mujoco.mjtSolver.mjSOL_NEWTON


def test_passive_rollout_finite(passive_traj) -> None:
    qpos, qvel = passive_traj
    assert np.isfinite(qpos).all(), "NaN/inf in qpos during passive rollout"
    assert np.isfinite(qvel).all(), "NaN/inf in qvel during passive rollout"


def test_joint_limits_passive(passive_traj, g1, tol: Tolerances) -> None:
    robot, _ = g1
    qpos, _ = passive_traj  # (T, B, nq)
    joints = qpos[..., np.asarray(robot.q_adr)]  # (T, B, nj)
    lo, hi = np.asarray(robot.q_lo), np.asarray(robot.q_hi)

    # Transient regime: soft limits legally overshoot on impact, but gross
    # violations (wrong indexing, ignored limits) are radian-scale.
    s = tol.joint_limit_transient_slack
    worst = max((lo - s - joints).max(), (joints - hi - s).max())
    assert worst <= 0, f"transient joint-limit violation by {worst:.4f} rad"

    # Settled regime: at rest, penetration must be tiny.
    settled = joints[-tol.settle_window_steps :]
    s = tol.joint_limit_settled_slack
    worst = max((lo - s - settled).max(), (settled - hi - s).max())
    assert worst <= 0, f"settled joint-limit violation by {worst:.4f} rad"


def test_same_seed_bit_identical(g1, ci: CITestConfig, tol: Tolerances) -> None:
    robot, sim = g1
    roll = _make_passive_rollout(sim, ci.batch_size, ci.determinism_steps)

    def run(seed: int) -> str:
        data = _perturbed_init(robot, sim, ci.batch_size, seed, tol.init_joint_noise)
        return _fingerprint(roll(data))

    # Same jitted callable, same seed -> bitwise identical trajectory.
    assert run(seed=7) == run(seed=7)
    # Different seed -> different trajectory (guards against a dead RNG path).
    assert run(seed=7) != run(seed=8)


def test_canonical_ordering_matches_model(g1) -> None:
    robot, sim = g1
    m = sim.mj_model
    for k, name in enumerate(robot.cfg.joint_names):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert int(robot.q_adr[k]) == m.jnt_qposadr[jid], name
        assert int(robot.v_adr[k]) == m.jnt_dofadr[jid], name
    for i in range(robot.nu):
        jid = int(m.actuator_trnid[i, 0])
        jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        assert robot.cfg.joint_names[int(robot.act_adr[i])] == jname


def test_permuted_declaration_order_is_invisible(tmp_path, tol: Tolerances) -> None:
    """Two physically identical models with permuted joint/actuator
    declaration order must produce identical named-space trajectories.
    This is the test that catches reliance on file order."""
    canonical = ("j_a", "j_b", "j_c")
    xml_a = _pendulum_xml(("j_a", "j_b", "j_c"), ("j_a", "j_b", "j_c"))
    xml_b = _pendulum_xml(("j_c", "j_a", "j_b"), ("j_b", "j_c", "j_a"))

    trajs = []
    for tag, xml in (("a", xml_a), ("b", xml_b)):
        path = tmp_path / f"pendulum_{tag}.xml"
        path.write_text(xml)
        robot_cfg = RobotConfig(name=f"p_{tag}", mjcf_path=str(path), joint_names=canonical)
        sim_cfg = SimConfig(physics_dt=0.002, impl="jax")
        from sim.loading import load_model

        mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
        sim = MjxSim(sim_cfg, mj_model, mjx_model)
        robot = Robot.build(robot_cfg, mj_model, sim=sim)

        # Same NAMED initial state in both declaration orders.
        data = sim.make_data(2)
        angles = jnp.array([[0.3, -0.2, 0.5], [-0.1, 0.4, -0.3]], jnp.float32)
        data = data.replace(qpos=data.qpos.at[:, robot.q_adr].set(angles))
        data = sim.forward(sim.nominal_model, data)

        tau = jnp.zeros((2, sim.nu), jnp.float32)

        def roll(d, sim=sim, tau=tau, robot=robot):
            def step(dd, _):
                dd = sim.step(sim.nominal_model, dd, tau)
                return dd, robot.joint_pos(dd)

            return jax.lax.scan(step, d, None, length=100)[1]

        trajs.append(np.asarray(jax.jit(roll)(data)))

    # The physics is identical; only f32 rounding differs because MJX's
    # global reductions (CRB, constraint assembly) sum dofs in a different
    # order. Anything beyond rounding noise means canonical ordering leaked.
    diff = np.abs(trajs[0] - trajs[1]).max()
    assert diff < tol.permutation_traj_atol, f"named-space divergence {diff}"
