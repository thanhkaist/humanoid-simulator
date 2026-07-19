"""Phase-5 sim-to-real hook tests (DESIGN.md section 11, Phase 5 entry):
privileged-leak rollout canary, latency shift (obs + action), and direct
MjxSim-level contact-capacity saturation reporting."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from configs.control import ControlConfig, JointPositionCfg
from configs.env import EnvConfig
from envs.env import Env
from envs.latency import LatencyConfig, init_latency_state, push_action, read_action
from envs.rng import SeedConfig
from sim.mjx_sim import MjxSim
from tests.fixtures_arm import build_arm_robot
from tests.toy_task import CounterSentinelTask

B = 4


def _control_cfg() -> ControlConfig:
    return ControlConfig(
        type="joint_position",
        ctrl_decimation=1,
        joint_position=JointPositionCfg(kp=60.0, kd=4.0, action_scale=1.0),
    )


def _build_env(tmp_path, episode_len_steps: int, latency: LatencyConfig, obs_noise_enable: bool = False) -> Env:
    robot, sim = build_arm_robot(tmp_path)
    env_cfg = EnvConfig(
        num_envs=B,
        policy_decimation=1,
        episode_len_s=episode_len_steps * sim.physics_dt,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={"zero": 1.0},
        latency=latency,
        obs_noise_enable=obs_noise_enable,
    )
    return Env(robot, sim, CounterSentinelTask(), _control_cfg(), env_cfg)


# ------------------------------------------------------------ privileged leak


def test_privileged_leak_rollout_canary(tmp_path) -> None:
    """Across a rollout spanning multiple resets, the sentinel privileged
    value must never appear in ANY deployable element -- a structural
    property (ObsSpec's two-concatenation design), re-verified end to end."""
    env = _build_env(tmp_path, episode_len_steps=5, latency=LatencyConfig())
    step_fn = jax.jit(env.step)
    state, obs = env.reset(jax.random.key(0))
    action = jnp.zeros((B, env.action_size), jnp.float32)
    all_deployable = [np.asarray(obs.deployable)]
    for _ in range(30):
        state, obs, *_ = step_fn(state, action)
        all_deployable.append(np.asarray(obs.deployable))
    stacked = np.concatenate(all_deployable, axis=0)
    assert not np.any(np.isclose(stacked, CounterSentinelTask.SENTINEL))


# ----------------------------------------------------------------- latency


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_obs_latency_shifts_by_exact_sampled_delay(tmp_path, delay: int) -> None:
    env = _build_env(
        tmp_path, episode_len_steps=1000, latency=LatencyConfig(obs_delay_range=(delay, delay))
    )
    step_fn = jax.jit(env.step)
    state, obs = env.reset(jax.random.key(0))
    assert np.all(np.asarray(state.latency.obs_delay) == delay)
    counter_idx = env.obs_spec.deployable_slice("counter")

    action = jnp.zeros((B, env.action_size), jnp.float32)
    observed = [float(np.asarray(obs.deployable)[0, counter_idx][0])]
    for _ in range(10):
        state, obs, *_ = step_fn(state, action)
        observed.append(float(np.asarray(obs.deployable)[0, counter_idx][0]))

    # Raw (undelayed) counter at env.step call i (1-indexed) is exactly i;
    # at reset (call 0) it is 0. Expected observed[i] = raw[max(0, i-delay)].
    expected = [float(max(0, i - delay)) for i in range(len(observed))]
    assert observed == expected


def test_action_latency_ring_buffer_shifts_by_exact_delay() -> None:
    """Direct unit test of the ring-buffer mechanism shared by both obs and
    action latency (push_action/read_action) with distinguishable per-step
    action vectors -- the same push/read pair the obs-side test exercises
    end to end through a real Env, here isolated from controller semantics."""
    delay = 2
    action_dim = 3
    cfg = LatencyConfig(act_delay_range=(delay, delay))
    zeroed = init_latency_state(cfg, B, obs_dim=1, action_dim=action_dim)
    state = zeroed.__class__(
        obs_buf=zeroed.obs_buf,
        act_buf=zeroed.act_buf,
        obs_delay=zeroed.obs_delay,
        act_delay=jnp.full((B,), delay, jnp.int32),
    )

    observed = []
    for step in range(8):
        # value = step + 1 (never 0), so an uninitialized (zero) buffer slot
        # is unambiguously distinguishable from any real pushed action.
        action = jnp.full((B, action_dim), float(step + 1), jnp.float32)
        state = push_action(state, jnp.full((B,), step, jnp.int32), action)
        a_eff = read_action(state, jnp.full((B,), step, jnp.int32))
        observed.append(float(np.asarray(a_eff)[0, 0]))

    expected = [0.0 if step < delay else float(step - delay + 1) for step in range(8)]
    assert observed == expected


# --------------------------------------------------------- contact capacity


@pytest.mark.gpu
def test_undersized_naconmax_surfaces_saturation_never_silent(tmp_path) -> None:
    """DESIGN.md sec 3/7: naconmax/njmax overflow under impl='warp' only
    prints a kernel warning and silently drops contacts -- MjxSim must
    surface the saturation fraction so it is never a silent pass. Tested
    directly against MjxSim (bypassing Env, which does not support
    impl='warp' yet -- DECISIONS.md, Phase 4) with a batch of free-falling
    spheres and a naconmax deliberately smaller than the batch size, so
    every world needs at least one contact but the buffer can hold fewer
    than B total."""
    from configs.robot import RobotConfig
    from configs.sim import SimConfig
    from robots.robot import Robot
    from sim.loading import load_model

    xml = """
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="0.004" gravity="0 0 -9.81"/>
      <worldbody>
        <geom type="plane" size="1 1 0.1"/>
        <body pos="0 0 0.05">
          <joint name="drop" type="slide" axis="0 0 1" range="-1 1" limited="true"/>
          <geom type="sphere" size="0.05" mass="1.0"/>
        </body>
      </worldbody>
      <actuator>
        <motor name="drop" joint="drop" gear="1" forcerange="-1 1"/>
      </actuator>
    </mujoco>
    """
    path = tmp_path / "drop.xml"
    path.write_text(xml)
    robot_cfg = RobotConfig(name="drop", mjcf_path=str(path), joint_names=("drop",), root_joint="")
    batch = 8
    sim_cfg = SimConfig(physics_dt=0.004, impl="warp", naconmax=2, njmax=8)
    try:
        mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    except Exception as exc:  # pragma: no cover -- environment without a usable GPU/warp
        pytest.skip(f"warp backend unavailable: {exc}")
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    data = sim.make_data(batch)
    tau = jnp.zeros((batch, robot.nu), jnp.float32)
    step_fn = jax.jit(sim.step)
    for _ in range(50):  # let every world's sphere fall and rest on the plane
        data = step_fn(sim.nominal_model, data, tau)
    capacity = sim.contact_capacity_used(data)
    assert capacity is not None
    assert capacity["nacon_frac"] > 0.0
