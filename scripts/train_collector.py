"""Demonstrates the high-throughput training path: ``lax.scan`` over the
pure ``Env.step``, bypassing the Gymnasium adapters entirely (DESIGN.md
section 9.4). This is NOT an RL algorithm (CLAUDE.md explicitly excludes
that from this project) -- it is a rollout collector used both as an early
throughput smoke-check and as the integration check against Gymnasium's
vectorized env API (via ``envs.adapters.GymnasiumVectorAdapter``, exercised
below for comparison).

Usage:
    .venv/bin/python scripts/train_collector.py --task locomotion_velocity_track \
        --control joint_position --batch 256 --policy-steps 200
"""

from __future__ import annotations

import argparse
import time

import jax
import jax.numpy as jnp

import envs  # noqa: F401  (populates the task registry)
from configs.control import ControlConfig
from configs.env import EnvConfig
from configs.g1 import g1_control_config, g1_robot_config, g1_sim_config
from envs.adapters import GymnasiumVectorAdapter
from envs.env import Env
from envs.registry import make_task
from envs.rng import SeedConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim


def build_env(task_name: str, control_type: str, batch: int, impl: str) -> Env:
    robot_cfg = g1_robot_config()
    sim_cfg = g1_sim_config(impl=impl)
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)

    control_cfg = g1_control_config(type=control_type)
    policy_decimation = 4
    policy_dt = sim.physics_dt * policy_decimation
    task = make_task(task_name, policy_dt)

    env_cfg = EnvConfig(
        num_envs=batch,
        policy_decimation=policy_decimation,
        episode_len_s=20.0,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        # Generic default: +1.0 for reward terms, -1.0 for penalty
        # (magnitude-only) terms -- RewardManager enforces this sign
        # (rewards/base.py), so an equal-and-opposite uniform weight is
        # never a silent sign inversion, whatever tasks get registered next.
        reward_weights={t.name: (-1.0 if t.penalty else 1.0) for t in task.reward_terms(robot)},
    )
    return Env(robot, sim, task, control_cfg, env_cfg)


def run_scan_collector(env: Env, n_policy_steps: int) -> float:
    """The bypass-the-adapter path: lax.scan over env.step. Returns
    policy-steps/sec (definitions per DESIGN.md section 12)."""
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    key = jax.random.key(0)
    state, _ = reset_fn(key)
    actions = jax.random.uniform(
        jax.random.key(1), (n_policy_steps, env.num_envs, env.action_size), minval=-1.0, maxval=1.0
    )

    def body(state, action):
        state, obs, reward, terminated, truncated, info = env.step(state, action)
        return state, (reward, info["reward_terms"])

    scan_fn = jax.jit(lambda s, a: jax.lax.scan(body, s, a))

    state, out = scan_fn(state, actions)  # warmup / compile
    jax.block_until_ready(out)
    t0 = time.perf_counter()
    state, out = scan_fn(state, actions)
    jax.block_until_ready(out)
    wall = time.perf_counter() - t0
    return env.num_envs * n_policy_steps / wall


def run_gymnasium_adapter(env: Env, n_policy_steps: int) -> None:
    """Integration check: the SAME env through Gymnasium's VectorEnv API."""
    adapter = GymnasiumVectorAdapter(env, seed=0)
    obs, info = adapter.reset()
    assert obs.shape == (env.num_envs, env.obs_spec.deployable_size)
    rng = jax.random.key(2)
    for i in range(n_policy_steps):
        rng, k = jax.random.split(rng)
        action = jax.random.uniform(k, (env.num_envs, env.action_size), minval=-1.0, maxval=1.0)
        obs, reward, terminated, truncated, info = adapter.step(jnp.asarray(action))
    print(f"  GymnasiumVectorAdapter: ran {n_policy_steps} steps, final obs shape {obs.shape}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="locomotion_velocity_track", choices=envs.registered_tasks())
    p.add_argument("--control", default="joint_position")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--policy-steps", type=int, default=100)
    p.add_argument("--impl", default="jax")
    args = p.parse_args()

    env = build_env(args.task, args.control, args.batch, args.impl)
    sps = run_scan_collector(env, args.policy_steps)
    print(f"scan collector: {sps:,.0f} policy-steps/sec  (batch={args.batch}, impl={args.impl})")
    run_gymnasium_adapter(env, min(args.policy_steps, 10))


if __name__ == "__main__":
    main()
