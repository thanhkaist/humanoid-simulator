"""Benchmark harness (DESIGN.md section 12): env-steps/sec and
policy-steps/sec, warmup excluded (absorbs compile), ``block_until_ready``
fences around the timed region, actions pre-generated on-device (measures
the env, not action synthesis). Results append to
``benchmarks/results.jsonl``; ``compare_to_baseline`` gates >5%
policy-steps/sec regressions against ``benchmarks/baselines/<device>.jsonl``
-- the CLAUDE.md throughput rule ("note any change that regresses
throughput >5%") as an executable check, not just a convention.

Scope (Phase 5): ``impl='jax'`` only. Warp-backend Env-level benchmarking is
blocked by the same ``impl='warp'`` auto-reset-merge gap ``Env.__init__``
guards against (DECISIONS.md, Phase 4); Phase 1's raw ``sim.step`` bake-off
numbers (``benchmarks/baselines/rtx5090-shared.jsonl``) remain the
reference for warp throughput until Env supports it.

Usage:
    .venv/bin/python scripts/benchmark.py --task locomotion_velocity_track \\
        --control joint_position --batch 256 --policy-steps 200 --gate
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import jax

from configs.env import EnvConfig
from configs.g1 import g1_control_config, g1_robot_config, g1_sim_config
from envs.env import Env
from envs.registry import make_task
from envs.rng import SeedConfig
from robots.robot import Robot
from sim.loading import load_model
from sim.mjx_sim import MjxSim

_REPO = Path(__file__).resolve().parent.parent
_RESULTS_PATH = _REPO / "benchmarks" / "results.jsonl"
_BASELINES_DIR = _REPO / "benchmarks" / "baselines"


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=_REPO, text=True).strip()
    except Exception:
        return "unknown"


def _device_name() -> str:
    try:
        d = jax.devices()[0]
        return f"{d.platform}-{d.device_kind}".replace(" ", "_")
    except Exception:
        return platform.platform()


def _versions() -> dict[str, str]:
    import gymnasium
    import mujoco

    return {
        "jax": jax.__version__,
        "mujoco": mujoco.__version__,
        "gymnasium": gymnasium.__version__,
        "python": platform.python_version(),
    }


def build_env(task_name: str, control_type: str, batch: int) -> Env:
    robot_cfg = g1_robot_config()
    sim_cfg = g1_sim_config(impl="jax")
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
        reward_weights={t.name: (-1.0 if t.penalty else 1.0) for t in task.reward_terms(robot)},
    )
    return Env(robot, sim, task, control_cfg, env_cfg)


def benchmark_env(env: Env, n_policy_steps: int) -> dict:
    """Warmup (absorbs XLA compile) is run and fenced but never timed; the
    SECOND call reuses the exact same input shape, so it is a pure jit
    cache hit and the timed region excludes compilation entirely. Using a
    shorter, differently-shaped warmup array here would defeat the whole
    point: jax.jit's cache keys on argument shape, so a shape mismatch
    forces a fresh compile inside the "timed" call too."""
    reset_fn = jax.jit(env.reset)

    def body(state, action):
        state, obs, reward, terminated, truncated, info = env.step(state, action)
        return state, None

    scan_fn = jax.jit(lambda s, a: jax.lax.scan(body, s, a))

    key = jax.random.key(0)
    state, _ = reset_fn(key)
    actions = jax.random.uniform(
        jax.random.key(1), (n_policy_steps, env.num_envs, env.action_size), minval=-1.0, maxval=1.0
    )

    state, _ = scan_fn(state, actions)
    jax.block_until_ready(state)

    t0 = time.perf_counter()
    state, _ = scan_fn(state, actions)
    jax.block_until_ready(state)
    wall_s = time.perf_counter() - t0

    physics_steps_per_policy_step = env.n_ctrl * env.ctrl_decimation
    return {
        "policy_steps_per_sec": env.num_envs * n_policy_steps / wall_s,
        "env_steps_per_sec": env.num_envs * n_policy_steps * physics_steps_per_policy_step / wall_s,
        "wall_s": wall_s,
        "n_policy_steps": n_policy_steps,
    }


def run_and_record(task_name: str, control_type: str, batch: int, n_policy_steps: int, preset: str) -> dict:
    env = build_env(task_name, control_type, batch)
    rates = benchmark_env(env, n_policy_steps)
    record = {
        "git_sha": _git_sha(),
        "device": _device_name(),
        "versions": _versions(),
        "task": task_name,
        "control": control_type,
        "impl": "jax",
        "batch": batch,
        "preset": preset,
        **rates,
    }
    _RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(_RESULTS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def compare_to_baseline(record: dict, tolerance: float = 0.05) -> bool:
    """True (pass) if ``record``'s policy-steps/sec is within ``tolerance``
    of the matching (device, task, control, batch) baseline entry, or no
    baseline exists yet for that combination (a first run seeds the
    baseline; it never fails against itself)."""
    baseline_path = _BASELINES_DIR / f"{record['device']}.jsonl"
    if not baseline_path.exists():
        return True
    match = None
    with open(baseline_path) as f:
        for line in f:
            entry = json.loads(line)
            if (
                entry.get("batch") == record["batch"]
                and entry.get("task") == record["task"]
                and entry.get("control") == record["control"]
            ):
                match = entry
    if match is None:
        return True
    threshold = match["policy_steps_per_sec"] * (1.0 - tolerance)
    return record["policy_steps_per_sec"] >= threshold


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="locomotion_velocity_track")
    p.add_argument("--control", default="joint_position")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--policy-steps", type=int, default=200)
    p.add_argument("--preset", default="default")
    p.add_argument("--gate", action="store_true", help="exit nonzero on >5%% regression vs baseline")
    args = p.parse_args()

    record = run_and_record(args.task, args.control, args.batch, args.policy_steps, args.preset)
    print(
        f"policy-steps/sec: {record['policy_steps_per_sec']:,.0f}  "
        f"env-steps/sec: {record['env_steps_per_sec']:,.0f}  "
        f"(batch={args.batch}, task={args.task}, control={args.control}, impl=jax)"
    )
    if args.gate:
        if not compare_to_baseline(record):
            print("REGRESSION: policy-steps/sec more than 5% below baseline", file=sys.stderr)
            sys.exit(1)
        print("OK: within 5% of baseline (or no baseline recorded yet)")


if __name__ == "__main__":
    main()
