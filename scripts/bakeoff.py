"""Phase-1 backend bake-off: impl='jax' vs impl='warp' on the G1 scene.

Measures, per backend:
  - env-steps/sec (B x physics steps / wall s), warmup excluded,
    block_until_ready fences around the timed region;
  - donation on/off timing spread (a large per-call variance or slowdown on
    warp indicates CUDA-graph recaptures from XLA buffer-pointer churn);
  - run-to-run determinism (two identical rollouts, bitwise compare) —
    expected: bitwise on impl='jax', NOT bitwise on impl='warp' (D6);
  - jax<->warp parity: max |qpos| divergence over a short passive horizon;
  - the warp Data field surface for contact-capacity monitoring (nacon/nefc).

Usage:
  .venv/bin/python scripts/bakeoff.py --batch 1024 --steps 1000
Appends one JSON line per measurement to benchmarks/results.jsonl.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent


def build(impl: str, **overrides):
    from configs.g1 import g1_robot_config, g1_sim_config
    from robots.robot import Robot
    from sim.loading import load_model
    from sim.mjx_sim import MjxSim

    robot_cfg = g1_robot_config()
    sim_cfg = g1_sim_config(impl=impl, **overrides)
    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)
    return robot, sim


def rollout_fn(sim, batch: int, steps: int, donate: bool):
    import jax
    import jax.numpy as jnp

    tau = jnp.zeros((batch, sim.nu), jnp.float32)

    def roll(data):
        def step(d, _):
            return sim.step(sim.nominal_model, d, tau), None

        return jax.lax.scan(step, data, None, length=steps)[0]

    return jax.jit(roll, donate_argnums=(0,) if donate else ())


def measure(sim, batch: int, steps: int, repeats: int, donate: bool):
    import jax

    data = sim.init_data(batch, keyframe="home")
    roll = rollout_fn(sim, batch, steps, donate)
    data = jax.block_until_ready(roll(data))  # compile + first capture
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        data = jax.block_until_ready(roll(data))
        times.append(time.perf_counter() - t0)
    # min = steady-state throughput; the full times list is recorded so
    # outliers (recaptures, autotune, contention on a shared GPU) stay visible.
    return batch * steps / min(times), times


def fingerprint(sim, batch: int, steps: int) -> str:
    import hashlib

    import jax
    import numpy as np

    data = sim.init_data(batch, keyframe="home")
    roll = rollout_fn(sim, batch, steps, donate=False)
    out = jax.block_until_ready(roll(data))
    h = hashlib.sha256()
    h.update(np.asarray(out.qpos).tobytes())
    return h.hexdigest()


def final_qpos(sim, batch: int, steps: int):
    import jax
    import numpy as np

    data = sim.init_data(batch, keyframe="home")
    roll = rollout_fn(sim, batch, steps, donate=False)
    return np.asarray(jax.block_until_ready(roll(data)).qpos)


def probe_warp_fields(sim, batch: int) -> list[str]:
    data = sim.init_data(batch, keyframe="home")
    names = {f.name for f in dataclasses.fields(data)}
    interesting = [n for n in names if any(k in n for k in ("nacon", "nefc", "ncon", "_impl"))]
    return sorted(interesting)


def record(row: dict) -> None:
    path = REPO / "benchmarks" / "results.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--impl", default="jax,warp")
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--parity-steps", type=int, default=100)
    p.add_argument("--naconmax-per-env", type=int, default=64)
    p.add_argument("--njmax", type=int, default=196)
    p.add_argument("--cpu-reference", action="store_true")
    args = p.parse_args()

    if args.cpu_reference:
        import os

        env = dict(os.environ, JAX_PLATFORMS="cpu")
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--impl=jax",
                "--batch=8",
                f"--steps={args.steps}",
                "--repeats=3",
            ],
            env=env,
            check=True,
        )

    import jax
    import mujoco
    import numpy as np

    meta = {
        "git_sha": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or "uncommitted",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "device": str(jax.devices()[0]),
        "jax": jax.__version__,
        "mujoco": mujoco.__version__,
        "physics_dt": 0.004,
    }

    finals: dict[str, np.ndarray] = {}
    for impl in args.impl.split(","):
        overrides = {}
        if impl == "warp":
            overrides = {
                "naconmax": args.naconmax_per_env * args.batch,
                "njmax": args.njmax,
            }
        _, sim = build(impl, **overrides)

        for donate in (True, False):
            sps, times = measure(sim, args.batch, args.steps, args.repeats, donate)
            record(
                meta
                | {
                    "impl": impl,
                    "batch": args.batch,
                    "steps_per_call": args.steps,
                    "donate": donate,
                    "env_steps_per_sec": round(sps),
                    "times_s": [round(t, 4) for t in times],
                }
            )

        bitwise = fingerprint(sim, args.batch, 50) == fingerprint(sim, args.batch, 50)
        record(meta | {"impl": impl, "check": "run_to_run_bitwise", "bitwise": bitwise})

        finals[impl] = final_qpos(sim, min(args.batch, 8), args.parity_steps)
        if impl == "warp":
            record(
                meta
                | {"impl": impl, "check": "data_fields", "fields": probe_warp_fields(sim, 2)}
            )

    if len(finals) == 2:
        a, b = finals.values()
        record(
            meta
            | {
                "check": "jax_warp_parity",
                "parity_steps": args.parity_steps,
                "max_abs_qpos_diff": float(np.max(np.abs(a - b))),
            }
        )


if __name__ == "__main__":
    main()
