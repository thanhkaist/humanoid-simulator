# Humanoid Simulator

A simulation + control stack for training RL policies on a humanoid
(Unitree G1) across locomotion, manipulation, and loco-manipulation.
Research code: correctness, reproducibility, and throughput matter more
than feature count. This repo does not include an RL algorithm — it's the
env/sim/controller stack a trainer plugs into.

## Stack

- Python 3.12+, MuJoCo via MJX — `impl='warp'` (MuJoCo-Warp) for GPU
  training, `impl='jax'` as the CPU-capable correctness/determinism
  reference. JAX for tensors.
- Gymnasium-style API. Vectorized/batched envs are the primary interface;
  single-env is a thin wrapper over the batched path.
- Configs via dataclasses (+ Hydra/YAML overlays). No hardcoded
  hyperparameters.

## Install

```bash
python3.12 -m venv .venv
.venv/bin/pip install -e .
# or, for pinned/reproducible versions:
.venv/bin/pip install -r requirements-lock.txt
```

`impl='warp'` needs a CUDA-capable GPU; `impl='jax'` runs on CPU and is
used for the deterministic reference tests.

## Structure

```
robots/         MJCF/URDF assets, one canonical model per robot variant
sim/            backend wrapper, physics stepping, batched state
controllers/    joint-space and task-space controllers
envs/           task envs: locomotion/, manipulation/, loco_manipulation/
rewards/        composable reward terms
randomization/  domain randomization
configs/        dataclass + YAML configs
scripts/        train, eval, benchmark, bake-off
tests/
```

`Env = Robot + Controller + Task + Sim`. Adding a task never requires
editing the sim or controller layer; switching control mode is a config
change only.

## Registered tasks

| Task | Robot | Description |
|---|---|---|
| `locomotion_velocity_track` | G1 (29-DoF) | Track a commanded `[vx, vy, yaw_rate]` |
| `manipulation_reach` | G1 (29-DoF) | Right-hand reaches a sampled pose (contact-free) |
| `manipulation_grasp` | G1 + hands (43-DoF) | Right-hand picks a box up off a table |
| `loco_manipulation_walk_hold` | G1 (29-DoF) | Walk while holding a hand pose (tray-carry) |

## Control modes

Joint space: `joint_position`, `joint_velocity`, `joint_torque` (all PD/limits
in the controller, never the model). Task space: `diff_ik` (damped
least-squares IK) and `osc` (task-space impedance with nullspace posture
control), both supporting multi-effector priority stacking.

## Quickstart

```bash
# High-throughput rollout collector (lax.scan over Env.step, no adapters)
.venv/bin/python scripts/train_collector.py \
    --task locomotion_velocity_track --control joint_position \
    --batch 256 --policy-steps 200

# Throughput benchmark (env-steps/sec, policy-steps/sec, >5% regression gate)
.venv/bin/python scripts/benchmark.py

# impl='jax' vs impl='warp' backend bake-off
.venv/bin/python scripts/bakeoff.py --batch 1024 --steps 1000
```

## Testing

```bash
# Reference suite: determinism, joint ordering, controller math — CPU only
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests -q

# Excluding the slow finite-difference Jacobian check and the grasp
# integration test (both opt-in for routine runs; see DECISIONS.md)
JAX_PLATFORMS=cpu .venv/bin/python -m pytest tests -q -k "not jacobian"
```

Given a seed, rollouts are bit-reproducible on `impl='jax'` (enforced in
CI); `impl='warp'` GPU runs are same-seed statistically reproducible.

## Docs

- `CLAUDE.md` — engineering conventions and non-negotiables (joint
  ordering, timing rates, determinism, reward/termination rules).
- `DESIGN.md` — module layout, interfaces, batching/timing/seeding models.
- `DECISIONS.md` — research-relevant design choices and their rationale,
  newest first.
