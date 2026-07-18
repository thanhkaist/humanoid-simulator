# Humanoid Simulator for RL Research

A simulation + control stack for training RL policies on a humanoid across
locomotion, manipulation, and loco-manipulation. Research code: correctness,
reproducibility, and throughput matter more than feature count.

## Stack
- Python 3.12+, MuJoCo via MJX — `impl='warp'` (MuJoCo-Warp) primary for GPU
  training, `impl='jax'` as the CPU-capable correctness/determinism reference.
  JAX for tensors.
- Gymnasium-style API. Vectorized/batched envs are the primary interface;
  single-env is a thin wrapper over the batched path, never a separate codepath.
- Configs via dataclasses (+ Hydra/YAML overlays). No hardcoded hyperparameters.

## Structure
- `robots/`       # MJCF/URDF assets, one canonical model per robot
- `sim/`          # backend wrapper, physics stepping, batched state
- `controllers/`  # joint-space and task-space controllers
- `envs/`         # task envs: locomotion/, manipulation/, loco_manipulation/
- `rewards/`      # composable reward terms
- `randomization/`# domain randomization
- `configs/`      # dataclass + YAML configs
- `scripts/`      # train, eval, replay, visualize
- `tests/`

## Core abstractions (do not bypass)
- `Robot`: owns the model, canonical joint ordering, joint limits, actuator specs.
- `Controller`: `reset()`, `compute_torques(state, command) -> tau`. All control
  modes implement this. Envs never write torques directly.
- `Task`: observation spec, reward terms, termination, curriculum, randomization.
- Env = Robot + Controller + Task + Sim. Adding a task must not require editing
  the sim or controller layer.

## Control modes (both are first-class)
Joint space:
- `JointPositionController` (PD to target q, actuator-limit aware)
- `JointVelocityController`
- `JointTorqueController` (direct)

End-effector / task space:
- `OperationalSpaceController` (OSC): task-space impedance with nullspace
  posture control, using the analytic Jacobian and mass matrix from the sim.
- `DifferentialIKController`: damped least-squares IK -> joint targets.
- Support 6-DoF pose, position-only, and orientation-only tasks.
- Multi-effector (two hands + optional base/pelvis task) must be supported by
  stacking Jacobians with priority/nullspace, not by running separate controllers.

Rules:
- Policy actions are always normalized to [-1, 1]; scaling to physical units
  happens in the controller, and the scale is config, never a literal.
- Controllers are pure functions of state + command. No hidden internal state
  beyond explicitly reset integrator/filter terms.
- Switching control mode must be a config change only — no task code edits.

## Timing (get this right, it causes silent bugs)
- Three distinct rates: physics `dt`, controller rate, policy rate.
- Policy rate = physics rate / `decimation`. Task-space controllers may run at an
  intermediate rate; never at policy rate by accident.
- All three are explicit in config and logged at env creation. Never assume 1:1.

## Non-negotiables
- **Joint ordering**: define one canonical order in `Robot`; never rely on the
  order returned by the model file or on name-sorting. All obs/action indexing
  goes through named accessors.
- **Determinism**: given a seed, rollouts are bit-reproducible on the
  `impl='jax'` CPU reference path (enforced in CI). MuJoCo-Warp GPU runs are
  same-seed statistically reproducible — accepted 2026-07-18; revisit when
  warp's opt-in deterministic mode merges upstream. Seed the env, the
  randomization, and the policy separately.
- **No per-env Python loops** in the hot path. Batched ops only; a `for env in
  envs` in step() is a bug.
- **No GPU->CPU syncs** in the step loop (no `.item()`, `.cpu()`, prints, or
  host-side asserts inside step). Diagnostics go behind a debug flag.
- **Units are SI**, angles in radians, quaternions `(w, x, y, z)` — state the
  convention in any function that touches orientation.
- Observations and actions are declared as named specs; changing them updates
  the spec, not scattered magic indices.

## Rewards & termination
- Rewards are composable named terms with individual weights, each logged
  separately every step. A single monolithic reward function is not acceptable.
- Every term documents its sign and intended effect in a docstring.
- Termination and truncation are distinct (Gymnasium semantics). Bootstrapping
  on truncation must be handled correctly — this silently breaks value learning.
- Keep an eye out for reward hacking; if a term is trivially exploitable, say so.

## Sim-to-real hooks (build in from the start, don't retrofit)
- Domain randomization: masses, inertias, friction, damping, actuator gains,
  latency, external pushes — all toggleable per-task via config.
- Observation noise and configurable action/observation latency buffers.
- Keep a strict split between privileged (sim-only) and deployable observations;
  never let privileged state leak into the deployable policy's obs.

## Performance
- Report and track steps/sec (env-steps and policy-steps) in benchmarks.
- Profile before optimizing; note any change that regresses throughput >5%.
- Prefer precomputation at reset over recomputation in step.

## Testing (headless, no rendering)
- Physics invariants: energy sanity in passive drop, no NaNs, joint limits held.
- Controller tests: OSC/IK converge to a reachable target within tolerance;
  Jacobian checked against finite differences.
- Determinism test: same seed -> identical trajectory.
- Env API conformance: shapes, dtypes, bounds, reset/step contracts.
- A short smoke rollout for every registered task/control-mode combination.
- All tests run without a display. The reference suite (determinism, joint
  ordering, spec/controller math) runs without a GPU on `impl='jax'`; the
  primary suite (smoke matrix, contact-heavy manipulation, benchmarks)
  targets the GPU box.

## Conventions
- PEP 8, type hints everywhere, docstrings on public classes/functions.
- Type-annotate tensor shapes in comments or jaxtyping, e.g. `(B, nq)`.
- No magic numbers — gains, limits, thresholds live in config.
- Commit per working milestone with a clear message.
- When making a research-relevant design choice (reward shaping, contact model,
  solver settings), record the choice and rationale in `DECISIONS.md`.
