# DECISIONS.md

Research-relevant design choices and their rationale. Newest first within
each phase. See DESIGN.md for the full architecture.

## Phase 1 (2026-07-18)

**Bake-off results — warp default confirmed (measured, not vendor numbers).**
G1 scene, passive stepping, single RTX 5090 shared with another job
(CUDA_VISIBLE_DEVICES=3, preallocation off — treat numbers as lower bounds):
warp 0.91M env-steps/s @ B=1024 and 1.87M @ B=4096; jax impl 72k @ B=1024
(warp is ~12.6x at equal batch); jax-CPU reference 2.3k @ B=8. Donation
costs nothing under warp (no CUDA-graph recapture observed) -> keep
`donate_argnums=(0,)` and `graph_mode='warp'` as defaults. Run-to-run
bitwise: TRUE on jax+CPU, FALSE on both GPU impls — the scoped determinism
guarantee is empirically confirmed. jax<->warp parity: max |qpos| drift
0.026 rad over 100 contact-rich passive steps (different contact-solver
internals; qualitative agreement). Reward-level parity on real tasks is the
meaningful criterion and becomes a Phase-4 check, per MuJoCo Playground's
approach. Baseline seeded at benchmarks/baselines/rtx5090-shared.jsonl.

**Backend: MJX with `impl` as config; warp primary, jax reference.**
Program decision (manipulation-first, throughput preferred, CPU-only testing
relaxed). `impl='warp'` is the training and primary-test backend;
`impl='jax'` remains the CPU-capable correctness/determinism reference. The
rules that keep both interchangeable: public `mjx.*` functions only, contacts
read exclusively via MJCF sensors, batched resets via the unified
`Data.where` API. Verified 2026-07-18: MuJoCo Playground made warp its
default impl in v0.2.0; dexterous-hand envs train through this stack.

**Determinism scope (CLAUDE.md amended, user-accepted 2026-07-18).**
Released MuJoCo-Warp is not bit-deterministic on GPU (official FAQ;
nondeterministic contact-solver atomics; opt-in fix unmerged upstream,
mujoco_warp#1422). Guarantee implemented: bit-reproducibility on
`impl='jax'` + CPU, enforced in CI; warp runs are same-seed statistically
reproducible. Revisit when `opt.deterministic` merges.

**Seeding: pure fold_in streams; no PRNG key in EnvState.**
Every key = f(seed, stream, env_idx, episode[, step]) via `fold_in`
(envs/rng.py). An env's i-th episode is bit-identical regardless of when
other batch lanes reset, and streams are isolated by construction (extra
draws from one stream cannot perturb another). Separate root seeds for
env / randomization / policy per CLAUDE.md.

**Torque-motor asset rule (D4).**
Canonical G1 asset is `robots/g1/menagerie/scene_mjx_torque.xml`, generated
by `robots/g1/make_torque_variant.py`: the Menagerie MJX scene with its
`<position>` servos (kp=75/20, kd=2) replaced by pure `<motor gear="1">`
actuators, so `data.ctrl` is exactly tau in N*m. Torque clamping comes from
the joint-level `actuatorfrcrange` (Unitree spec: hips 88/139, knee 139,
ankle 50, waist 88/50, shoulders+elbow+wrist_roll 25, wrist pitch/yaw 5 N*m)
— verified present on all 29 joints after conversion. Rationale: config-only
control-mode switching and per-env PD-gain domain randomization require
gains in the controller layer, not the model. The Menagerie kp/kd values
become `JointPositionCfg` defaults in Phase 2. Caveat to validate in
Phase 2: software PD at physics rate is explicit integration, while MuJoCo
position servos get implicitly integrated damping — the ported gains may
need small retuning or a smaller physics_dt.

**Physics options: config wins over MJCF.**
`sim/loading.py` overwrites `opt.timestep/solver/iterations/ls_iterations/
jacobian` from `SimConfig` at load. One source of truth; the MJCF `<option>`
is documentation only. G1 default `physics_dt=0.004`, Newton solver —
matching the hardware-validated Menagerie MJX tuning.

**Canonical joint order pinned in config.**
`configs/g1.py::G1_JOINT_NAMES` (29 joints: legs, waist, arms) is THE order.
Validated against the model at build; a permuted-declaration-order fixture
test proves file order is invisible downstream.

**warp-lang 1.15 <-> mujoco-mjx 3.10.0 layout bridge (`sim/_warp_compat.py`).**
mujoco-mjx 3.10.0's warp integration was built against a warp-lang dev
layout: it expects `warp._src.jax_experimental` (released 1.15.0 still has
`warp.jax_experimental`) and calls `warp._src.utils.warn` (renamed in 1.15).
Without the bridge, `GraphMode` silently degrades to `int` and
`put_model(impl='warp')` crashes. The bridge registers module aliases and a
signature-compatible `warn`, and is a no-op once the pinned pair agrees.
Alternative rejected: chasing warp nightlies — unpinnable, worse for
reproducibility. Revisit at the next mujoco/warp version bump.

**Contact-capacity monitoring is mandatory under warp.**
naconmax/njmax overflow drops contacts/constraints with only a kernel
printf. `MjxSim.contact_capacity_used` returns saturation fractions
(`nacon/naconmax` global, `max(nefc)/njmax` per-world) read from the private
`data._impl` (DataWarp) — the one documented exception to the
public-mjx-API-only rule, acceptable because it is diagnostics-only and
physics never touches it. Exposed in env `info` unconditionally from
Phase 4 on.
