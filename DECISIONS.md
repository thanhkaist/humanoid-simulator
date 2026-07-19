# DECISIONS.md

Research-relevant design choices and their rationale. Newest first within
each phase. See DESIGN.md for the full architecture.

## Phase 3 (2026-07-19)

**Adversarial review (3 lenses, all findings fully verified): 3 distinct
config-validation gaps found, all fixed.** All followed the same pattern as
Phase 2's `filter_cutoff_hz` and `gain_scale` findings — a config value that
constructs a controller successfully but fails later, deep inside a jitted
call, instead of failing loudly at construction:
1. `EffectorTaskCfg(target_mode='absolute_box')` with `workspace_center`/
   `workspace_half_extent` left at their `None` defaults built a controller
   fine; the first `command_from_action` call then crashed inside
   `jnp.asarray(None, jnp.float32)` with an unhelpful error. `absolute_box`
   had zero test coverage, so nothing caught this. Fixed: `validate_tasks`
   now hard-errors at construction if either field is missing or not a
   3-tuple, when `target_mode='absolute_box'`.
2. `DiffIKCfg(tasks=())` / `OSCCfg(tasks=())` constructed successfully
   (`action_size=0`) and crashed on first use inside
   `effector_command_from_action`'s `jnp.stack` on an empty list. Fixed:
   `validate_tasks` now rejects an empty task tuple at construction.
3. `DiffIKCfg(controlled_joints=())` with non-empty tasks constructed and
   ran without error, but silently made every effector task a permanent
   no-op (every joint frozen at `default_joint_pos` forever, no warning).
   Fixed: `DifferentialIKController.__init__` now hard-errors on an empty
   `controlled_joints` resolution.
All three: fixed, tested (`test_empty_tasks_rejected_at_construction`,
`test_absolute_box_requires_workspace_fields`,
`test_diffik_empty_controlled_joints_rejected`), suite re-verified green.

**Real bug found: `sim/spatial.py::quat_from_mat3` returned a wrongly-scaled
quaternion for every site orientation in the codebase.** Each of Shepperd's
four pivot branches computed its off-diagonal (x/y/z) components without
dividing by the branch's scale factor (4w, 4x, 4y, or 4z) — e.g. `m21-m12
= 4wx` exactly, not a value proportional to `x` on its own, so normalizing
the resulting 4-vector at the end did not recover the correct quaternion
(only coincidentally correct in degenerate cases). In the near-identity
regime this silently returned exactly **2x** the true rotation angle,
caught by the Phase-3 Jacobian finite-difference test (`test_jacobian_vs_fd`,
`test_g1_site_jacobian_vs_fd`) — the first test to numerically exercise
site orientation at all (Phases 1-2 never called `robot.site_pose`). Body
orientations were unaffected (`data.xquat` is native to MuJoCo; only sites
lack a native quaternion field, forcing the matrix conversion). Fixed by
dividing each branch's off-diagonal terms by its own scale factor; verified
against `scipy.spatial.transform.Rotation` for both near-identity and large
(~170°) rotations across all four pivot branches. Permanent regression test:
`tests/test_spatial.py`. This is exactly the class of "obvious looking,
subtly wrong" numerical bug the FD-Jacobian test in the CLAUDE.md testing
plan exists to catch.

**Real bug found: the Phase-3 arm test fixture had an unrealistic
torque-to-inertia ratio, causing catastrophic numerical instability
unrelated to any controller.** The original fixture (0.4-0.5 kg capsule
links, `forcerange="-50 50"`) gives MuJoCo-computed hinge inertia of only
~0.006 kg*m^2 per segment; a saturated 50 N*m torque against that produces
~8300 rad/s^2, exploding joint velocity past 100 rad/s within a single
0.002s timestep. Caught by observing that even a plain, already-validated
Phase-2 `JointPositionController` (holding a fixed pose, zero gravity, zero
contacts) diverged on this new fixture — ruled out contacts (`ncon=0`
throughout, checked directly), ruled out DiffIK/OSC-specific logic (same
divergence with vanilla joint-space PD), and confirmed via direct
measurement (`mj_forward` + `d.qM`) that the segment's mass-matrix entry at
the hinge was ~0.006. Fixed by increasing segment masses (upper arm
0.5→1.5 kg, forearm 0.4→1.0 kg) and reducing `forcerange` to `-10 10`,
giving a saturated acceleration in the tens of rad/s^2 — physically sane.
Lesson for any future MJX test fixture: MuJoCo's auto-computed inertia for
thin capsules is much smaller than intuition suggests; always sanity-check
`d.qM` against the intended actuator `forcerange` before trusting a new
fixture's dynamics.

**Found and characterized (not a bug): DiffIK settles into a genuine
bounded steady-state oscillation on this fixture that OSC does not.**
After both bugs above were fixed, DiffIK's convergence tests still showed
non-monotonic, persistently oscillating position error (observed range
roughly 1-25 mm depending on gains/torque limits/target size) that did
**not** improve with more iterations, higher `k_ik`, higher tracking `kd`,
or higher torque limits — every one of those "should help" knobs either did
nothing or made it worse. Isolated the cause via a from-scratch pure-
kinematic replay of the DiffIK recursion (bypassing physics entirely,
qpos set directly from `dq*ctrl_dt` each step): the recursion itself
converges smoothly and monotonically to the target with no oscillation
whatsoever. The oscillation therefore lives entirely in the interaction
between the kinematic reference (regenerated every step with no
target-velocity term) and DiffIK's final tracking stage, a per-joint
**diagonal** PD — which, unlike OSC's mass-matrix-aware impedance law,
cannot fully damp the coupled inter-joint oscillation mode transmitted
through this fixture's shared spine dofs. Confirmed independent of target
magnitude: even a 2.4 cm target (vs the usual ~10-30 cm) shows the same
bounded oscillation. This is a genuine, well-known architectural trade-off
of "kinematic IK + decentralized joint PD" vs OSC (it is literally the
reason operational-space control was developed) — not a defect to keep
chasing with gain tuning.
- **Test methodology change**: convergence tests now measure the **max
  error over a trailing window** (last 100 of N controller updates) rather
  than a single final-step snapshot, which is sensitive to oscillation
  phase and can pass or fail near-arbitrarily depending on exact iteration
  count (`tests/test_task_space.py::_rollout_max_errors`).
- **DiffIK tolerances are looser than OSC's** (position 25 mm vs 15 mm;
  orientation 0.12 rad vs 0.06 rad) to reflect DiffIK's real, bounded
  precision on a dynamically-coupled system, while OSC's tighter tolerances
  reflect its demonstrated true-fixed-point convergence (empirically
  sub-mm / sub-10 mrad in isolation). Anyone deploying DiffIK on a system
  with significant inter-joint dynamic coupling should expect this
  precision gap; OSC is the better choice when tight steady-state accuracy
  matters more than DiffIK's lower per-step cost.

**G1 hands-off for Phase 3.** Task-space tests use a purpose-built 8-DoF
two-arm fixture (`tests/fixtures_arm.py`) rather than G1, specifically so
multi-effector priority stacking and same-level Jacobian coupling could be
tested cheaply and with genuine dynamic interaction (shared spine dofs
couple both arms and a torso task). G1 gets one lightweight, non-tight-
tolerance smoke test per controller type (`test_g1_task_space_smoke`) —
finite state, torques within limits, error strictly decreasing — deferred
tight-tolerance G1 task-space convergence testing to Phase 4 reference
tasks, where a real reward-driven task provides a more meaningful
acceptance bar than an arbitrary open-loop target.

## Phase 2 (2026-07-19)

**G1 joint-position gains ported verbatim from the Menagerie servos.**
`configs/g1.py::g1_control_config`: kp=75 (hips/knees/waist/shoulders/
elbows), kp=20 (ankles/wrists), kd=2 — the hardware-validated values the
MJX scene shipped inside its `<position>` actuators, now applied by our
software PD at physics rate (ctrl_decimation=1). The explicit-vs-implicit
damping caveat from D4 did not bite at dt=0.004: the zero-action hold-pose
smoke is stable under gravity. `action_scale=0.5` rad (joint_position),
velocity/torque scaffolding defaults (4 rad/s, 0.25 of limit) are config
values to be tuned per task, not physics claims.

**Effective gains live in ControllerState (DR hook) — honored uniformly
across all three joint-space modes.** `reset(robot, model, data, gain_scale)`
stores `kp_eff = kp * gain_scale` (position/velocity) so per-env PD-gain
randomization composes with in-graph auto-reset (the merged state carries
the resampled gains). `JointTorqueController` stores `gain_scale` in
`TorqueState` and multiplies it into `tau` in `compute_torques` — DESIGN.md
§7's `actuator_gain` DR field is documented as a generic "PD gain
multiplier (controller-side!)" consumed via `Controller.reset`, not a
position-only concept, so torque mode must not silently drop it (caught by
adversarial review: an earlier draft discarded `gain_scale` in torque mode
with no warning — the exact silent-DR-degradation class the sim-to-real
rules exist to prevent).

**`make_controller` takes `physics_dt` — DESIGN.md §5.2 amended to match.**
`ctrl_dt = physics_dt * ctrl_decimation` is needed at construction (integrator/
filter coefficients are static), and nothing upstream of the registry has
both `ctrl_decimation` (in `ControlConfig`) and `physics_dt` (in `SimConfig`)
already combined. The Env constructor (Phase 4) is the sole caller and will
pass `SimConfig.physics_dt` directly, so the two values cannot drift apart
by construction; DESIGN.md's originally-documented 2-arg signature was
adjusted rather than silently diverging from it.

**Anti-windup: integrate-then-clamp** on the velocity-error integral
(`clip(int + e*ctrl_dt, ±int_limit)`); integrator uses ctrl_dt, never
physics or policy dt (three-rate rule).

**`filter_cutoff_hz` validated at construction.** `0.0` is not `None` and
would silently freeze `JointPositionController`'s target forever (the filter
runs with coefficient 0); a negative value diverges geometrically. Both are
now a hard `ValueError` at controller construction rather than a silent dead
or exploding controller (caught by adversarial review).

**Test-fixture lesson recorded: MJCF defaults to DEGREES.**
The pendulum fixture initially omitted `<compiler angle="radian"/>`, so
`range="-1.5 1.5"` compiled to ±1.5° and three controller tests "failed"
while the controllers were exactly correct (PD converged to the clamped
target to 5 decimal places). Any project-authored MJCF must set
`angle="radian"` explicitly; the fixture now documents this inline.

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
