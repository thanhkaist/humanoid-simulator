# DECISIONS.md

Research-relevant design choices and their rationale. Newest first within
each phase. See DESIGN.md for the full architecture.

## Grasp follow-on (2026-07-20, in progress)

Not a numbered phase (user: "proceed with phase 5, add grasp after complete
phase 5") — the reference task DESIGN.md sec 10b defers from `reach.py`
("table + box grasp variant... follows immediately after reach").

**G1-with-hands torque variant** (`robots/g1/make_hands_torque_variant.py`,
`configs/g1_hands.py`): position servos -> pure torque motors (D4 pattern),
palm sites + fingertip touch sensors (thumb_2/middle_1/index_1, both hands),
4 shoulder self-collision cylinders -> capsules (`impl='jax'` has no
CYLINDER-MESH collision support), and the "stand" keyframe's thumb joints
clipped back inside their own declared range (upstream Menagerie authoring
overshoot, ~0.003 rad).

**Self-collision pruning is required for `impl='jax'` to be tractable at
all.** With full self-collision active, `mjx.forward`'s first JIT compile
took over two hours (killed twice, never observed to finish). Root-caused
via instrumented probes to whole-body self-collision pair count, not
contact dynamics. Fixed by disabling `contype`/`conaffinity` for every
collision-class geom NOT on a foot/ankle body (ground contact, needed for
standing/locomotion) or a hand/wrist body (grasp contact) — of the
model's 51 collision-class geoms, 28 stay active, 23 pruned (adversarial
review caught an earlier draft of this entry conflating the pruned count
with a mixed visual+collision mesh-geom total, ~86, giving a wrong "~58
pruned"; the script's own printed `n_disabled` is authoritative). The same
build+forward now completes in ~15 minutes end-to-end (still slow relative
to the no-hands G1, but tractable for iteration). None of the pruned pairs
(e.g. elbow-vs-torso) are reward/termination-relevant for any task this
asset serves.

**Real bug found and fixed in `Robot.build` (`robots/robot.py`) — a core
abstraction shared by every task, not grasp-specific.** Building the grasp
scene (`robots/g1/menagerie/scene_hands_grasp.xml`: table + free-jointed
box) surfaced two problems `reach.py`'s contact-free v1 never exercised:

1. The joint-coverage check ("every model joint is the root or canonical")
   hard-rejected the box's free joint as an unaccounted-for model joint —
   `Robot`/`RobotConfig` had no concept of a non-robot scene object at all.
   Fixed by adding `RobotConfig.extra_joint_names`: joints explicitly
   declared as belonging to a scene object, excluded from canonical
   ordering/actuator mapping/default_pose but counted in the coverage and
   `nq`/`nv` arithmetic checks (computed per-joint-type via
   `_JOINT_QPOS_SIZE`/`_JOINT_DOF_SIZE`, not hardcoded to free-joint sizes,
   so a hinge- or ball-jointed scene object would also be handled correctly).
2. **More serious**: when `default_pose` is a keyframe name, `Robot.build`
   used to replace the entire `default_qpos` array with the keyframe's raw
   `m.keyframe(name).qpos` wholesale. MuJoCo compile-time-pads a keyframe
   authored for a smaller model (here, "stand" was authored before the box
   existed) with zeros (position) / identity quaternion for any DOFs added
   later — confirmed empirically, not assumed. Wholesale replacement would
   therefore have silently reset the grasp box to world-origin (colliding
   with the floor/robot) on every single env reset, since `default_qpos` is
   broadcast to initialize `data.qpos` in full. Fixed: the keyframe now only
   overwrites the robot's own qpos slots (canonical joints via `q_adr`, plus
   the free-base root's 7-value block if `root_joint` is set) — any
   `extra_joint_names` keep their MJCF-authored `qpos0` pose (the box's
   `<body pos=".. .. ..">` in the scene file) untouched. Verified
   behaviorally identical for every existing robot config (none use
   `extra_joint_names`, so the keyframe still covers 100% of `default_qpos`
   for them) — confirmed via the full test suite (102 passed, 0 regressions)
   plus 4 new targeted tests in `tests/test_robot_build.py`.

**Scene design** (`robots/g1/menagerie/scene_hands_grasp.xml`): kept in
`menagerie/`, not `robots/g1/` as DESIGN.md's sketch suggested — MuJoCo
resolves an included file's own `<compiler meshdir>` relative to the
OUTERMOST file's directory once an `<include>` chain crosses a directory
boundary, which broke mesh loading for a two-level nested include
(`robots/g1/scene_hands.xml` -> `menagerie/scene_with_hands_torque.xml` ->
`g1_with_hands_torque.xml`); same-directory nesting (as used everywhere
else in `menagerie/`) has no such issue, so the grasp scene lives alongside
what it includes instead. Table: a single solid box (no legs), top surface
at z=0.5 (below the ~0.79m standing pelvis height, within right-arm reach
when the shoulder/elbow extend forward+down) — one geom is enough for
support/contact purposes, no need for a multi-part table model. Object: a
6cm, 150g free-jointed box, within the hand's ~1.4-2.45 N*m finger torque
budget; `condim=4` (+torsional friction) so a pinch grasp resists spinning
in-hand, standard practice for small manipulated objects.

**`envs/manipulation/grasp.py`: right-hand picks up the box.** Single-hand
(right) v1, same floating-base deviation `reach.py` already flags (avoids a
third G1 scene/Robot variant). Command holds only `initial_object_z` (the
`+lift` reward's baseline) — no per-step resampling, unlike `reach.py`'s
goal; grasp doesn't need a moving target. Rewards: `+lift` (fraction of
`lift_height` gained above spawn, clipped to `[0, 1]`), `+grasp_contact`
(fraction of 3 right-hand fingertip sensors currently in contact),
`-action_rate`, `-joint_vel` (reused from `rewards/regularizers.py`).
Termination: robot fall (reused from `reach.py`/locomotion) OR object z
below `min_object_height=0.3` (well under the table's z=0.5 surface — fires
only on a genuine drop, never on normal lift/settle motion).

**Reward-hacking guards (CLAUDE.md: "if a term is trivially exploitable,
say so"), caught by dedicated tests before adversarial review even ran:**
1. `+lift` is GATED on `>= min_grasp_contacts` (2 of 3) fingertip sensors
   active. `test_lift_reward_gated_off_without_contact` /
   `..._with_insufficient_contact` (1 of 3 sensors, still gated off) assert
   this directly.
2. `+lift`'s fraction is clipped to `[0, 1]` — flinging the object far
   above `lift_height` must not earn unbounded reward.
   `test_lift_reward_clipped_above_lift_height` asserts a 10x-lift_height
   state still returns exactly 1.0.
3. Grasp reward/gate logic reads ONLY the 3 right-hand sensors
   (`GraspConfig.contact_sensors`), never `robot.contact_flags` (which
   would cover both hands via `RobotConfig.contact_sensors`) — a v1
   single-hand task must not reward an incidental LEFT-hand touch.
   `test_grasp_contact_reward_ignores_left_hand` asserts this.

**Adversarial review (Workflow tool, 4 lenses — control math/JAX semantics,
CLAUDE.md non-negotiables, DESIGN.md contract fidelity, and a dedicated
reward-hacking lens — each finding independently verified by 3 skeptics):
9 raw findings, 7 confirmed, 2 rejected; all 7 fixed or documented.**
1. **High.** `g1_hands_control_config`'s `kd` tuple (`configs/g1_hands.py`)
   was a flat `(2.0,)*29 + (0.2,)*14` split, silently misaligned against
   `G1_HANDS_JOINT_NAMES`'s actual per-arm interleaving (each arm's 7 hand
   joints sit immediately after that arm's own 7 joints, not after all 4
   limbs' worth of body joints). This gave 14 of 43 joints the wrong
   damping — notably a 10x-underdamped right arm (the joints the grasp task
   actually drives) and a 10x-overdamped left hand — silently, since both
   tuples are length 43 (no shape error) and no existing test asserts
   per-joint gain values. `kp` two lines above was already built with the
   correct per-segment interleaving; `kd` now mirrors it exactly
   (`kd_leg`/`kd_arm`/`kd_hand` segments, same concatenation order as `kp`).
2. **High** (the review's most important finding). The `>= min_grasp_
   contacts` fingertip-touch gate cannot distinguish "touching the grasp
   object" from "touching anything else in the sensor's zone" — MuJoCo
   `<touch>` sensors are zone-based, not geom-pair specific (matches
   DESIGN.md's own contract: task-facing contact data comes only from
   touch/force sensors, never raw contact-pair introspection, so a
   geom-identity-aware fix would be an explicit architectural deviation,
   not attempted here). Two concrete exploits were verified reachable: (a)
   curling a hand's 3 sensor-bearing fingertip links against EACH OTHER —
   they're separate kinematic chains, not parent-child, so MuJoCo doesn't
   auto-exclude their mutual contact — satisfies the gate with nothing in
   hand; (b) resting a fingertip on the TABLE, which sits at the same
   height as the object, also satisfies it. (a) is now closed structurally:
   `scene_hands_grasp.xml` adds `<contact><exclude>` for each hand's 3
   fingertip-link pairs (6 total), making that self-contact physically
   impossible to generate, not just discouraged. (b) is NOT closed — object
   and table are geometrically coincident, so a proximity-based Task-layer
   patch would also be defeated by a policy positioned near the object
   without touching it; a real fix needs either a dedicated per-object
   contact-force sensor and/or a DESIGN.md-level decision to permit
   geom-pair introspection, both out of scope for this pass. Documented
   as an accepted, flagged v1 limitation in `lift_fn`/`grasp_contact_fn`'s
   docstrings rather than silently left implicit.
3. **Low**, documentation accuracy (already applied above): the
   self-collision-pruning paragraph's "~58 pruned" was a cross-population
   subtraction error (visual+collision mesh-geom total minus collision-only
   kept count); corrected to the script's own reported 23.
4. **Low**, documentation accuracy: `lift_fn`'s original docstring cited a
   "forearm" shove exploit that the asset's OWN self-collision pruning
   already makes physically impossible (every geom between shoulder and
   wrist has `contype=conaffinity=0`; only palm/wrist and hand-region
   geoms can contact anything) — corrected to palm/wrist only (see finding
   2's docstring update above).
5. **Low**, documentation accuracy: this section's original framing
   ("caught by dedicated tests ... before adversarial review even ran")
   overstated how adversarially verified the contact gate was — every
   supporting test synthesizes sensor readings via a test-only `_set_sensor`
   helper that writes directly into `data.sensordata`, never exercising
   real MuJoCo contact resolution, so the suite could prove the gating
   ARITHMETIC correct but never that a sensor reading implies genuine
   object contact (exactly finding 2's gap). Rephrased above to make that
   scope explicit.

Two findings were reviewed and rejected (not fixed): a missing inline
orientation-convention reminder in `object_in_torso` (the pattern is
already established/consistent with `reach.py`'s equivalent term), and a
claim that `+grasp_contact`'s ungated per-step reward creates "no pressure
to progress to lifting" under the reference equal-weight test scheme (a
training-dynamics judgment call, not a code defect — real weight tuning is
explicitly out of scope for this reference-task scaffolding, same as
`g1_hands_control_config`'s already-flagged unvalidated finger gains).

**Real bug found while writing the first version of these tests (in the
tests, not `grasp.py` itself): a stale-forward-kinematics trap.** Directly
editing `data.qpos` to simulate "the object is higher" and then reading
`robot.body_pose(data, "grasp_object")` (which reads `xpos`/`xquat`, i.e.
forward-kinematics output, not a raw qpos slice) silently returns the OLD
position — exactly the pitfall `Robot.nominal_site_pos`'s docstring already
warns about ("Task.reset only edits qpos/qvel; the ENV calls sim.forward
afterwards"). This produced 3 outright test failures AND 2 false-positive
passes (tests that "passed" only because the stale value happened to
coincide with the expected no-op case, not because the gating logic was
exercised). Fixed by injecting `xpos` directly via a test-only
`_set_object_z` helper instead of round-tripping through qpos — correct
because it tests the reward/termination functions' own logic in isolation,
which is all these tests need (kinematics correctness is proven separately
by `env.reset` actually succeeding).

**`test_smoke.py::test_smoke_grasp` is skipped by default (`RUN_GRASP_SMOKE=1`
opts in) — a testing-infrastructure decision, not a grasp.py bug.** `env.step`'s
first JIT compile for the grasp scene (43-DoF hands + table + box) is
expensive under `impl='jax'` (the same contact-resolution cost documented
above for `env.reset`), and on this shared dev host it has intermittently
failed with `LLVM compilation error: Cannot allocate memory` / `Unable to
allocate section memory!` — sometimes as a catchable exception, once as a
full `Fatal Python error: Aborted` that killed the entire pytest process
mid-suite. Root-caused to system-wide virtual-memory overcommit from other
tenants' concurrent jobs on this host: `/proc/meminfo` showed
`Committed_AS` at ~248GB against a `CommitLimit` of ~127GB (`vm.overcommit_
memory=0`, heuristic mode) — i.e. the whole machine, not just this process,
was already ~2x over its nominal commit limit, so any process's large new
mmap request (LLVM's JIT code-section allocation) could get refused
regardless of `free -h` showing headroom. `env.reset` succeeded reliably
across every attempt (confirming the DR/reset logic is correct); only
`env.step`'s larger fused compile tripped this. Since a full process abort
corrupts an entire pytest run's results (not just one test), the smoke
test is opt-in rather than run unconditionally; `tests/test_grasp_task.py`
covers the same reward/termination/reset logic eagerly (no full-step
compile needed) and runs unconditionally as the routine regression check.
Retry this smoke test on a quieter host/CI runner before relying on it.

Grasp reference task complete: scene, robot config, task, tests (14 new:
4 in `test_robot_build.py`, 10 in `test_grasp_task.py`), full suite green
(112 passed, 1 skipped by design, 2 deselected pre-existing jacobian
tests). Adversarial review pending before commit+push.

## Phase 5 (2026-07-20)

**Adversarial review (Workflow tool, 4 lenses — control math/JAX semantics,
CLAUDE.md non-negotiables, DESIGN.md contract fidelity, and a dedicated
DR/push-correctness lens — each finding independently verified by 3
skeptics): 6 of 6 raw findings confirmed real; all 6 fixed.**
1. `RandomizationConfig.enable=False` (the documented master switch) did
   not actually gate push randomization: `sample_dr_state` passed only the
   nested `PushConfig` to `sample_push_schedule`, which checked only its
   own `.enable` — so `RandomizationConfig(enable=False, push=PushConfig
   (enable=True))` silently still applied real pushes every episode,
   contradicting the module's own documented contract. Fixed with
   `effective_push_config(cfg)`: returns `cfg.push` unchanged if the
   master switch is on, else a copy with `enable` forced false. Used
   everywhere push config is read (`sample_dr_state`, `Env.__init__`'s
   root-joint check, `Env.step`'s reschedule call).
2. `apply_push` sliced/wrote `data.qvel` at `robot.root_v_adr` with no
   fixed-base guard, unlike every other root accessor on `Robot`. Since
   `Env.step` calls `apply_push` unconditionally every step (regardless of
   whether push is enabled for that task), the fix could not simply
   raise like `Robot`'s other accessors do — that would break every
   fixed-base-robot task with push disabled (the default/common case).
   Fixed: `apply_push` returns `data` unchanged when `robot.root_v_adr < 0`
   — safe for the common case, and now also safe for a direct caller
   (e.g. a test) that bypasses `Env.__init__`'s construction-time check.
3. `scripts/benchmark.py`'s warmup call used a truncated, differently-
   shaped actions array (`actions[:warmup_steps]`) than the timed call
   (`actions`) — since `jax.jit` caches compilation by argument shape, the
   "timed" call was **also** compiling from scratch, contaminating every
   reported throughput number with compile time the warmup was supposed to
   exclude. Fixed by warming up with the exact same full-length `actions`
   array used for the timed call (dropping the now-pointless
   `warmup_steps` parameter entirely) — the second call is then a pure
   jit cache hit.
4. No validation rejected a physically-invalid `RangeCfg` for any of the
   6 multiplicative model fields or `actuator_gain` — e.g. `RangeCfg
   (-0.2, 1.2)` for `body_mass` silently produces negative mass ~14% of
   samples, with no error, anywhere from config construction through a
   jitted step. Added `RangeCfg.__post_init__` (generic `low <= high`,
   applies to every use including the additive `qpos0_offset`) and
   `validate_randomization_config` (multiplicative-field-specific: `low`
   must be `> 0`), called from `Env.__init__` — fail loudly at
   construction, never silently downstream, matching every other config
   validation in this codebase.
5. Neither locomotion reference task exposed `ctx.dr.model_fields` as a
   privileged observation, contradicting DESIGN.md sec 10(a)'s explicit
   spec ("DR params (mass/friction multipliers from `ctx.dr.model_fields`)"
   is a listed privileged locomotion observation) — the critic never saw
   the sampled physical-randomization values despite them being computed
   every step. Rather than patching two tasks (and leaving every *future*
   task exposed to the same easy-to-forget gap), this is now attached
   generically by `Env.__init__` itself whenever `dr_field_names(cfg.
   randomization)` is non-empty: a new `dr_model_fields_size(robot,
   field_names)` helper computes the flattened width from `robot.mj_model
   .nbody`/`.ngeom`/`.nv`/`.nq`, and a closure concatenates whichever
   fields are configured, in the same sorted order `sample_model_fields`
   uses. This is purely a function of `robot` + config, never task-
   specific, so no task needs to know about it at all — the "a task forgot
   to expose this" bug class is now structurally impossible.

**Real bug found: `MjxSim.make_data`/`init_data` always forwarded against
`self.nominal_model`, even when DR fields were configured — invisible until
Phase 5 actually enabled non-trivial DR.** Both call `self.forward(self.
nominal_model, data)` internally to make freshly-created data self-
consistent; `forward()` routes through `jax.vmap(_one, in_axes=(self.
_model_axes, 0))`, and once any field is actually randomized `self.
_model_axes` marks that field's axis as batched (`0`) — but the NOMINAL
model's leaves are genuinely unbatched, so vmap tried to iterate a
`(nbody,)`-shaped `body_mass` as if its axis-0 were the batch dimension,
crashing with a shape mismatch against the real `(B,)` batch size. Every
Phase 1-4 caller passed `dr_fields=()` (DR was always inert), so `self.
_model_axes` was always `None` and `in_axes=None` broadcasts happily
regardless of what model is passed — the bug was real from Phase 1 but
structurally unreachable until Phase 5 built a caller that actually enables
DR. Fixed with a dedicated `MjxSim._forward_nominal` that always uses
`in_axes=(None, 0)` explicitly, independent of `self._model_axes` — correct
because `make_data`/`init_data` intentionally produce a pre-DR baseline (the
caller binds DR and re-forwards against the ACTIVE model afterward, exactly
as `Env.reset`/`Env.step`'s auto-reset already did). No caller signature
changed; the fix is entirely internal to `sim/mjx_sim.py`.

**Testing lesson (cost real time this phase, worth recording): call
`jax.jit(env.step)`/`jax.jit(env.reset)` before looping, never `env.step`
directly in a raw Python loop.** Every existing caller (the Gymnasium
adapters, `train_collector.py`, now `scripts/benchmark.py`) already does
this, but a batch of new Phase-5 tests initially didn't, and looping
`env.step` eagerly 10-60 times triggered repeated, uncached re-tracing of
the whole step graph — which, combined with this session's heavily
contended shared host, manifested as intermittent but reproducible XLA/LLVM
compilation crashes (`Cannot allocate memory`, `Fatal Python error:
Aborted`) that looked at first like a real hang or a memory-pressure
problem in the push/DR logic itself. It was neither: wrapping the exact
same test bodies in `jax.jit(env.step)` made them pass reliably in ~1/20th
the wall-clock time. Any future test that calls `env.step`/`env.reset` more
than once in a loop must jit-wrap first.

**Domain-randomization sampling semantics (`randomization/model_dr.py`):
6 of 7 whitelisted `mjx.Model` fields are MULTIPLICATIVE around nominal;
`qpos0_offset` is ADDITIVE and touches only the canonical actuated joints.**
`body_mass`, `body_inertia`, `geom_friction`, `dof_damping`, `dof_armature`,
`dof_frictionloss` each get an independent per-(env, leaf-element) uniform
multiplier — matching common practice (e.g. Isaac Gym-style per-link mass/
friction scaling) and preserving sign/physical-plausibility for free by
construction (a multiplier can't flip a positive mass negative the way an
unbounded additive offset could). `qpos0_offset` is additive because it
represents a joint-zero-calibration error (the standard "actuated-joint
offset" DR term in the legged-RL literature), NOT a re-spawn-pose
randomization (that's already the reference tasks' own `joint_init_noise`);
critically, the offset is applied only via `robot.q_adr` (the canonical
actuated joints), never to a free-joint's position+quaternion block, since
naively adding to a quaternion's components would denormalize it and
silently corrupt every downstream orientation computation.

**Push mechanism ships `velocity_kick` only; the design's optional
`force_window` mode is explicitly deferred, not silently dropped.**
`velocity_kick` (an instantaneous `qvel[root_lin] += push_vel` at a
resampled, recurring per-episode schedule) needed no change to `Env.step`'s
existing scan structure — applied once before the controller-update scan
begins, using only `EnvState`-level data. `force_window` (a sustained
`xfrc_applied` force held for a sampled duration) would need `PushState`
threaded through the INNER `ctrl_update`/`phys_step` `lax.scan` carries (to
decrement `steps_left` and write `xfrc_applied` every physics substep) — a
materially larger structural change to the step graph for a mode the design
itself marks optional. `PushState.steps_left` is kept in the pytree shape
(always zero) so adding `force_window` later needs no `EnvState` schema
change, only new logic consuming the field that's already there.

**`dr_field_names(cfg)` / `MjxSim.dr_fields` construction-time
cross-check.** `MjxSim.bind()` requires its `dr_values` key set to exactly
equal the `dr_fields` tuple fixed at `MjxSim.__init__` (changing WHICH
fields are randomized is a reconfiguration that recompiles the vmap
in_axes spec — DESIGN.md sec 7). Left alone, a config/sim mismatch would
only surface as a `ValueError` deep inside the first `bind()` call at
`env.reset()`/`env.step()`, pointing at the symptom rather than the cause.
`Env.__init__` now computes `dr_field_names(cfg.randomization)` and
compares it against `sim.dr_fields` (newly public, was private
`_dr_fields`) at construction, raising a clear, actionable error
immediately — the same "fail loudly at construction" pattern used
throughout Phases 2-4 for config validation.

**`info["contact_capacity"]` is now unconditionally present in
`Env.step`'s info dict** (`self.sim.contact_capacity_used(data)`), closing
a Phase-4 gap: DESIGN.md sec 3/7 says MjxSim "surfaces it in info
unconditionally," but Phase 4's `Env.step` never actually read this
accessor. Currently always `None` in practice (`impl='jax'`, all `Env`
supports until the warp auto-reset-merge gap closes — DECISIONS.md,
Phase 4), but the plumbing is correct now and needs no further change once
warp support lands.

**Contact-capacity saturation is tested directly against `MjxSim`, not
through a full `Env` rollout.** DESIGN.md sec 11's Phase-5 test plan wants
an intentionally undersized `naconmax` scene proving overflow surfaces in
`info`, but that requires `impl='warp'`, which `Env` currently rejects at
construction (Phase 4). Testing `sim.contact_capacity_used()` directly
(a free-falling-sphere scene, `naconmax` smaller than the batch size,
`@pytest.mark.gpu`, skips cleanly without a GPU) exercises the actual
mechanism DESIGN.md cares about without waiting on the warp-Env gap; the
full Env-level integration test is deferred to whichever phase closes that
gap.

**`scripts/benchmark.py` is scoped to `impl='jax'` only this phase** (the
only backend `Env` currently supports); warp-backend Env-level throughput
numbers remain blocked by the same gap. Its `results.jsonl`/`baselines/`
schema (env-steps/policy-steps per sec, task/control/batch/preset keys) is
deliberately different from Phase 1's raw-`sim.step` bake-off schema
(env-steps/sec only, no Env/task concept yet) — both coexist as separate
lines in the same JSONL files by design (JSONL has no per-file schema
requirement), and `compare_to_baseline` matching on `task`/`control`/
`batch` naturally ignores Phase-1-shaped lines that lack those keys.
Promoting a `results.jsonl` run into `baselines/<device>.jsonl` remains a
manual, PR-level decision (per DESIGN.md sec 12), not automatic.

**`RandomizationConfig.push` nests under `RandomizationConfig` (matching
DESIGN.md's sketch exactly); `LatencyConfig` stays a top-level `EnvConfig`
sibling (NOT nested under `RandomizationConfig`, diverging from DESIGN.md's
sketch) — a deliberate, Phase-4-inherited choice, not an oversight.**
Pushes are unambiguously a domain-randomization technique; latency/
observation-noise are sensor/actuation artifacts orthogonal to physical-
parameter randomization, and Phase 4 already shipped `obs_noise_enable`/
`latency` as `EnvConfig` siblings before `RandomizationConfig.push` existed
— restructuring `latency`'s placement now would be pure churn for zero
behavioral benefit.

## Phase 4 (2026-07-19)

**Test-suite performance note (not a Phase-4 bug): `test_g1_site_jacobian_vs_fd`
(Phase 3, unchanged) takes ~35-60 minutes wall-clock, not because it's
broken but because its finite-difference loop calls `MjxSim.forward`
directly, ~70 times, with no enclosing `jax.jit`.** `MjxSim.forward`/
`site_jacobian`/`mass_matrix` are plain `jax.vmap`-wrapped methods, never
`@jax.jit`-decorated themselves — in the real Env path they're absorbed
into the adapters'/`train_collector.py`'s outer `jax.jit(env.reset)`/
`jax.jit(env.step)` and compiled once; this FD test instead calls
`sim.forward` in a raw Python loop, so every call re-dispatches G1's full
physics pass (kinematics + collision + constraint solve) eagerly with no
fusion/caching. Discovered while investigating an apparent hang during
adversarial-review test verification (instrumented a standalone probe
script, confirmed steady ~100s/call with correct results, no actual stall,
no memory/IO pressure — `robot.site_jacobian` itself, a much smaller
computation, took 1.7s). Not fixed here (test is correct, unrelated to this
phase's diff, and CI-worthiness of a faster jitted variant is a test-suite
maintenance task, not a Phase-4 deliverable) — flagged for whoever next
touches `tests/test_task_space.py` to consider wrapping the FD loop's
`sim.forward` calls in `jax.jit` for a faster CI suite.

**Adversarial review (Workflow tool, 4 lenses — control math/JAX semantics,
CLAUDE.md non-negotiables, DESIGN.md contract fidelity, reward-hacking —
each finding independently verified by 3 skeptics): 13 of 13 raw findings
confirmed real; 12 fixed, 1 documented (not structurally changed).** Fixed:
1. `envs/manipulation/reach.py::_sample_state`/`update` read the reach
   workspace's "rest position" anchor via `robot.site_pose(data, cfg.site)
   [0, :3]` — batch row 0 only (every other env's mid-episode resampled
   goal was silently anchored to env 0's arbitrary hand position, a
   batch-independence violation), AND on data that was just qpos-edited but
   not yet `forward()`-ed (a `Task` structurally cannot call `sim.forward`;
   the value read was stale kinematics from *before* the write). Fixed by
   adding `Robot.nominal_site_pos(name)`: each `ee_sites` site's world
   position at `default_qpos`, precomputed once at `Robot.build()` via
   plain-MuJoCo `mj_kinematics` (host-side, never re-run) — a fixed anchor
   that needs no live `data` at all, closing both bugs at once and matching
   the task's own stated intent ("near its resting position") more
   literally than either buggy attempt did.
2. `envs/obs_spec.py::compute`/`_apply_noise` passed the (B,)-shaped
   per-env `noise_key` straight into `jax.random.fold_in`/`normal`/`uniform`
   with no `jax.vmap` — a hard crash the first time any task actually
   enables observation noise (dormant only because no reference task sets
   `NoiseConfig` on a term yet). Fixed by vmapping every sampling call over
   the batched key, matching the pattern already used correctly everywhere
   else keyed per-env state is consumed. Relatedly, both cold `Env.reset()`
   and every in-graph auto-reset computed the new episode's first
   observation with `noise_key=None` instead of a real `OBS_NOISE` key —
   fixed by deriving one via `step_key(..., episode, step=0)` exactly like
   every other per-episode stream, gated on `cfg.obs_noise_enable`.
3. `LatencyState.obs_delay`/`act_delay` were hardcoded to zero at every
   reset regardless of `LatencyConfig.obs_delay_range`/`act_delay_range` —
   the config knobs existed but nothing ever sampled from them (unlike
   `DRState`'s fields, which are genuinely shape-only-by-design with a
   documented Phase-5 hook). Added `sample_latency_delays` (`envs/
   latency.py`), wired into both reset paths using the same `DOMAIN_
   RANDOMIZATION`-stream key already drawn for `sample_gain_scale` (folded
   with a distinguishing tag for stream isolation). With the Phase-4 default
   `(0, 0)` range this is behaviorally identical to before — the knob just
   isn't dead anymore if a task ever sets a nonzero range.
4. `GymnasiumVectorAdapter.reset(seed=...)` silently had no effect: `Env.
   reset` discards its `rng` argument by design (every PRNG stream derives
   from `EnvConfig.seed`, fixed at construction, never from an ad-hoc reset
   key). A Gymnasium-API caller doing a seed-sweep via `adapter.reset(seed=
   s)` got bit-identical trajectories for every `s`, silently. This is a
   real architectural constraint (per-call reseeding would require the seed
   to be a *traced* input to a jitted graph, not a Python-level closure
   value) rather than a one-line bug, so the fix is to fail loudly instead
   of silently ignoring it: `reset(seed=...)` now raises, directing callers
   to construct a new `Env`/adapter with the desired `SeedConfig`.
5. `ReachConfig`'s goal-orientation sampling half-range (`±0.3` rad) was a
   literal inside `_sample_goal` instead of a config field (CLAUDE.md: "no
   magic numbers"). Added `ReachConfig.goal_ori_range: float = 0.3`.
6. `last_action` `ObsTerm`s in all three tasks declared size `robot.nu`,
   but `ctx.last_action` is actually `Controller.action_size` — equal for
   joint-space controllers (coincidentally masking the bug) but NOT for
   `diff_ik`/`osc` (task-space dims, e.g. 6 for one pose task), which both
   `manipulation_reach` and `loco_manipulation_walk_hold` support and
   `test_smoke.py` exercises. `ObsSpec.deployable_size`/the Gymnasium
   adapter's declared observation-space shape would silently desync from
   the real concatenated array width. Fixed by widening the `Task.obs_terms`
   Protocol to `obs_terms(self, robot, action_size)` (called from `Env.
   __init__` after the controller is built, so `action_size` is already
   known) and sizing `last_action` from it instead of `robot.nu`.
7. **Reward-hacking, `feet_air_time` gate:** gated on the norm of the FULL
   `[vx, vy, yaw_rate]` command instead of translational velocity only, so
   a pure-yaw command (vx=vy=0, yaw_rate sampled independently every
   resample) alone opened the gate — farmable by taking showy in-place hops
   while spinning, with zero commanded translation. Fixed in both
   `locomotion/velocity_track.py` and `loco_manipulation/walk_hold.py` to
   gate on `command.velocity[:, :2]`'s norm only.
8. **Reward-hacking, `reach` success/hold-streak dodge:** `hold_steps`
   reset to `0` on every step the effector was outside tolerance, so a
   policy could dodge in and out of the tolerance zone to keep collecting
   `success_bonus` at the CURRENT (already-solved) goal indefinitely without
   ever accumulating the consecutive streak needed to trigger resampling
   onto a new, possibly-harder goal. Fixed: `hold_steps` is now monotonic
   (never decreases within a goal's lifetime; resets only when the goal
   actually changes), removing the incentive to dodge.
9. **Reward-hacking, sign safety:** nothing structurally distinguished a
   reward term from a penalty (magnitude-only) term, and `scripts/
   train_collector.py`'s demo weight dict assigned a uniform `+1.0` to
   every registered term — silently turning every documented penalty
   (torque, action-rate, vertical bounce, wobble, joint-limit proximity,
   joint-vel, hand-vel) into a *reward* for more of that behavior, with no
   error. Added `RewardTerm.penalty: bool = False`; `RewardManager` now
   rejects a positive weight on a `penalty=True` term and a negative weight
   on a `penalty=False` term. All regularizer-sourced terms across the
   three tasks are now marked `penalty=True`; `train_collector.py` derives
   its default weight sign from the flag instead of a blanket `+1.0`.

**Documented, not changed: `loco_manipulation_walk_hold`'s hand-tracking and
locomotion reward families are summed with no coupling** (adversarial
review, reward-hacking lens). A policy could in principle max out hand-
tracking + most regularizers by freezing posture and under-weighting the
velocity command, since nothing makes "hold" success contingent on "walk"
success. This is standard practice for additively-decomposed loco-
manipulation rewards in the literature (both objectives are meant to be
simultaneously achievable, not multiplicatively gated), and a structural
fix (e.g. multiplicative coupling) is a genuine reward-design research
decision with its own failure modes (harder optimization, loss of partial-
credit shaping) — not a bug with an obvious correct fix. Flagged per
CLAUDE.md ("if a term is trivially exploitable, say so") rather than
speculatively restructured; revisit if training runs actually show a
stand-and-hold local optimum.

**Stale editable install silently namespace-packaged three of our own
packages — a real footgun, not a code bug, but it broke `scripts/
train_collector.py` outright.** Running the script directly (`python
scripts/train_collector.py ...`) failed with `KeyError: "unknown controller
type 'joint_position'; registered: ()"`, yet manually replaying the exact
same import sequence via `python -c "..."` from the repo root never
reproduced it. Root cause: `pip install -e .`'s generated finder
(`__editable___humanoid_sim_*_finder.py`) had gone stale relative to the
current package layout and listed `controllers`, `rewards`, and
`randomization` in **both** its regular-package `MAPPING` *and* its
namespace-portion `NAMESPACES` dict. Python's default `PathFinder` resolves
`NAMESPACES` entries before ever falling through to the editable install's
custom (and correct) `MetaPathFinder`, so any process whose `sys.path[0]`
isn't the repo root itself (i.e. any script run by path, `scripts/*.py`
included — `sys.path[0]` is then the script's own directory) imported these
three packages as empty PEP 420 namespace packages: no `__init__.py` ever
executes, so the `@register_controller`/`@register_task` decorator
side-effects in `controllers/joint_space.py`, `controllers/registrations.py`,
etc. never ran. `python -c` from the repo root never hit this because
`sys.path[0] == ''` (cwd) resolves the *regular* package directly, before
`PathFinder` ever needs to fall back to namespace accumulation — which is
exactly why the bug looked "unreproducible" under manual `-c` testing but
was 100% reproducible running the actual script. `pytest` is unaffected
(rootdir insertion puts the repo root ahead of the namespace fallback too),
which is why every test suite stayed green throughout. **Fix: re-run
`pip install -e . --no-deps`** to regenerate the finder against the current
directory tree; confirmed the regenerated `NAMESPACES` dict no longer
contains `controllers`/`rewards`/`randomization`. **Standing rule: re-run
`pip install -e .` after adding or removing any top-level package
directory** (not needed for new files inside an existing package) — this is
a real, silent-failure-prone gap in the dev workflow, not something to code
around.

**`mjx.Data` has no `.where()` method (installed mujoco-mjx 3.10.0) —
supersedes the Phase-1 D-note that assumed a unified `Data.where` reset
API.** In-graph auto-reset (`Env.step`'s continue/reset merge) uses plain
`jax.tree_util.tree_map(jnp.where, cont_state, reset_state)` instead. This
is correct and sufficient for `impl='jax'` (the only backend Phase 4 tests
against). **Update (adversarial review, same day): exercised `impl='warp'`
directly** (arm fixture + `ToyTask`, RTX 5090) and confirmed the generic
merge genuinely breaks on the very first auto-reset —
`ValueError: Incompatible shapes for broadcasting: shapes=[(4,), (48,), (48,)]`
— from non-batched scratch arrays (naconmax-sized contact buffers) inside
`mjx.Data`'s warp-backend `_impl`. `Env.__init__` now raises
`NotImplementedError` at construction if `sim.cfg.impl == "warp"`, rather
than letting this crash deep inside a jitted step the first time any env in
the batch resets. Implementing a warp-aware merge (only `jnp.where` the
leaves whose leading dim is genuinely `B`, pass the rest through from
`cont`) is future work once `impl='warp'` is back in scope; until then this
is a loud, documented gap, not a silent one.

**Grasp is out of scope for the Phase-4 manipulation reference task.**
`manipulation_reach` implements reach-to-pose only (`rewards/tracking.py`'s
`track_effector_position`/`track_effector_orientation` +
`effector_success_bonus`); no gripper/hand actuation or grasp-success
criterion. DESIGN.md's manipulation family is broader, but a minimal
reference per task family is the stated Phase-4 bar and reach alone already
exercises the full task-space-controller-through-Env path. Grasp (contact-
rich, needs its own reward shaping and almost certainly its own termination
criteria) is deferred to whichever future phase adds dexterous/contact-rich
manipulation tasks.

**`manipulation_reach` uses G1's normal floating base, not a welded
pelvis.** DESIGN.md's manipulation-task sketch says "pelvis welded"; this
implementation instead relies on posture-hold (DiffIK/OSC nullspace, or the
joint-space controllers' PD-to-default for the untasked joints) plus the
same fall-detection termination as locomotion (base height / tilt) to keep
the robot upright, and reuses that termination verbatim. Welding requires
either a separate MJCF variant (breaking the "one canonical model per
robot" rule) or runtime model surgery neither `Robot` nor `MjxSim` currently
support; posture-hold is sufficient for a reach task and avoids both. If a
future task genuinely needs a fixed base (e.g. a tabletop manipulation
benchmark), add a weld as an explicit, separately-loaded robot variant
rather than mutating the canonical G1 asset.

**Termination is height/tilt-based ("did the robot fall") for every Phase-4
task, not contact-based ("did something forbidden touch the ground").**
The new foot touch sensors feed `feet_air_time_reward` (a shaping term) and
the privileged `foot_contact` observation, but no task terminates on e.g. a
knee or hand touching the ground. This matches DESIGN.md's stated Phase-4
scope (three minimal reference tasks) and keeps termination logic identical
and reusable across all three tasks (`walk_hold` reuses locomotion's
fall-detection verbatim, `reach` reuses it too). A contact-based
"catastrophic fall" termination (e.g. non-foot body touching ground) is a
natural Phase-5+ addition once more contact sensors are needed for other
reasons anyway.

**Curriculum plumbing exists but is inert.** `TaskState.curriculum` is
threaded through `reset`/`update`/`auto_reset` (surviving episode
boundaries per `default_auto_reset`'s contract) in all three tasks, always
initialized to zero and never modified. This is deliberate scaffolding, not
a stub to silently ship broken: the shared `TaskState` schema (one shape for
all tasks) needed a designated slot for curriculum state from the start
(CLAUDE.md's "build in from the start, don't retrofit" for sim-to-real/
RL-adjacent hooks), and every consumer (auto-reset, obs, reward) already
correctly treats it as opaque `Any`. Actually driving it (e.g. resampling
command ranges or shrinking tolerances based on `curriculum`) is future
work; nothing currently reads it besides passthrough.

**Domain randomization (`DRState`) ships shape-only in Phase 4: always
`model_fields={}`, always `gain_scale=ones`.** `RandomizationConfig` defaults
`enable=False` with every per-field range `None`. `MjxSim.bind({})` already
returns the nominal model unchanged and `Controller.reset(..., gain_scale=
ones)` already means "no gain randomization" (both from Phases 1-3), so the
full `EnvState`/reset/auto-reset plumbing for DR is in place and exercised
every step — Phase 5 only needs to change what `sample_model_fields`/
`sample_gain_scale` return, never the plumbing that carries the result.
Likewise `LatencyConfig` defaults to zero-depth ring buffers (`obs_delay_
range=(0,0)`, `act_delay_range=(0,0))`, so the buffer/read/push mechanism is
live and tested but a no-op until a task or config opts into nonzero
latency.

**G1 foot touch sensors were reading zero force until the sensor *site*
geometry was enlarged to match the actual foot-sole collision geoms.** The
Menagerie asset's `left_foot`/`right_foot` sites were 5 mm reference-point
spheres at the ankle; MuJoCo's `<touch>` sensor zone is the site's own
geometry, which never overlapped the real sole-collision capsules
(~6x8 cm) despite genuine ground contact (`ncon > 0`, confirmed via direct
`mj_step` inspection). Fixed by enlarging both sites to boxes
(`size="0.05 0.07 0.02"`, covering the sole footprint) in
`robots/g1/make_torque_variant.py`, which regenerates `g1_mjx_torque.xml`/
`scene_mjx_torque.xml`; verified ~74 N per foot at the home standing pose
post-fix. `configs/g1.py` wires `contact_sensors=("left_foot_touch",
"right_foot_touch")`, `contact_force_threshold=1.0`.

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
