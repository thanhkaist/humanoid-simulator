# DESIGN.md — Humanoid Simulator for RL Research

Status: **STEP 1 design for review — Rev 2. No code exists yet.**
Rev 2 (2026-07-18): per program decision — **manipulation-first, throughput
preferred, CPU-only testing no longer a hard requirement** — the primary
backend is now MJX `impl='warp'` (changes in §0 D2/D5/D6, §3, §9.3, §10–§15).
Scope: module layout, exact interfaces, batching/timing/seeding models, spec
mechanisms, sim-to-real hooks, testing and benchmark strategy, open questions.

Verified against the ecosystem as of 2026-07-18: MuJoCo/MJX 3.10.0,
Gymnasium 1.3.0, JAX 0.11.0, MuJoCo Menagerie (Unitree G1), Newton 1.0 /
MuJoCo-Warp. Sources and version notes are cited inline where they changed a
design decision.

---

## 0. Stack decisions (and one hard environment gate)

**D1 — JAX + MJX is the single canonical batched physics path.** Classic C
MuJoCo is used only for model compilation (MJCF → `mjModel`), visualization /
replay, and physics cross-check tests — never in the training hot path.
Single-env usage is the batched path at `B=1` behind a thin adapter; there is
no unbatched codepath anywhere.

**D2 — MJX fronts two implementations** (`impl='jax' | 'warp'` in
`mjx.put_model` / `mjx.make_data`, since MuJoCo 3.5.0). **`impl='warp'`
(MuJoCo-Warp) is the primary backend** — training AND the default test target
on the 5090 box — because the program is manipulation-first and warp is
strictly stronger there: full mesh-mesh/SDF collision (vs MJX-JAX's convex
primitive limits), all constraint types, and 1.5–2× measured throughput on
manipulation envs (MuJoCo Playground made warp its **default** impl in
v0.2.0, Mar 2026, and ships dexterous-hand envs on it). Batching is still
`jax.vmap`, and `jit`/`lax.scan` compose through the JAX FFI, so the
functional core is unchanged. `impl='jax'` is retained as the correctness/
determinism reference and CPU fallback. Both live behind one
`SimConfig.impl` field; the rules that keep them interchangeable: **public
`mjx.*` functions only**, contacts read **exclusively via MJCF sensors**, and
the SimData reset merge via the unified `Data.where` API (§9.3). **Amended,
Phase 4:** `mjx.Data` has no `.where()` method in mujoco-mjx 3.10.0 (the
pinned version); this API does not exist, not merely "unused." Auto-reset
uses plain `tree_map(jnp.where)` instead, which is correct under `impl=
'jax'` but confirmed broken under `impl='warp'` (non-batched scratch arrays
inside `Data`'s warp-backend `_impl`) — `Env` currently raises at
construction if `impl='warp'` is selected. See DECISIONS.md, Phase 4.

**D3 — Functional core / stateful shell.** The env core is a pure
`step(EnvState, action) → (EnvState, …)` suitable for `jax.jit` and `lax.scan`;
a Gymnasium-conformant `VectorEnv` adapter owns the single mutable `EnvState`
at the boundary. Pytrees are plain `@dataclass` registered with
`jax.tree_util.register_dataclass` (no flax dependency).

**D4 — Actuator rule (asset contract).** The canonical MJCF declares **pure
torque actuators (`motor`, gear = 1) on every actuated joint**, so
`data.ctrl` is exactly `tau` in N·m. All PD / impedance behavior lives in
controllers. This is what makes control-mode switching config-only and PD
gains domain-randomizable. Consequence: the Menagerie `g1_mjx.xml` ships with
`position` actuators — we convert them to motors and port its tuned gains
into controller config (see §13 Q10 for the stability caveat).

**D5 — Environment gate (flagging a CLAUDE.md conflict).** Current JAX
(0.11.0) requires **Python ≥ 3.12**; the project venv is Python 3.10.20 and
empty, and CLAUDE.md says "Python 3.10+". A JAX-native stack cannot be built
on 3.10 today. Recommendation: rebuild the venv on Python 3.12 (miniconda is
available at `/home/thanh/miniconda`), pin `jax[cuda12]` (the 4× RTX 5090 /
CUDA 12.8 driver is supported by current wheels), `mujoco`/`mujoco-mjx`
3.10.0, `mujoco-warp` 3.10.0.2 with the **standard CUDA-12.9 `warp-lang`
wheels** (driver 570.181 cannot load the optional cu13 builds, which need
≥ 580), `gymnasium` 1.3.0 — and amend the CLAUDE.md line to "Python 3.12+".

**D6 — Determinism scope (flagging a CLAUDE.md conflict, now sharper).**
MuJoCo-Warp on GPU is **not bit-deterministic in any released version** — the
official FAQ says so outright (nondeterministic GPU atomics in the contact
solver; tracking issue mujoco_warp#562). An opt-in `opt.deterministic` mode
exists as an unmerged PR (#1422; quoted 30–80% step-throughput cost when
enabled). The guarantee we implement and test: **bit-reproducibility on
`impl='jax'` + CPU, always, in CI** (the executable reference for the
CLAUDE.md non-negotiable); warp runs are same-seed reproducible
statistically, not bitwise — revisit when `opt.deterministic` merges. The
seeding architecture (§8) is exact either way; only GPU kernel scheduling is
not.

---

## 1. Module layout

```
robots/
  robot.py               # Robot dataclass + Robot.build() (canonical ordering, accessors)
  g1/                    # vendored Menagerie Unitree G1 (BSD-3) + project-owned scene edits
sim/
  types.py               # SimData alias, SimConfig
  loading.py             # THE single MJCF -> mjModel -> mjx.Model pipeline
  mjx_sim.py             # MjxSim (Sim protocol impl); vmap lives here and only here
  render_sync.py         # HostMirror: device -> host mjData for viewers (off hot path)
  crosscheck.py          # C-MuJoCo vs MJX trajectory comparison (tests only)
controllers/
  base.py                # Controller protocol, Command/CtrlState pytrees, ActionTerm
  registry.py            # @register_controller, make_controller
  orientation.py         # quaternion (w,x,y,z) helpers, axis-angle error
  joint_space.py         # joint_position, joint_velocity, joint_torque
  diff_ik.py             # DifferentialIKController
  osc.py                 # OperationalSpaceController
  priority.py            # shared multi-effector stacking + nullspace recursion
envs/
  types.py               # EnvState, StepContext, Obs, TaskState (base)
  obs_spec.py            # ObsTerm, NoiseConfig, ObsSpec
  latency.py             # LatencyState, LatencyConfig, ring-buffer ops
  task.py                # Task protocol
  env.py                 # Env core: pure reset/step, timing scans, auto-reset
  registry.py            # task registry (name -> factory)
  adapters.py            # GymnasiumVectorAdapter, GymnasiumEnvAdapter
  locomotion/velocity_track.py
  manipulation/reach.py
  loco_manipulation/walk_hold.py
rewards/
  base.py                # RewardTerm
  manager.py             # RewardManager
  tracking.py  regularizers.py  contact.py   # shared term library
randomization/
  model_dr.py            # DRState, RandomizationConfig, sample_model_fields()
  pushes.py              # PushState, PushConfig, push application
configs/
  robot.py sim.py control.py env.py randomization.py experiment.py
  yaml/                  # Hydra/YAML overlays (Hydra used only by scripts/)
scripts/
  train_collector.py     # scan-based rollout collector (no RL algorithm)
  eval.py  replay.py  visualize.py  benchmark.py
tests/                   # all headless, all CPU-capable
benchmarks/              # results.jsonl + baselines/<device>.jsonl
DECISIONS.md
```

Dependency direction: `robots/ → sim/ → controllers/ → envs/`, with
`rewards/` and `randomization/` feeding `envs/`. Adding a task touches
`envs/<family>/` + config only — never `sim/` or `controllers/`.

---

## 2. Core types and end-to-end batching

Every array leaf carries an explicit leading batch dim `B`. `vmap` appears
**only inside `MjxSim`** (wrapping unbatched `mjx.*` kernels). Everything
above sim — controllers, obs terms, rewards, terminations — is written
directly against `(B, …)` shapes with ordinary batched linear algebra.
A `for` loop may iterate **static config** (effector tasks, priority levels
— unrolled at trace time), never envs.

```python
# sim/types.py
SimData = mjx.Data          # alias, not a wrapper; leaves (B, nq), (B, nv), ...

# envs/types.py  — all @jax.tree_util.register_dataclass @dataclass(frozen=True)
class Obs:
    deployable: Float[Array, "B D"]   # policy input; noised + delayed
    privileged: Float[Array, "B P"]   # critic-only; always clean, always current

class EnvState:
    data: SimData                     # physics state
    ctrl: ControllerState             # controller pytree (integrators, held targets, eff. gains)
    task: TaskState
    dr: DRState                       # sampled DR values: model fields, pushes (§7)
    latency: LatencyState             # obs/action ring buffers + per-env delays (§6.3)
    episode: Int[Array, "B"]          # per-env episode counter (seeds; §8)
    step_count: Int[Array, "B"]       # policy steps within the current episode
    last_action: Float[Array, "B A"]

class StepContext:
    """The one read surface for obs terms, reward terms, and termination."""
    model: mjx.Model                  # ACTIVE model: nominal + DR-batched leaves (§7)
    data: SimData                     # post-physics state
    prev_data: SimData | None         # static flag; None unless a term needs it
    task: TaskState
    ctrl: ControllerState
    dr: DRState                       # sampled DR params -> standard privileged obs
    command: Command                  # held command for this policy step
    action: Float[Array, "B A"]       # in [-1, 1]
    last_action: Float[Array, "B A"]
    tau_sq_mean: Float[Array, "B nu"] # mean squared torque over the policy step
```

There is **no RNG key in `EnvState`**: every key is a pure function of
`(seed, stream, env_idx, episode[, step])` (§8). This is what makes an env's
i-th episode bit-identical regardless of when other batch lanes reset.

**jit boundaries: exactly two**, owned by the shell:

```python
step_fn  = jax.jit(env.step, donate_argnums=(0,))   # donates EnvState (buffer reuse)
reset_fn = jax.jit(env.reset)
```

`sim`, `robot`, and configs are closure-captured **static** objects; all
per-env *values* that ever change (including DR model fields) live in
`EnvState` and are traced — this is load-bearing for domain randomization
(§7). Donation halves peak state memory at large B; on CPU it is ignored
with a warning we filter.

**Where the single-env wrapper sits:**

```
functional core: Env.step / Env.reset      (pure, batched, jit/scan-able)
  └── GymnasiumVectorAdapter               (owns EnvState + jitted fns; numpy boundary;
      gymnasium.vector.VectorEnv, B envs)   the ONE device->host sync per step)
        └── GymnasiumEnvAdapter            (gymnasium.Env; wraps the vector adapter
                                            at B=1; unsqueeze/squeeze only)
High-throughput training bypasses both adapters and lax.scans Env.step
directly (scripts/train_collector.py, §11).
```

---

## 3. Sim layer

```python
# sim/loading.py — THE single compile path (Robot never compiles)
def load_model(robot_cfg: RobotConfig, sim_cfg: SimConfig
               ) -> tuple[mujoco.MjModel, mjx.Model]:
    """MJCF -> mjModel (host) -> mjx.Model (device, impl=sim_cfg.impl).
    Overwrites opt.timestep = sim_cfg.physics_dt, solver, iterations,
    ls_iterations, jacobian from config — physics settings are never split
    between MJCF and config (recorded in DECISIONS.md).
    All mj_name2id resolution happens here/at build, on the host, once."""

# sim/types.py
@dataclass(frozen=True)
class SimConfig:
    physics_dt: float
    impl: Literal["warp", "jax"] = "warp"       # D2: warp primary; jax = reference/CPU
    solver: Literal["newton", "cg"] = "newton"
    iterations: int = 4
    ls_iterations: int = 8
    jacobian: Literal["dense", "sparse", "auto"] = "dense"
    # --- warp-impl allocation & capture (ignored by impl='jax') ---
    naconmax: int | None = None   # max contacts, TOTAL across all B worlds — scale by B
    njmax: int | None = None      # max constraint rows PER world
    graph_mode: Literal["warp", "warp_staged"] = "warp"
    #  'warp': fastest steady-state, but XLA buffer-pointer changes force CUDA
    #  graph recaptures (documented ~4x slowdown when recapturing every step);
    #  'warp_staged': staging buffers, slightly slower, immune to pointer
    #  churn — the fallback if EnvState donation causes recaptures (§12).
    debug_checks: bool = False                  # static; gates jax.debug.* in traced code
```

```python
# sim/mjx_sim.py
class Sim(Protocol):
    """Pure jax functions: traceable, jit-safe, no host syncs.
    The ACTIVE model is always threaded explicitly (DR-batched leaves are
    traced values, never closure constants)."""
    mj_model: mujoco.MjModel        # host-side only (viz, keyframes, cross-checks)
    nominal_model: mjx.Model        # device; unbatched leaves
    nq: int; nv: int; nu: int
    physics_dt: float

    def bind(self, dr_fields: dict[str, jax.Array] | None) -> mjx.Model:
        """nominal_model.tree_replace(dr_fields). The SET of replaced fields is
        static (from RandomizationConfig, fixed at construction — it is also the
        internal vmap in_axes spec); the VALUES are traced (B, ...) arrays."""

    def make_data(self, model: mjx.Model, batch_size: int) -> SimData:
        """Fresh batched data at qpos0, zero velocity, forward() applied."""

    def step(self, model: mjx.Model, data: SimData,
             tau: Float[Array, "B nu"]) -> SimData:
        """Exactly ONE physics step of physics_dt with ctrl := tau (actuator
        order). Decimation scans live in the Env layer, never here."""

    def forward(self, model: mjx.Model, data: SimData) -> SimData:
        """Recompute all derived quantities after qpos/qvel surgery (reset),
        without integrating. Env (not Task) is responsible for calling it."""
```

MJX API notes baked in from verification (no longer open):
- **Mass matrix**: internal storage is impl-private (sparse or dense by
  `is_sparse(m)`); always densify via public `mjx.full_m(m, d)` under vmap.
- **Jacobians**: no site-Jacobian helper exists. Build from public
  `mjx.jac(m, d, point, body_id)` at `d.site_xpos[site_id]` with
  `m.site_bodyid[site_id]`. **`mjx.jac` returns `jacp`/`jacr` each `(nv, 3)`
  — transposed vs C MuJoCo's `(3, nv)`** — the accessor transposes and stacks
  to `(B, 6, nv)`. `mjx.jac_dot` exists for OSC velocity terms.
- **Bias forces**: `d.qfrc_bias` (RNE); `mjx.rne` / `mjx.passive` public.
- **Contacts**: task-facing contact data comes **only from MJCF touch/force
  sensors** via `data.sensordata` (stable shapes, batched, works under both
  impls — `Data.contact`/`efc_*` are private under warp). Raw `efc` decoding
  exists only in `sim/crosscheck.py` / debug tooling, jax-impl-only.
- **MJX-JAX model limits** (bind only the scenes that run on the jax
  reference impl — keep parity/determinism scenes simple): joints FREE/BALL/
  SLIDE/HINGE; condim 1/3/4/6; mesh collisions < 200 verts (< 32
  convex-convex); weak broad-phase → explicit `<contact><pair>` entries. The
  warp impl has none of these collision limits (full mesh-mesh + SDF; meshes
  convexified at MuJoCo compile time as usual — concave geometry still needs
  convex decomposition at the model level).
- **Warp-impl operational facts** (verified against mujoco-warp 3.10.0.2):
  batched partial resets must use a warp-aware merge — generic
  `tree_map(jnp.where)` does not work on warp's Data (§9.3); **however, no
  `data.where(...)` API actually exists on the installed `mjx.Data`
  (confirmed Phase 4, DECISIONS.md) — this was a design-time assumption, not
  a verified API. A warp-aware merge is unimplemented; `Env` raises at
  construction under `impl='warp'` until one exists.** Keyframes are not
  device-resident under warp (read `key_qpos` from the host
  mjModel at init — already our design); **naconmax/njmax overflow only
  prints a kernel warning and silently drops contacts/constraints** —
  `MjxSim` therefore tracks `nacon`/`nefc` saturation and surfaces it in
  `info` unconditionally, not just behind `debug_checks` (silent physics
  degradation mid-training is unacceptable); `put_model` raises on
  unsupported model features (fail-loud, good).

`HostMirror` (`sim/render_sync.py`) copies **only** sliced small leaves
(qpos, qvel, act) of one env into a host `mjData` + `mj_forward` for
`mujoco.Renderer` / the passive viewer; consumed by `scripts/visualize.py` and
`scripts/replay.py` only.

**Debug without host syncs**: `SimConfig.debug_checks` is a static trace-time
flag. `False` (default): debug code is not traced — zero cost. `True`: weaves
`jax.debug.print`/`callback` NaN checks, solver-iteration and contact-
saturation diagnostics (async, non-blocking). Python `print`/`assert`/
`.item()` are banned in traced code regardless.

---

## 4. Robot

`Robot` is static and frozen, built once, closure-captured (its index arrays
become jaxpr constants — named accessors are free at runtime). It never
compiles a model (D-loading) and holds no DR state.

```python
# configs/robot.py
@dataclass(frozen=True)
class RobotConfig:
    name: str                             # e.g. "g1"
    mjcf_path: str                        # the ONLY mjcf path field in the config tree
    joint_names: tuple[str, ...]          # THE canonical order; actuated 1-DoF joints only
    root_joint: str                       # free joint name; "" => fixed base
    default_pose: str | dict[str, float]  # keyframe name, or per-joint values (rad/m)
    torque_limits: dict[str, float] | None = None  # only if MJCF forcerange absent
    contact_sensors: tuple[str, ...] = () # MJCF touch/force sensor names (feet, palms, torso...)
    ee_sites: tuple[str, ...] = ()        # sites task-space controllers may target
    contact_force_threshold: float = 1.0  # N; for contact_flags()

# robots/robot.py
@dataclass(frozen=True)
class Robot:
    mj_model: mujoco.MjModel      # host-only
    cfg: RobotConfig
    nj: int; nu: int; nq: int; nv: int    # nu == nj enforced; nq = 7 + nj (free base)
    # Index arrays (int32 device constants), canonical order:
    q_adr:  Int[Array, "nj"]      # qpos address of canonical joint j
    v_adr:  Int[Array, "nj"]      # qvel/dof address of canonical joint j
    act_adr: Int[Array, "nu"]     # actuator i -> canonical joint index (a permutation)
    joint_to_act: Int[Array, "nj"]
    root_q_adr: int; root_v_adr: int      # -1 if fixed base
    # Limits & defaults (canonical order, SI, radians):
    q_lo: Float[Array, "nj"]; q_hi: Float[Array, "nj"]
    vel_limit: Float[Array, "nj"]
    torque_limit: Float[Array, "nu"]      # ACTUATOR order (matches tau/ctrl)
    default_qpos: Float[Array, "nq"]
    default_joint_pos: Float[Array, "nj"]

    @staticmethod
    def build(cfg: RobotConfig, mj_model: mujoco.MjModel) -> "Robot": ...
```

**Canonical ordering mechanics.** `joint_names` covers only actuated 1-DoF
(hinge/slide) joints; the free-joint root (7 qpos: pos + quat wxyz; 6 qvel) is
named separately and reached only via root accessors, keeping `q_adr`/`v_adr`
flat `(nj,)` gathers. Ball joints are rejected in v1 (flatten to 3 hinges in
the asset if ever needed).

**Build-time validation (hard errors on the host, never warnings):**
1. Every configured name exists (error lists all missing + near-miss hints).
2. No duplicate `joint_names`.
3. Joint types: canonical = hinge/slide; root = free; no other free/ball joints.
4. Coverage: every model joint is root or canonical (`nq == 7 + nj`, `nv == 6 + nj`).
5. Actuators: joint transmission only, one actuator per canonical joint, every
   joint actuated → `nu == nj`, `act_adr` a permutation. Controllers still map
   through it — never assume identity.
6. Torque limit from `actuator_forcerange`, else `cfg.torque_limits[name]`,
   else hard error (we refuse to guess gear semantics).
7. Default pose resolves; values within limits.

**Accessors** (pure, batched; name → id resolved at trace time from cached
host dicts; quaternions `(w, x, y, z)`, SI, radians — restated on every
orientation-touching signature). Data-only accessors take `data`; dynamics
accessors take `(model, data)` so DR-batched leaves are honored:

```python
class Robot:  # accessor surface (continued)
    def joint_pos(self, data) -> Float[Array, "B nj"]: ...
    def joint_vel(self, data) -> Float[Array, "B nj"]: ...
    def joint_indices(self, names: tuple[str, ...]) -> Int[Array, "k"]:
        """Named subset -> canonical indices (host-resolved, static). The ONLY
        sanctioned way to select joint subsets (DiffIK controlled_joints,
        per-limb obs terms). No hand-written index slices anywhere."""
    def root_pose(self, data) -> Float[Array, "B 7"]:      # world pos + quat wxyz
    def root_vel(self, data) -> Float[Array, "B 6"]:
        """[lin, ang], WORLD frame. MuJoCo free-joint qvel stores linear in
        world, angular in body frame — this accessor normalizes; cross-checked
        against classic MuJoCo mj_objectVelocity in tests."""
    def root_vel_base(self, data) -> Float[Array, "B 6"]:  # base-frame twist (obs staple)
    def gravity_in_base(self, data) -> Float[Array, "B 3"]:
    def body_pose(self, data, name: str) -> Float[Array, "B 7"]: ...
    def site_pose(self, data, name: str) -> Float[Array, "B 7"]: ...
    def site_vel(self, data, name: str) -> Float[Array, "B 6"]: ...
    def site_jacobian(self, model, data, name: str) -> Float[Array, "B 6 nv"]:
        """Rows [linear(3); angular(3)], world frame. Built on mjx.jac —
        transpose+stack of (nv,3) jacp/jacr (§3)."""
    def mass_matrix(self, model, data) -> Float[Array, "B nv nv"]:   # mjx.full_m
    def bias_forces(self, model, data) -> Float[Array, "B nv"]:      # qfrc_bias
    def sensor(self, data, name: str) -> Float[Array, "B s"]: ...    # named sensordata slice
    def contact_flags(self, data) -> Bool[Array, "B n_sensors"]: ... # force > threshold
    def contact_force(self, data, sensor_name: str) -> Float[Array, "B 3"]: ...
    def to_actuator_order(self, x: Float[Array, "B nj"]) -> Float[Array, "B nu"]:
        """Canonical-joint vector -> actuator order. The ONLY sanctioned path
        for producing tau/ctrl vectors."""
```

---

## 5. Controllers

### 5.1 Protocol and the tau-ordering contract

```python
# controllers/base.py
@dataclass(frozen=True)
class ActionTerm:
    name: str          # e.g. "joint_targets", "right_hand_pos"
    size: int

class Controller(Protocol[Cmd, CtrlState]):
    """Pure, batched, jit-safe. Constructed once from (ControlConfig, Robot);
    everything captured at construction is static. No hidden state beyond the
    explicitly reset CtrlState pytree."""

    @property
    def action_size(self) -> int: ...                 # A
    @property
    def action_terms(self) -> tuple[ActionTerm, ...]: # named action layout; sizes sum to A

    def reset(self, robot: Robot, model: mjx.Model, data: SimData,
              gain_scale: Float[Array, "B nj"]) -> CtrlState:
        """Initial state: held targets := measured q, integrators zero,
        effective gains := config gains * gain_scale (DR multiplier; ones when
        DR off). Called at cold reset AND inside the in-graph reset branch."""

    def command_from_action(self, action: Float[Array, "B A"], robot: Robot,
                            model: mjx.Model, data: SimData) -> Cmd:
        """[-1,1] -> SI units. ALL scaling lives here; scales from config,
        never literals. Called ONCE per policy step on pre-step data; the
        Command is held for all controller updates of that policy step."""

    def compute_torques(self, robot: Robot, model: mjx.Model, data: SimData,
                        command: Cmd, ctrl_state: CtrlState
                        ) -> tuple[Float[Array, "B nu"], CtrlState]:
        """-> (tau, new state). Called once per controller update on fresh
        post-physics data; tau held for ctrl_decimation physics steps.
        CONTRACT: tau is in ACTUATOR order — controllers compute in canonical
        joint order and map via robot.to_actuator_order() as the last step;
        clamped to robot.torque_limit (actuator order)."""
```

`CtrlState` per controller — nothing else is permitted (anything outside the
pytree is baked in as a trace-time constant, skipped by per-env auto-reset,
and breaks reproducible replay):

```python
class JointPosState:   q_target_filt: (B, nj); kp_eff: (B, nj); kd_eff: (B, nj)
class JointVelState:   err_int: (B, nj); kp_eff; ki_eff                # anti-windup clamped
class JointTorqueState: (empty)
class DiffIKState:     q_target: (B, nj); kp_eff; kd_eff               # full-width target (§5.4)
class OSCState:        kp_eff_posture: (B, nj); kd_eff_posture: (B, nj)
```

### 5.2 Registry — config-only mode switching

```python
# controllers/registry.py
def register_controller(name: str): ...     # decorator; import-time duplicate check
def make_controller(cfg: ControlConfig, robot: Robot, physics_dt: float) -> Controller:
    """cfg.type in {'joint_position','joint_velocity','joint_torque',
    'diff_ik','osc'}; KeyError lists registered names. physics_dt is required
    to derive the static ctrl_dt = physics_dt * cfg.ctrl_decimation that
    integrators/filters use (§5.4) — the Env constructor is the sole caller
    and passes SimConfig.physics_dt, so the two never drift (Phase 2,
    DECISIONS.md)."""
```

Envs touch only the protocol (`action_size`/`action_terms` propagate the
action space; torques flow only through `compute_torques`), so switching mode
is a one-line config change. Verified by `test_control_mode_config_switch`.

```python
# configs/control.py
@dataclass(frozen=True)
class ControlConfig:
    type: str
    ctrl_decimation: int          # physics steps per controller update
    joint_position: JointPositionCfg | None = None
    joint_velocity: JointVelocityCfg | None = None
    joint_torque:   JointTorqueCfg | None = None
    diff_ik:        DiffIKCfg | None = None
    osc:            OSCCfg | None = None

@dataclass(frozen=True)
class JointPositionCfg:
    kp: tuple[float, ...]; kd: tuple[float, ...]      # (nj,), N*m/rad, N*m*s/rad
    action_scale: tuple[float, ...] | float           # rad per unit action
    target_mode: Literal["relative_default", "absolute_range"] = "relative_default"
    filter_cutoff_hz: float | None = None             # one-pole low-pass on targets

@dataclass(frozen=True)
class JointVelocityCfg:
    kp: tuple[float, ...]; ki: tuple[float, ...]      # ki defaults zeros
    action_scale: tuple[float, ...] | float           # rad/s per unit action
    int_limit: float                                  # anti-windup clamp

@dataclass(frozen=True)
class JointTorqueCfg:
    scale_mode: Literal["fraction_of_limit", "absolute"] = "fraction_of_limit"
    action_scale: tuple[float, ...] | float = 1.0

@dataclass(frozen=True)
class EffectorTaskCfg:                                # diff_ik / osc
    site: str                                         # must be in robot.cfg.ee_sites
    mode: Literal["pose", "position", "orientation"]
    priority: int = 0                                 # 0 = highest
    pos_scale: float; rot_scale: float                # m | rad per unit action
    target_mode: Literal["relative_current", "absolute_box"] = "relative_current"
    workspace_center: tuple[float, float, float] | None = None
    workspace_half_extent: tuple[float, float, float] | None = None
    kp_task: tuple[float, ...]; kd_task: tuple[float, ...]  # per task rows
```

### 5.3 Joint-space laws (canonical order; final `to_actuator_order` + clamp)

```
joint_position:  q_des = clamp(map(a), q_lo, q_hi)          # relative_default: q_default + s⊙a
                 q_f   = lowpass(q_des, state.q_target_filt) # identity if filter off
                 tau_j = kp_eff ⊙ (q_f − q) − kd_eff ⊙ qvel
joint_velocity:  e = s⊙a − qvel;  int' = clamp(int + e·ctrl_dt, ±int_limit)
                 tau_j = kp_eff ⊙ e + ki_eff ⊙ int'
joint_torque:    tau_j = s ⊙ a ⊙ tau_lim   (fraction mode) | s ⊙ a (absolute)
all:             tau = clamp(to_actuator_order(tau_j), ±torque_limit)
```

Env-creation validation **warns** when a joint-space mode runs with
`ctrl_decimation > 1` (held stiff-PD torque across physics steps produces
limit-cycle chatter that looks like a physics bug). Recommended config:
joint-space `ctrl_decimation = 1`; task-space at an intermediate rate.

### 5.4 DifferentialIKController (damped least squares → joint PD)

Config: `damping λ`, `k_ik` (1/s), `dq_max`, `posture_kp`,
`controlled_joints: tuple[str, ...] | None` (via `robot.joint_indices` — on a
humanoid you almost never want IK commanding the legs, never the base), plus
an embedded `JointPositionCfg` for the tracking PD and a `leash: float` (max
distance of the integrated target from measured q).

Per controller update (static loop over priority levels, shared with OSC via
`priority.py`; columns restricted to the `nc` controlled dofs by a static
gather):

```
dq = 0; N = I_nc
for level l in ascending priority:
    J_l = stack_level(l)[:, :, controlled_cols]        # (B, m_l, nc)
    v_l = clip(k_ik * e_l, ±v_max)                     # e_l = [pos err; rotvec err]
    Jp  = J_l @ N
    Jp⁺ = Jpᵀ (Jp Jpᵀ + λ² I)⁻¹                        # damped pinv, Cholesky solve
    dq += Jp⁺ (v_l − J_l dq);  N = N (I − Jp⁺ Jp)
dq += N (posture_kp ⊙ (q_default − q)[controlled])     # velocity-level posture
q_target'[controlled] = clamp(leash(q_target + dq·ctrl_dt), q_lo, q_hi)
q_target'[uncontrolled] = q_default                     # PD hold at default pose
tau = clamp(to_actuator_order(kp_eff ⊙ (q_target' − q) − kd_eff ⊙ qvel), ±τ_lim)
```

### 5.5 OperationalSpaceController (task-space impedance + nullspace posture)

Uses `robot.mass_matrix(model, data)`, `site_jacobian(model, data, site)`,
`bias_forces(model, data)`. `M⁻¹X` via batched Cholesky solves, never an
explicit inverse. Orientation error: `rotvec(q_des ⊗ conj(q_cur))`, world
frame, quaternions `(w, x, y, z)`.

Multi-effector with priority (same-level tasks stack rows; lower levels act
through dynamically consistent nullspace; static loop over levels):

```
N = I_nv;  τ = qfrc_bias
for level l in ascending priority:            # k same-level tasks stack to (B, Σm, nv)
    J_l, e_l, ẋ_l = stack_effector_rows(robot, model, data, tasks, command, level=l)
    Jp  = J_l @ N
    Λ_l = (Jp M⁻¹ Jpᵀ + λ_reg² I)⁻¹           # regularized task-space inertia
    J̄_l = M⁻¹ Jpᵀ Λ_l                         # dynamically consistent inverse
    τ  += Jpᵀ Λ_l (Kp_l ⊙ e_l − Kd_l ⊙ ẋ_l)   # impedance
    N   = N (I − J̄_l Jp)                      # NOTE: N = I − J̄J (velocity-level);
τ += Nᵀ τ_posture                             # torque projection is Nᵀ = I − Jᵀ J̄ᵀ
τ_posture = kp_eff_posture ⊙ (q_default − q) − kd_eff_posture ⊙ qvel   # zero on base dofs
τ_cmd = clamp(S τ, ±torque_limit)             # S = actuated-row selection ∘ to_actuator_order
```

(The earlier skeleton's `N = I − Jᵀ J̄ᵀ` had a transpose slip; the definitions
above are the consistent pair.) `λ_reg` bounds ‖Λ‖ at singularities; config.
**Scope note (v1)**: plain OSC on a floating base ignores contact constraints
and the 6 unactuated base dofs. Effector tasks are restricted to limbs,
posture acts on actuated dofs only; `priority.py` is designed so a contact-
consistent projector can later be prepended as a level "-1" without interface
changes (§13 Q9).

---

## 6. Observations, actions, latency

### 6.1 ObsSpec — privileged split by construction

```python
# envs/obs_spec.py
ObsFn = Callable[[Robot, StepContext], Float[Array, "B size"]]
    # StepContext gives obs terms sanctioned access to data, task, ctrl,
    # last_action, and dr (DR params / push state -> standard privileged terms).

@dataclass(frozen=True)
class NoiseConfig:
    kind: Literal["gaussian", "uniform"]
    scale: float | tuple[float, ...]     # PHYSICAL units, applied pre-scaling

@dataclass(frozen=True)
class ObsTerm:
    name: str
    size: int
    fn: ObsFn
    privileged: bool = False
    noise: NoiseConfig | None = None     # build ERROR if set on a privileged term
    scale: float | tuple[float, ...] = 1.0
    clip: tuple[float, float] | None = None

class ObsSpec:
    """Frozen at env init from the Task's ordered term list."""
    terms: tuple[ObsTerm, ...]
    deployable_terms: tuple[ObsTerm, ...]    # filtered once, order kept
    privileged_terms: tuple[ObsTerm, ...]
    deployable_size: int                     # D
    privileged_size: int                     # P
    def deployable_slice(self, name: str) -> slice:   # KeyError if privileged (leak guard)
    def privileged_slice(self, name: str) -> slice:
    def compute(self, robot: Robot, ctx: StepContext,
                noise_key: PRNGKey | None) -> Obs:
        """Evaluate each term once; build TWO concatenations from ONE list.
        Deployable pipeline: raw -> +noise (physical units) -> *scale -> clip.
        Privileged pipeline: raw -> *scale -> clip. No combined-vector API
        exists on ObsSpec — the critic input concat happens in training code."""
```

Enforcement is structural: `compute` is the only producer of obs vectors, its
deployable branch iterates `deployable_terms` only, and `ObsSpec` exposes no
combined vector. Tests add a fingerprint canary (§10 Phase 5). Noise scales
come from task config — never literals in term definitions. Dtype policy:
policy-facing float32 everywhere; int32 counters; x64 stays off.

### 6.2 Actions

```python
@dataclass(frozen=True)
class ActionSpec:
    size: int                                # == controller.action_size
    terms: tuple[ActionTerm, ...]            # named layout from the controller
    low: float = -1.0; high: float = 1.0
    dtype = jnp.float32
    def slice(self, name: str) -> slice: ...
```

Actions are `(B, A)` in `[-1, 1]` end to end; scaling to physical units is
exclusively `Controller.command_from_action` (§5.1).

### 6.3 Latency ring buffers (policy-rate artifacts)

```python
# envs/latency.py
class LatencyState:                       # nested inside EnvState.latency
    obs_buf: Float[Array, "B L_obs D"]    # deployable obs only
    act_buf: Float[Array, "B L_act A"]
    obs_delay: Int[Array, "B"]            # per-env, resampled at EVERY reset (DR stream)
    act_delay: Int[Array, "B"]

@dataclass(frozen=True)
class LatencyConfig:
    obs_delay_range: tuple[int, int] = (0, 0)   # inclusive, policy steps
    act_delay_range: tuple[int, int] = (0, 0)
```

Buffer depths are static (`max + 1` from config) so shapes never change; the
per-env delay varies within them. Noise is applied **before** insertion (a
real sensor is noisy at measurement time, then delayed); privileged obs
bypass both. Reset: `obs_buf` filled by broadcasting the first post-reset
observation (no stale data, no zeros-as-history); `act_buf` zeros; delays
resampled per env inside the in-graph reset branch. `(0,0)` ranges degenerate
to a depth-1 pass-through — same code path, no branch. Known v1 limitation
(recorded in DECISIONS.md): one delay per env, not per term.

---

## 7. Domain randomization — where DR state actually lives

The single most bug-prone design point; stated precisely:

**Everything DR ever changes at runtime is a traced value inside `EnvState`.**
Nothing DR-variable is closure-captured (closure capture bakes values into
the jaxpr as constants — resampling would silently do nothing or force a
recompile).

```python
# randomization/model_dr.py
@dataclass(frozen=True)
class RandomizationConfig:
    enable: bool = False
    # per-field (range, enable) — the whitelisted mjx.Model fields:
    body_mass: RangeCfg | None = None          # (B, nbody) multipliers
    body_inertia: RangeCfg | None = None
    geom_friction: RangeCfg | None = None
    dof_damping: RangeCfg | None = None
    dof_armature: RangeCfg | None = None
    dof_frictionloss: RangeCfg | None = None
    actuator_gain: RangeCfg | None = None      # PD gain multipliers (controller-side!)
    qpos0_offset: RangeCfg | None = None       # ADDITIVE; actuated joints only (never the free-joint block)
    push: PushConfig = PushConfig()            # below
    resample: Literal["per_episode", "cold_reset_only"] = "per_episode"
    # NOTE: latency is NOT nested here in the actual implementation -- it
    # stayed a top-level EnvConfig sibling (Phase 4 shipped it there before
    # RandomizationConfig.push existed; DECISIONS.md, Phase 5).

class DRState:                                 # inside EnvState.dr
    model_fields: dict[str, jax.Array]         # e.g. {"body_mass": (B, nbody), ...}
    gain_scale: Float[Array, "B nj"]           # consumed by Controller.reset
    push: PushState

def sample_model_fields(robot: Robot, key: PRNGKey_batched
                        ) -> dict[str, jax.Array]:
    """Pure; callable inside jit (per-episode resampling in the in-graph
    reset branch) and at cold reset. Field SET is static from config.
    Implemented, Phase 5: multiplicative for every field except
    qpos0_offset (additive, actuated joints only)."""
```

Mechanics (the verified Brax/Playground pattern, adapted to functional core):
`sim.bind(state.dr.model_fields)` does `nominal_model.tree_replace(...)` with
traced `(B, …)` values; `MjxSim`'s internal vmaps use the matching static
`in_axes` pytree. Memory cost is B× a few KB (only small vector leaves are
batched). Excluded by design: integer topology arrays, mesh assets, and
`opt.timestep` (per-env timesteps would break the integer decimation ground
truth). Changing the *set* of randomized fields is a reconfiguration and
recompiles; resampling *values* per episode reuses the compiled executable.

**PD-gain DR** cannot live in the model (actuators are pure motors, D4): the
sampled `gain_scale` multiplier is consumed by `Controller.reset`, which
stores effective gains in `CtrlState` — batched, auto-reset-correct.

**Pushes** (`randomization/pushes.py`): per-episode schedule sampled from the
DR stream — `PushState(next_push_step (B,), push_vel (B, 3), steps_left (B,))`.
Default mode `velocity_kick`: at the policy-step boundary,
`qvel[root_lin] += push_vel` where `step_count == next_push_step`, then a
fresh interval + velocity is drawn for the next kick (recurring, not
one-shot). Optional `force_window` mode writes `xfrc_applied` on the root
for a sampled duration inside the ctrl-update scan. `PushConfig(enable,
interval_range_s, magnitude_range_mps, bodies)`. The current push is a
sanctioned privileged obs via `ctx.dr.push` (wired into the locomotion and
loco-manipulation reference tasks). **Implemented, Phase 5:** `velocity_kick`
only (horizontal shove, random heading) -- `force_window` needs `PushState`
threaded through the inner physics `lax.scan` carry (to decrement
`steps_left` and write `xfrc_applied` every substep), a materially larger
change deferred for now; `steps_left` stays reserved-but-unused until it
lands (DECISIONS.md, Phase 5). `push.enable` requires the robot to have a
free/root joint -- `Env` raises at construction otherwise.

All DR features (model fields, noise, latency, pushes) are **toggleable
per-task via config overlays**, defaulting off.

---

## 8. Seeding & determinism

```python
# envs/rng.py
class Stream(enum.IntEnum):
    ENV_RESET = 0             # initial state perturbation
    DOMAIN_RANDOMIZATION = 1  # model fields, gains, delays, pushes
    TASK_GOALS = 2            # command / goal sampling
    OBS_NOISE = 3             # per-step observation noise
    POLICY = 4                # reserved for training code; env never consumes

@dataclass(frozen=True)
class SeedConfig:
    env: int                  # ENV_RESET, TASK_GOALS, OBS_NOISE streams
    randomization: int        # DOMAIN_RANDOMIZATION stream
    policy: int               # handed to training code, never used by the env

def episode_key(seed_cfg, stream: Stream,
                env_idx: Int[Array, "B"], episode: Int[Array, "B"]
                ) -> UInt32[Array, "B 2"]:
    """fold_in(fold_in(fold_in(PRNGKey(root(stream)), stream), env_idx), episode).
    Pure function of (seed, stream, env, episode) — an env's i-th episode is
    bit-identical regardless of WHEN other lanes reset."""

def step_key(seed_cfg, stream, env_idx, episode,
             step: Int[Array, "B"]) -> UInt32[Array, "B 2"]:
    """fold_in(episode_key(...), step) — per-step keys (obs noise)."""
```

No chained key-splitting anywhere in the env; `EnvState` carries `episode`
and `step_count` counters instead of a key. This satisfies "seed the env, the
randomization, and the policy separately" with provable stream isolation
(extra draws from one stream never perturb another — tested).

**Bit-reproducible means**: identical trajectories for identical seeds on the
same device type, same jax/jaxlib/mujoco-mjx versions, same XLA flags, same
compiled program. CPU: unconditional, tested in CI. GPU: under the
`determinism: strict` preset (`--xla_gpu_deterministic_ops=true`, pinned
autotuning) — opt-in because the flag's cost on MJX's scatter ops is real
(D6). Version strings and the active preset are logged at env creation.

---

## 9. Task, rewards, Env core

### 9.1 Task protocol

```python
# envs/task.py
class Task(Protocol):
    supported_controllers: frozenset[str]   # validated at env build; unsupported
                                            # combos fail loudly at construction
    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]: ...
        # action_size = the ACTIVE controller's action width (not robot.nu --
        # diff_ik/osc act in task space); needed to size any last_action term
        # correctly (Phase 4 adversarial review, DECISIONS.md)
    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]: ...

    def reset(self, robot: Robot, data: SimData, key: PRNGKey_batched
              ) -> tuple[SimData, TaskState]:
        """Sample initial qpos/qvel perturbations + goals for the FULL batch.
        Edits data only; the ENV calls sim.forward afterwards (tasks cannot)."""

    def auto_reset(self, robot: Robot, data: SimData, key: PRNGKey_batched,
                   prev: TaskState) -> tuple[SimData, TaskState]:
        """In-graph reset path. Default: delegate to reset(), then carry
        prev.curriculum into the fresh TaskState (curriculum survives episodes)."""

    def update(self, robot: Robot, data: SimData, state: TaskState,
               key: PRNGKey_batched) -> TaskState:
        """Once per policy step, post-physics: command resampling (masked
        where), metric accumulation, curriculum level updates at done edges."""

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        """MDP-terminal ONLY (falls, unrecoverable states). Time limits are
        the Env's job (truncation), never a Task's."""
```

`TaskState` base fields: `command` (task-specific pytree), `steps_since_resample
(B,) int32`, `curriculum` (e.g. `level (B,) int32` — survives auto-reset),
`metrics: dict[str, (B,) f32]`.

### 9.2 Rewards

```python
# rewards/base.py
@dataclass(frozen=True)
class RewardTerm:
    name: str
    fn: Callable[[Robot, StepContext], Float[Array, "B"]]   # UNWEIGHTED
    penalty: bool = False   # magnitude-only term; RewardManager requires weight <= 0
    # fn docstring MUST state sign and intent:
    # "Positive; exp(-|v_xy - cmd|^2/sigma^2). Rewards tracking commanded planar velocity."

# rewards/manager.py
class RewardManager:
    def __init__(self, terms, weights: Mapping[str, float],
                 policy_dt: float, scale_by_dt: bool = True):
        """Validates every term has a weight and no unknown weight keys, AND
        that each weight's sign matches its term's `penalty` flag (added
        Phase 4, adversarial review: a uniform-weight demo script had
        silently turned every penalty into a reward with no error).
        scale_by_dt=True: total *= policy_dt (weights invariant to decimation
        changes — recorded in DECISIONS.md)."""
    term_names: tuple[str, ...]                       # static metadata
    def __call__(self, robot, ctx: StepContext
                 ) -> tuple[Float[Array, "B"], Float[Array, "B n_terms"]]:
        """(total, per_term). per_term is the WEIGHTED contribution, so
        per_term.sum(-1) == total — a logged curve is what the agent felt."""
```

Terms are free functions in `rewards/` grouped by theme so tasks compose from
a shared library. Per-term values ride `info["reward_terms"]` as one device
array; names are static on the env — `step` stays a pure array program.

### 9.3 Env core — where the three rates are enforced

```python
# configs/env.py
@dataclass(frozen=True)
class EnvConfig:
    num_envs: int
    policy_decimation: int          # physics steps per policy step  <- lives HERE
    episode_len_s: float
    seed: SeedConfig
    reward_weights: dict[str, float]
    reward_scale_by_dt: bool = True
    obs_noise_enable: bool = False
    latency: LatencyConfig = LatencyConfig()
    randomization: RandomizationConfig = RandomizationConfig()
    keep_prev_data: bool = False    # static; enables StepContext.prev_data
```

`Env.__init__` freezes ObsSpec / RewardManager / ActionSpec, validates
`policy_decimation % ctrl_decimation == 0`, task↔controller compatibility,
and **logs all three rates** (`physics_dt` from SimConfig; `ctrl_dt =
physics_dt * ctrl_decimation`; `policy_dt = physics_dt * policy_decimation`)
plus version strings at creation.

```
step(state, action):                              # pure; donated at the jit boundary
  action  = clip(action, -1, 1)
  model   = sim.bind(state.dr.model_fields)       # ACTIVE model, traced (§7)
  latency = ring_push_act(state.latency, action)
  a_eff   = ring_read_act(latency, state.step_count)          # delayed action
  command = controller.command_from_action(a_eff, robot, model, state.data)
                                                  # ONCE per policy step, pre-step data
  # ---- timing structure: the three rates in code ----
  def ctrl_update(carry, _):                      # outer scan: n_ctrl iterations
      data, cs, acc = carry                       #   n_ctrl = policy_decimation // ctrl_decimation
      tau, cs = controller.compute_torques(robot, model, data, command, cs)
      data = apply_push_if_scheduled(data, state.dr.push)     # §7, no-op when off
      data, _ = lax.scan(lambda d, _: (sim.step(model, d, tau), None),
                         data, None, length=ctrl_decimation)  # inner scan: held tau
      return (data, cs, acc + tau**2), None
  (data, cs, tau_acc), _ = lax.scan(ctrl_update,
                         (state.data, state.ctrl, zeros), None, length=n_ctrl)

  k_task  = episode_key(seed, TASK_GOALS, env_idx, state.episode)
  k_noise = step_key(seed, OBS_NOISE, env_idx, state.episode, state.step_count)
  task    = task.update(robot, data, state.task, k_task)
  ctx     = StepContext(model, data, prev_data?, task, cs, state.dr,
                        command, action, state.last_action, tau_acc / n_phys)
  term    = task.termination(robot, ctx)                       # (B,) bool
  trunc   = (state.step_count + 1 >= episode_len_steps) & ~term  # disjoint
  total, per_term = reward_manager(robot, ctx)

  raw       = obs_spec.compute(robot, ctx, k_noise)            # noise pre-buffer
  latency   = ring_push_obs(latency, raw.deployable)
  final_obs = Obs(ring_read_obs(latency, ...), raw.privileged) # ending episode's obs

  # ---- in-graph auto-reset (SAME_STEP semantics) ----
  done      = term | trunc
  episode'  = state.episode + done                             # counter drives new keys
  k_reset   = episode_key(seed, ENV_RESET, env_idx, episode')
  k_dr      = episode_key(seed, DOMAIN_RANDOMIZATION, env_idx, episode')
  dr_new    = resample_dr(k_dr)          # model fields, gain_scale, delays, push schedule
  rdata, rtask = task.auto_reset(robot, init_template, k_reset, prev=task)
  rdata     = sim.forward(sim.bind(dr_new.model_fields), rdata)  # ENV calls forward
  reset_state = EnvState(rdata, controller.reset(robot, ·, rdata, dr_new.gain_scale),
                         rtask, dr_new, latency_reset(first_obs), episode',
                         step_count=0, last_action=0)
  cont_state  = EnvState(data, cs, task, state.dr, latency, state.episode,
                         state.step_count + 1, action)
  state'    = merge_done(done, cont_state, reset_state)
              # implemented as plain tree_map(where) over the WHOLE EnvState
              # (no data.where(...) API exists on mjx.Data -- Phase 4 finding,
              # DECISIONS.md); correct under impl='jax', confirmed broken
              # under impl='warp' (Env raises at construction there for now)

  # obs contract: rows where done is False are BITWISE final_obs (no recompute,
  # no second noise draw); reset rows get the new episode's first obs, noised
  # with the NEW episode's OBS_NOISE key (also used to fill the ring buffer).
  obs  = select(done, first_obs_of_reset_rows, final_obs)
  info = {"final_obs": final_obs, "reward_terms": per_term,
          "metrics": task.metrics, "episode_steps": state.step_count + 1}
  return state', obs, total, term, trunc, info
```

**Auto-reset cost (stated honestly).** Every step samples a full-batch reset
(goal sampling + one `sim.forward` — collision detection + constraint
assembly, a nontrivial fraction of a physics step) and briefly holds a second
`SimData`. At `policy_decimation = 8` this is on the order of +10% physics
work. It buys: one fixed-shape XLA graph, zero host round-trips, per-episode
DR, and reset-state diversity. Phase 4 benchmarks it against the cached-pool
alternative (precompute P reset states at cold reset, index by episode
counter); if the delta exceeds ~5% we flip the default and record it in
DECISIONS.md (§13 Q8).

**Termination vs truncation contract** (Gymnasium semantics): `terminated` ⇒
value target 0 beyond it; `truncated` ⇒ learner must bootstrap
`V(final_obs)`. Because auto-reset is same-step, the returned obs at a done
step is the *new* episode's first observation — bootstrapping must use
`info["final_obs"]` (both fields, so asymmetric critics can bootstrap).
A conformance test locks this contract.

### 9.4 Adapters

```python
# envs/adapters.py
class GymnasiumVectorAdapter(gymnasium.vector.VectorEnv):
    metadata = {"autoreset_mode": gymnasium.vector.AutoresetMode.SAME_STEP}
    # Gymnasium 1.3.0: SAME_STEP => reset within the same step, final obs via
    # info — exactly what in-graph masked-where reset is. Declared explicitly.
    # Owns the ONLY mutable EnvState + the jitted step/reset fns.
    # single_observation_space = Box(-inf, inf, (D,)); single_action_space = Box(-1, 1, (A,))
    # info keys: "final_obs" (B, D), "final_privileged_obs" (B, P),
    #            "privileged_obs" (B, P), "reward_terms" (B, n_terms)
    # Device->host: ONE jax.device_get of the output pytree per step — the
    # single intentional sync, at the boundary only.

class GymnasiumEnvAdapter(gymnasium.Env):
    """Wraps GymnasiumVectorAdapter at B=1; unsqueeze/squeeze only. The
    single-env path IS the batched path — never a separate codepath."""
```

High-throughput training bypasses adapters: `scripts/train_collector.py`
demonstrates `lax.scan` over `env.step` with the trainer owning `EnvState`
and the `POLICY` stream, host transfer of `info["reward_terms"]`/metrics once
per rollout (this doubles as the throughput benchmark inner loop and the
integration check against an external library's vectorized API).

---

## 10. Reference tasks (scaffolding, not benchmarks)

Build order within Phase 4 is **manipulation-first** (program decision):
reach → grasp → walk_hold → velocity_track. Robot: **Unitree G1** (BSD-3,
Menagerie). Locomotion uses the MJX-tuned `g1_mjx.xml` (29 DoF); manipulation
uses `g1_with_hands.xml` (43 DoF, two 7-DoF three-finger hands) in a
project-owned scene (`robots/g1/scene_hands.xml`: table, object, contact
sensors; convex decomposition where geoms are concave — **no primitive finger
proxies needed under warp**). Assets vendored under `robots/g1/` with our
actuator conversion (D4) and added touch sensors (feet, torso, knees, palms,
fingertips).

**(a) `locomotion/velocity_track.py`.** Command `(B, 3)` `[vx, vy, yaw_rate]`,
uniform from curriculum-scaled ranges, resampled every `resample_interval_s`.
Deployable obs: `base_ang_vel`, `gravity_in_base`, `command`, `joint_pos_rel`,
`joint_vel`, `last_action`. Privileged: `base_lin_vel`, foot `contact_flags`,
`push_vel` (from `ctx.dr`), DR params (mass/friction multipliers from
`ctx.dr.model_fields`). Rewards (sign, intent in docstrings): `+track_lin_vel`,
`+track_ang_vel` (exp kernels), `−lin_vel_z`, `−ang_vel_xy`, `−torque`
(uses `tau_sq_mean`), `−action_rate`, `−joint_limit_proximity`,
`+feet_air_time` **gated on `|cmd| > deadband`** (otherwise trivially
exploitable by hopping in place — flagged per CLAUDE.md). Termination: base
height < threshold, tilt beyond limit, non-foot contact via torso/knee touch
sensors. Truncation 20 s. Controllers: `joint_position` (primary),
`joint_velocity`, `joint_torque`.

**(b) `manipulation/reach.py`** — pelvis welded, 29-DoF model, **contact-free
reach in v1**. Command: right-hand goal pose (position in workspace box +
quat wxyz), resampled on success-hold (no termination on success — keeps
episodes long and value targets smooth). Deployable obs: arm
`joint_pos/joint_vel` (via `robot.joint_indices`), hand `site_pose`, goal in
torso frame, `last_action`. Privileged: goal error components, fingertip
contact forces (grasp variant only). Rewards: `+reach_pos`, `+reach_ori`,
`+success_bonus` (sparse), `−action_rate`, `−joint_vel`. Controllers: all
five (`diff_ik`/`osc` with a hand `EffectorTask`; `joint_position` unchanged).
**Grasp is in v1 scope** (manipulation-first, warp primary): the table + box
grasp variant on `g1_with_hands.xml` follows immediately after reach —
`+lift`, `+grasp_contact` (fingertip touch sensors), termination on
object-below-table. Dexterous-hand training through this exact stack is
publicly proven (Playground's leap_hand / aero_hand envs run warp by
default). Precision-stacking extensions should watch mujoco_warp#1510
(mm-scale weld/stack oscillation vs classic MuJoCo).

**(c) `loco_manipulation/walk_hold.py`.** Command: (a)'s base velocity +
right-hand target pose fixed in the pelvis frame (tray-carry). Obs: union of
(a) + hand pose error (pos + axis-angle) + target. Rewards: (a)'s terms
**reused verbatim from `rewards/`** (the composability payoff) +
`+track_hand_pose`, `−hand_vel`. Termination: (a)'s falls; optional hand
deviation limit. Controllers: `joint_position` (whole-body learned) and
multi-effector `osc` (hand at priority 0, posture in nullspace) — this task
is the priority-stacking smoke test.

Tasks register in `envs/registry.py`; the smoke matrix is
**registry × `supported_controllers`**, and the test additionally asserts
unsupported combinations fail loudly at env construction.

---

## 11. Testing strategy (headless; GPU-first with a CPU reference core)

Shared infra: a frozen `TestTolerances` dataclass (no literals in tests); a
session-scoped fixture memoizing `(config) → (env, jitted fns)` — XLA
compiles, not steps, dominate CI cost; a `rollout()` helper (`lax.scan`,
single device→host transfer after the scan) + `rollout_fingerprint()`
(SHA-256 of canonical bytes). Two suites (CPU is no longer the gate, per the
program decision):
- **Reference suite** — `impl='jax'`, `JAX_PLATFORMS=cpu`, B=4: determinism
  fingerprints, canonical ordering, spec/RNG/reward/controller math, FD
  Jacobians. Still runs on any GPU-less machine and keeps the CLAUDE.md
  bit-reproducibility non-negotiable executable forever.
- **Primary suite** — `impl='warp'` on the 5090 box: the full smoke matrix,
  all contact-heavy manipulation tests, capacity/saturation checks,
  benchmarks.
- **Parity tests** — same scene, same torque sequence: jax-vs-warp
  trajectories agree within tolerance over a short horizon (catches impl
  divergence), alongside the classic-MuJoCo cross-check.
Long variants behind `@pytest.mark.slow`; persistent
`jax_compilation_cache_dir` for the jax impl.

**Phase 1 — sim core.** Passive 2 000-step rollout finite (`isfinite` over
`(T, B, nq/nv)` post-transfer); joint limits within soft-constraint slack;
same-seed → identical `rollout_fingerprint` (same jitted callable; cross-
process variant nightly); canonical ordering: `q_adr/v_adr/act_adr` match
`mj_name2id`-derived addresses, **and a fixture MJCF with permuted joint
declaration order yields bit-identical `robot.joint_pos`** — the test that
actually catches file-order reliance. Energy sanity (passive drop): energy
computed **on-device inside the rollout scan** (recorded as a `(T, B)` leaf);
flight regime `|E(t)−E(0)|/|E(0)| <` rtol; post-contact per-step energy gain
bounded (global monotonicity is deliberately not asserted — soft contacts
legally inject small energy); terminal E below E(0).

**Phase 2 — joint-space.** PD step response settles within tolerance
(different targets per batch row to catch broadcast bugs); `|tau| ≤
torque_limit` exact (the clamp is ours); control-mode switch via config
object edit only. C-MuJoCo cross-check: same state + torques stepped by
`mujoco.Rollout` (threaded, ≥ 3.2.7) and MJX within tolerance.

**Phase 3 — task-space.** FD Jacobian: central differences in the
`nv`-tangent space — root quaternion perturbed via `quat_mul(q, quat_exp(±ε/2
· e_i))`, never naive qpos addition; f32 tolerances mandatory, x64 variant in
a subprocess (x64 is process-global) nightly. DiffIK/OSC convergence to
**reachably sampled** targets (FK of a perturbed feasible posture) for
pose / position-only / orientation-only; nullspace non-interference: posture
on vs off changes primary-task terminal error by < ε.

**Phase 4 — env layer.** API conformance: 6-tuple shapes/dtypes/bounds;
`obs.deployable (B, D)` f32; term/trunc disjoint at the time limit; action
clipping equivalence; at a done step, returned obs is post-reset while
`info["final_obs"]` equals the pre-reset observation (bootstrapping
contract); non-done rows of obs are **bitwise** equal to `final_obs` rows.
Smoke: registry × supported_controllers, 5 policy steps, finite outputs;
unsupported combos raise at build. Auto-reset cost benchmark (§9.3).

**Phase 5 — sim-to-real hooks.** Privileged leak: structural check + sentinel
canary (privileged terms emit 1e6; assert absent from every deployable
element of a rollout). Latency: synthetic counter obs term (mirrored through
`TaskState` by a fixture task) shifts by exactly the sampled delay; action
latency via distinguishable per-step torque commands. Randomization: same
seeds → bit-equal DR fields; **stream isolation** (extra TASK_GOALS draws
leave DR draws unchanged — guaranteed by fold_in, tested anyway); per-episode
resampling actually changes fields after auto-reset (the regression test for
the closure-capture bug class); pushes off ⇒ bitwise-identical trajectories.
Capacity: an intentionally undersized `naconmax` scene must surface contact
saturation in `info` — never a silent pass (warp drops overflowed contacts
with only a kernel printf).

---

## 12. Performance & benchmarks

Definitions (fixed): `env-steps/sec = B × physics_steps / wall_s`;
`policy-steps/sec = B × policy_steps / wall_s`; ratio = `policy_decimation`.
`scripts/benchmark.py`: warmup excluded (absorbs compile), `block_until_ready`
fences around the timed region, pre-generated on-device actions (measures the
env, not action synthesis), optional `mlp_dummy` policy for end-to-end
numbers. Results append to `benchmarks/results.jsonl`
(git SHA, device, versions, B, rates, preset); per-device baselines in
`benchmarks/baselines/<device>.jsonl`; `compare_to_baseline` exits nonzero on
> 5% policy-steps/sec regression vs the same device+B — the CLAUDE.md rule as
a gate, with intentional changes updating the baseline in the same PR + a
DECISIONS.md note. GPU perf flags per current MJX guidance
(`--xla_gpu_triton_gemm_any=true`, Newton solver, reduced iterations, dense
Jacobian) live in the training preset, not code.

Warp-specific performance rules: `naconmax` is a TOTAL across worlds — size
it from viewer-measured per-world contact counts × B with headroom, and watch
the saturation metric (§3). Graph-capture hygiene is a first-class benchmark
axis: measure SPS across donation on/off × `graph_mode` warp/warp_staged,
because XLA buffer-pointer churn forces CUDA-graph recaptures (documented
~4× slowdown when it recaptures every step). Multi-GPU: `jax.pmap` does
**not** compose with the warp impl — the 4×5090 pattern is one process per
GPU (`CUDA_VISIBLE_DEVICES=i`) with rank-offset seeds, as the ecosystem does
(mjlab, Playground).

---

## 13. Open questions — your input wanted (defaults chosen; nothing blocks)

1. **Python 3.12 rebuild** (conflicts with CLAUDE.md "Python 3.10+"). Current
   JAX requires ≥ 3.12; the venv is 3.10 and empty. **Rec:** rebuild on 3.12
   (miniconda available), pin jax 0.11.0 / mujoco+mjx 3.10.0 / gymnasium
   1.3.0, and amend CLAUDE.md.
2. **Primary robot.** **Rec:** Unitree G1 — `g1_mjx.xml` (29 DoF, MJX-tuned,
   BSD-3) for locomotion + loco-manipulation; hands variant deferred (Q5).
   H1 has no MJX scene and no hands.
3. **Training impl.** **DECIDED (program decision, 2026-07-18):
   `impl='warp'` primary** — manipulation-first + throughput. `impl='jax'`
   stays as the determinism/correctness reference and CPU fallback. Phase 1
   includes a bake-off validating throughput, jax↔warp parity, and
   graph-capture behavior on the 5090s.
4. **Determinism.** Sharper with warp primary: released MuJoCo-Warp is NOT
   bit-deterministic on GPU at all (official FAQ; fix PR mujoco_warp#1422
   unmerged, quoted 30–80% cost when enabled). **Rec:** bit-repro tested on
   `impl='jax'` + CPU (mandatory, CI); warp runs same-seed statistically
   reproducible; adopt `opt.deterministic` when it merges. CLAUDE.md's
   determinism line needs this scoping — please confirm you accept it.
5. **Manipulation scope v1.** **DECIDED (manipulation-first): grasping is IN
   v1.** Order: reach (contact-free; proves controllers/specs) → grasp
   (table + box on `g1_with_hands.xml`, 43 DoF) on warp. Full convex
   mesh-mesh collision means no primitive finger proxies — only convex
   decomposition of concave geoms at the model level.
6. **Gymnasium autoreset mode.** **Rec:** declare `SAME_STEP` (exactly what
   in-graph masked reset is), `info["final_obs"]`/`"final_privileged_obs"`,
   conformance-tested against pinned Gymnasium 1.3.0.
7. **Reward dt-scaling.** **Rec:** `scale_by_dt=True` default (weights
   invariant to decimation changes; legged-gym convention). Changes the
   meaning of every weight — flagging since it affects your reward tuning.
8. **Auto-reset strategy.** **Rec:** fresh in-graph resampling per step
   (diversity + per-episode DR), benchmarked in Phase 4 vs a cached reset
   pool; flip default only if the measured cost exceeds ~5%.
9. **OSC on a floating base.** Plain OSC ignores contact constraints /
   underactuated base. **Rec:** v1 restricts effector tasks to limbs with
   posture on actuated dofs (documented approximation); contact-consistent
   whole-body control is a later level "-1" projector in `priority.py`.
10. **Torque-motor asset rule** (D4). Software PD at physics rate is explicit
    integration, while Menagerie's position actuators get implicit damping —
    the ported gains may need small retuning or a smaller `physics_dt`.
    **Rec:** keep D4 (required for config-only mode switching + gain DR),
    validate stability against Menagerie gains in Phase 2, record outcome in
    DECISIONS.md.
11. **DR whitelist v1.** **Rec:** mass, inertia, friction, damping, armature,
    frictionloss, PD-gain multipliers, qpos0 offsets; contact `solref/solimp`
    behind a separate opt-in flag (bad ranges destabilize the solver
    silently). (Warp supports the same tree_replace/in_axes pattern over 107
    batchable Model fields — verified; Playground's G1 randomizer runs on
    warp unchanged.)
12. **DR resample cadence under warp graph capture.** Per-episode in-graph
    resampling (our default) changes buffer *contents* (fine) but must never
    change buffer *pointers* (the recapture trap). **Rec:** keep
    `per_episode`, verify zero recaptures in the Phase-1 bake-off; fall back
    to `cold_reset_only` if throughput degrades.
13. **Using all 4 GPUs.** `pmap` doesn't compose with warp. **Rec:** start
    with independent per-GPU runs (seed sweeps — usually the highest-value
    use of 4 GPUs in research); add one-process-per-GPU data-parallel
    gradient sync only when a single 5090 saturates.

## 14. CLAUDE.md items flagged (not silently worked around)

- "Python 3.10+" → needs 3.12 (Q1).
- "bit-reproducible on the same device" → scoped: CPU always, GPU opt-in (Q4).
- "MuJoCo (CPU) + MJX (GPU-batched)" → implemented as MJX (warp primary, jax
  reference) + classic MuJoCo for viz/cross-check only; a threaded C-MuJoCo
  *training* backend is not planned (single batched codepath wins).
- "All tests run … without a GPU" → relaxed per the 2026-07-18 program
  decision: the primary suite targets the GPU box; a CPU-capable reference
  core (determinism, ordering, controller math) is retained (§11).

## 15. Build order (unchanged from your phase plan)

Phase 1 maps to §0 (env rebuild), §1, §3, §4 + Phase-1 tests, **plus the
backend bake-off**: the G1 scene stepped on both impls — SPS, jax↔warp
parity, donation × graph_mode recapture behavior, and DR-fields-in-EnvState
under CUDA-graph capture (§13 Q12). Phase 2 → §5.1–5.3; Phase 3 → §5.4–5.5;
Phase 4 → §9–10, **built manipulation-first: reach → grasp → walk_hold →
velocity_track**; Phase 5 → §6.3, §7, §8, §11–12, README + DECISIONS.md
(seeded with the decisions marked above).
