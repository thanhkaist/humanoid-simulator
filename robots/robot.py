"""The Robot abstraction: canonical joint ordering and named accessors.

``Robot`` is a static, frozen object built once at env creation. Jitted
functions close over it, so its name->index dicts resolve at trace time and
its index arrays become device constants — named accessors are free at
runtime. It is NOT a pytree and never carries per-env state.

Non-negotiable (CLAUDE.md): the canonical joint order is the explicit
``RobotConfig.joint_names`` tuple — never model-file declaration order,
never name sorting. All obs/action indexing goes through the accessors here.

Quaternions are ``(w, x, y, z)``, SI units, radians throughout.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from jaxtyping import Array, Bool, Float, Int

from configs.robot import RobotConfig
from sim.spatial import quat_rotate, quat_rotate_inv
from sim.types import SimData

if TYPE_CHECKING:  # avoid import cycle at runtime; sim is passed in
    from mujoco import mjx

    from sim.mjx_sim import MjxSim

_ALLOWED_TYPES = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)
_JOINT_QPOS_SIZE = {
    mujoco.mjtJoint.mjJNT_FREE: 7,
    mujoco.mjtJoint.mjJNT_BALL: 4,
    mujoco.mjtJoint.mjJNT_SLIDE: 1,
    mujoco.mjtJoint.mjJNT_HINGE: 1,
}
_JOINT_DOF_SIZE = {
    mujoco.mjtJoint.mjJNT_FREE: 6,
    mujoco.mjtJoint.mjJNT_BALL: 3,
    mujoco.mjtJoint.mjJNT_SLIDE: 1,
    mujoco.mjtJoint.mjJNT_HINGE: 1,
}


class RobotBuildError(ValueError):
    """Raised on any canonical-ordering / actuator-mapping violation.

    Always a hard error at build time on the host — never a warning, never
    deferred to step time.
    """


def _names(m: mujoco.MjModel, objtype: mujoco.mjtObj, count: int) -> list[str]:
    return [mujoco.mj_id2name(m, objtype, i) or f"<unnamed {i}>" for i in range(count)]


@dataclass(frozen=True)
class Robot:
    """Static robot description with named, batched accessors.

    Built via :meth:`Robot.build`. Dynamics accessors that need the mass
    matrix / Jacobians delegate to the ``sim`` backend (which knows the
    domain-randomization batch axes of the active model).
    """

    mj_model: mujoco.MjModel
    cfg: RobotConfig
    nj: int
    nu: int
    nq: int
    nv: int
    # Index arrays (int32 device constants), canonical order:
    q_adr: Int[Array, "nj"]
    v_adr: Int[Array, "nj"]
    act_adr: Int[Array, "nu"]        # actuator i -> canonical joint index
    joint_to_act: Int[Array, "nj"]   # canonical joint j -> actuator index
    root_q_adr: int                  # start of free-joint qpos block; -1 if fixed
    root_v_adr: int
    # Limits & defaults (canonical order unless stated; SI, radians):
    q_lo: Float[Array, "nj"]
    q_hi: Float[Array, "nj"]
    vel_limit: Float[Array, "nj"]
    torque_limit: Float[Array, "nu"]  # ACTUATOR order (matches tau/ctrl)
    default_qpos: Float[Array, "nq"]
    default_joint_pos: Float[Array, "nj"]
    # Host-side name caches (trace-time resolution only):
    _joint_index: dict[str, int] = field(repr=False)
    _body_ids: dict[str, int] = field(repr=False)
    _site_ids: dict[str, int] = field(repr=False)
    _sensor_slices: dict[str, tuple[int, int]] = field(repr=False)
    _nominal_site_pos: dict[str, Float[Array, "3"]] = field(repr=False)
    sim: "MjxSim | None" = None

    # ------------------------------------------------------------------ build

    @staticmethod
    def build(
        cfg: RobotConfig, mj_model: mujoco.MjModel, sim: "MjxSim | None" = None
    ) -> "Robot":
        """Validate the model against the canonical config and precompute
        index arrays. All checks are hard errors (RobotBuildError)."""
        m = mj_model
        errors: list[str] = []
        all_joints = _names(m, mujoco.mjtObj.mjOBJ_JOINT, m.njnt)

        # 1. Existence (collect ALL missing names, with near-miss hints).
        wanted = (
            list(cfg.joint_names)
            + ([cfg.root_joint] if cfg.root_joint else [])
            + list(cfg.extra_joint_names)
        )
        for name in wanted:
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name) < 0:
                hint = difflib.get_close_matches(name, all_joints, n=1)
                errors.append(
                    f"joint '{name}' not in model"
                    + (f" (did you mean '{hint[0]}'?)" if hint else "")
                )
        if errors:
            raise RobotBuildError("; ".join(errors))

        # 2. No duplicates.
        if len(set(cfg.joint_names)) != len(cfg.joint_names):
            dupes = sorted(
                {n for n in cfg.joint_names if cfg.joint_names.count(n) > 1}
            )
            raise RobotBuildError(f"duplicate canonical joint names: {dupes}")
        overlap = (set(cfg.joint_names) | {cfg.root_joint}) & set(cfg.extra_joint_names)
        if overlap:
            raise RobotBuildError(
                f"extra_joint_names overlaps canonical/root joints: {sorted(overlap)}"
            )

        jids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in cfg.joint_names]
        )
        root_id = (
            mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, cfg.root_joint)
            if cfg.root_joint
            else -1
        )
        extra_ids = np.array(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in cfg.extra_joint_names],
            dtype=np.int64,
        )

        # 3. Joint types.
        for name, j in zip(cfg.joint_names, jids):
            if m.jnt_type[j] not in _ALLOWED_TYPES:
                errors.append(
                    f"canonical joint '{name}' must be hinge/slide "
                    f"(got type {m.jnt_type[j]}; flatten ball joints in the asset)"
                )
        if root_id >= 0 and m.jnt_type[root_id] != mujoco.mjtJoint.mjJNT_FREE:
            errors.append(f"root joint '{cfg.root_joint}' is not a free joint")

        # 4. Coverage: every model joint is the root, canonical, or a
        # declared extra (non-robot) joint.
        covered = (
            set(jids.tolist())
            | ({root_id} if root_id >= 0 else set())
            | set(extra_ids.tolist())
        )
        for j in range(m.njnt):
            if j not in covered:
                errors.append(
                    f"model joint '{all_joints[j]}' is neither root, canonical, nor "
                    "declared in extra_joint_names — every joint must be accounted for"
                )
        nj = len(cfg.joint_names)
        has_root = root_id >= 0
        extra_nq = sum(_JOINT_QPOS_SIZE[mujoco.mjtJoint(m.jnt_type[j])] for j in extra_ids)
        extra_nv = sum(_JOINT_DOF_SIZE[mujoco.mjtJoint(m.jnt_type[j])] for j in extra_ids)
        expected_nq = 7 * has_root + nj + extra_nq
        expected_nv = 6 * has_root + nj + extra_nv
        if m.nq != expected_nq or m.nv != expected_nv:
            errors.append(
                f"dof arithmetic mismatch: nq={m.nq}, nv={m.nv} vs "
                f"expected nq={expected_nq}, nv={expected_nv}"
            )
        if errors:
            raise RobotBuildError("; ".join(errors))

        # 5. Actuator mapping: joint transmission, bijective onto canonical.
        canon_of_jid = {int(j): k for k, j in enumerate(jids)}
        act_adr = np.full(m.nu, -1)
        for i in range(m.nu):
            aname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or str(i)
            if m.actuator_trntype[i] != mujoco.mjtTrn.mjTRN_JOINT:
                errors.append(f"actuator '{aname}' must use a joint transmission")
                continue
            tj = int(m.actuator_trnid[i, 0])
            if tj not in canon_of_jid:
                errors.append(f"actuator '{aname}' drives non-canonical joint")
                continue
            act_adr[i] = canon_of_jid[tj]
        counts = np.bincount(act_adr[act_adr >= 0], minlength=nj)
        for k, c in enumerate(counts):
            if c != 1:
                errors.append(
                    f"canonical joint '{cfg.joint_names[k]}' has {c} actuators "
                    "(exactly one required)"
                )
        if m.nu != nj:
            errors.append(f"nu={m.nu} != nj={nj}: every canonical joint needs one actuator")
        if errors:
            raise RobotBuildError("; ".join(errors))
        joint_to_act = np.argsort(act_adr)

        # 6. Limits. Position limits must exist; torque limit sourced from
        # actuator forcerange -> joint actuatorfrcrange -> config override.
        q_lo, q_hi = np.zeros(nj), np.zeros(nj)
        for k, (name, j) in enumerate(zip(cfg.joint_names, jids)):
            if not m.jnt_limited[j]:
                errors.append(f"canonical joint '{name}' has no MJCF range")
                continue
            q_lo[k], q_hi[k] = m.jnt_range[j]
        torque_limit = np.zeros(m.nu)
        for i in range(m.nu):
            k = int(act_adr[i])
            name = cfg.joint_names[k]
            j = int(jids[k])
            if m.actuator_forcelimited[i]:
                lo, hi = m.actuator_forcerange[i]
            elif m.jnt_actfrclimited[j]:
                lo, hi = m.jnt_actfrcrange[j]
            elif cfg.torque_limits and name in cfg.torque_limits:
                hi = float(cfg.torque_limits[name])
                lo = -hi
            else:
                errors.append(
                    f"no torque limit for '{name}': set actuator forcerange, "
                    "joint actuatorfrcrange, or RobotConfig.torque_limits — "
                    "refusing to guess"
                )
                continue
            if not (lo < 0.0 < hi):
                errors.append(f"torque range for '{name}' must straddle 0, got [{lo}, {hi}]")
                continue
            torque_limit[i] = min(-lo, hi)
        if errors:
            raise RobotBuildError("; ".join(errors))

        vel_limit = np.array(
            [
                (cfg.velocity_limits or {}).get(n, np.inf)
                for n in cfg.joint_names
            ]
        )

        # 7. Default pose.
        q_adr = m.jnt_qposadr[jids].astype(np.int32)
        v_adr = m.jnt_dofadr[jids].astype(np.int32)
        default_qpos = np.array(m.qpos0, dtype=np.float64).copy()
        if isinstance(cfg.default_pose, str):
            try:
                key_qpos = np.array(m.keyframe(cfg.default_pose).qpos)
            except KeyError as exc:
                raise RobotBuildError(
                    f"keyframe '{cfg.default_pose}' not found; model has "
                    f"{_names(m, mujoco.mjtObj.mjOBJ_KEY, m.nkey)}"
                ) from exc
            # Only overwrite the ROBOT's own qpos slots (canonical joints +
            # free-base root, if any) from the keyframe. A keyframe authored
            # for a smaller (robot-only) model gets compile-time zero-padded
            # for any DOFs added later by scene objects (extra_joint_names)
            # -- wholesale-replacing default_qpos with it would teleport
            # those objects to the origin every reset instead of leaving
            # them at their MJCF-authored qpos0 pose.
            default_qpos[q_adr] = key_qpos[q_adr]
            if root_id >= 0:
                root_q_adr = int(m.jnt_qposadr[root_id])
                default_qpos[root_q_adr:root_q_adr + 7] = key_qpos[root_q_adr:root_q_adr + 7]
        elif cfg.default_pose:
            missing = set(cfg.joint_names) - set(cfg.default_pose)
            if missing:
                raise RobotBuildError(
                    f"default_pose dict must cover all canonical joints; missing {sorted(missing)}"
                )
            for k, name in enumerate(cfg.joint_names):
                default_qpos[q_adr[k]] = cfg.default_pose[name]
        default_joint_pos = default_qpos[q_adr]
        bad = (default_joint_pos < q_lo) | (default_joint_pos > q_hi)
        if bad.any():
            names = [cfg.joint_names[k] for k in np.flatnonzero(bad)]
            raise RobotBuildError(f"default pose outside joint limits for {names}")

        # 8. Sensor / site / body caches (host-side, trace-time use only).
        sensor_slices: dict[str, tuple[int, int]] = {}
        for s in range(m.nsensor):
            sname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SENSOR, s)
            if sname:
                sensor_slices[sname] = (int(m.sensor_adr[s]), int(m.sensor_dim[s]))
        for sname in cfg.contact_sensors:
            if sname not in sensor_slices:
                raise RobotBuildError(f"contact sensor '{sname}' not in model")
        site_ids = {
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s): s
            for s in range(m.nsite)
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, s)
        }
        for sname in cfg.ee_sites:
            if sname not in site_ids:
                raise RobotBuildError(f"ee site '{sname}' not in model")
        body_ids = {
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b
            for b in range(m.nbody)
            if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        }

        # Precompute each ee_site's world position at the canonical default
        # pose via plain-MuJoCo kinematics (host-side, once, never re-run):
        # a fixed anchor a Task can read without forward-kinematics-on-data,
        # which it structurally cannot refresh itself (Task.reset only edits
        # qpos/qvel; the ENV calls sim.forward afterwards).
        nominal_data = mujoco.MjData(m)
        nominal_data.qpos[:] = default_qpos
        mujoco.mj_kinematics(m, nominal_data)
        nominal_site_pos = {
            name: jnp.asarray(nominal_data.site_xpos[site_ids[name]], jnp.float32)
            for name in cfg.ee_sites
        }

        return Robot(
            mj_model=m,
            cfg=cfg,
            nj=nj,
            nu=int(m.nu),
            nq=int(m.nq),
            nv=int(m.nv),
            q_adr=jnp.asarray(q_adr),
            v_adr=jnp.asarray(v_adr),
            act_adr=jnp.asarray(act_adr.astype(np.int32)),
            joint_to_act=jnp.asarray(joint_to_act.astype(np.int32)),
            root_q_adr=int(m.jnt_qposadr[root_id]) if has_root else -1,
            root_v_adr=int(m.jnt_dofadr[root_id]) if has_root else -1,
            q_lo=jnp.asarray(q_lo, jnp.float32),
            q_hi=jnp.asarray(q_hi, jnp.float32),
            vel_limit=jnp.asarray(vel_limit, jnp.float32),
            torque_limit=jnp.asarray(torque_limit, jnp.float32),
            default_qpos=jnp.asarray(default_qpos, jnp.float32),
            default_joint_pos=jnp.asarray(default_joint_pos, jnp.float32),
            _joint_index={n: k for k, n in enumerate(cfg.joint_names)},
            _body_ids=body_ids,
            _site_ids=site_ids,
            _sensor_slices=sensor_slices,
            _nominal_site_pos=nominal_site_pos,
            sim=sim,
        )

    # ------------------------------------------------------- joint accessors

    def joint_pos(self, data: SimData) -> Float[Array, "B nj"]:
        """Canonical-order joint positions (rad | m)."""
        return jnp.take(data.qpos, self.q_adr, axis=1)

    def joint_vel(self, data: SimData) -> Float[Array, "B nj"]:
        """Canonical-order joint velocities (rad/s | m/s)."""
        return jnp.take(data.qvel, self.v_adr, axis=1)

    def joint_indices(self, names: tuple[str, ...]) -> Int[Array, "k"]:
        """Named subset -> canonical indices (host-resolved, static).

        The ONLY sanctioned way to select joint subsets — no hand-written
        index slices anywhere.
        """
        return jnp.asarray([self._joint_index[n] for n in names], jnp.int32)

    def to_actuator_order(self, x: Float[Array, "B nj"]) -> Float[Array, "B nu"]:
        """Canonical-joint vector -> actuator order. The ONLY sanctioned path
        for producing tau / data.ctrl vectors."""
        return jnp.take(x, self.act_adr, axis=1)

    # -------------------------------------------------------- root accessors

    def _require_root(self) -> None:
        if self.root_q_adr < 0:
            raise ValueError(f"robot '{self.cfg.name}' has a fixed base")

    def root_pose(self, data: SimData) -> Float[Array, "B 7"]:
        """World position (3) + quaternion wxyz (4) of the floating base."""
        self._require_root()
        return jax.lax.dynamic_slice_in_dim(data.qpos, self.root_q_adr, 7, axis=1)

    def root_quat(self, data: SimData) -> Float[Array, "B 4"]:
        """Base orientation quaternion (w, x, y, z)."""
        self._require_root()
        return jax.lax.dynamic_slice_in_dim(data.qpos, self.root_q_adr + 3, 4, axis=1)

    def root_vel(self, data: SimData) -> Float[Array, "B 6"]:
        """[linear (3), angular (3)] base velocity, WORLD frame.

        MuJoCo free-joint qvel stores linear velocity in the world frame and
        angular velocity in the body frame; this accessor rotates the angular
        part into the world frame so downstream code never sees the raw
        convention (cross-checked against classic MuJoCo in tests).
        """
        self._require_root()
        lin = jax.lax.dynamic_slice_in_dim(data.qvel, self.root_v_adr, 3, axis=1)
        ang_body = jax.lax.dynamic_slice_in_dim(data.qvel, self.root_v_adr + 3, 3, axis=1)
        return jnp.concatenate([lin, quat_rotate(self.root_quat(data), ang_body)], axis=-1)

    def root_vel_base(self, data: SimData) -> Float[Array, "B 6"]:
        """[linear (3), angular (3)] base velocity in the BASE frame — the
        standard proprioceptive observation."""
        self._require_root()
        quat = self.root_quat(data)
        lin = jax.lax.dynamic_slice_in_dim(data.qvel, self.root_v_adr, 3, axis=1)
        ang_body = jax.lax.dynamic_slice_in_dim(data.qvel, self.root_v_adr + 3, 3, axis=1)
        return jnp.concatenate([quat_rotate_inv(quat, lin), ang_body], axis=-1)

    def gravity_in_base(self, data: SimData) -> Float[Array, "B 3"]:
        """Unit gravity direction in the base frame (IMU-derivable)."""
        down = jnp.array([0.0, 0.0, -1.0], jnp.float32)
        return quat_rotate_inv(self.root_quat(data), jnp.broadcast_to(down, (data.qpos.shape[0], 3)))

    # ---------------------------------------------------- body/site accessors

    def body_id(self, name: str) -> int:
        return self._body_ids[name]

    def site_id(self, name: str) -> int:
        return self._site_ids[name]

    def body_pose(self, data: SimData, name: str) -> Float[Array, "B 7"]:
        """World pos (3) + quat wxyz (4) of a named body."""
        i = self._body_ids[name]
        return jnp.concatenate([data.xpos[:, i], data.xquat[:, i]], axis=-1)

    def site_pose(self, data: SimData, name: str) -> Float[Array, "B 7"]:
        """World pos (3) + quat wxyz (4) of a named site."""
        self._need_sim()
        return self.sim.site_pose(data, self._site_ids[name])  # type: ignore[union-attr]

    def nominal_site_pos(self, name: str) -> Float[Array, "3"]:
        """World-frame position of a named ``ee_sites`` site at the robot's
        canonical default pose (``default_qpos``) -- a fixed, precomputed
        anchor, NOT read from any live ``data``. Use this wherever a task
        needs a "rest position" reference during ``reset``/``auto_reset``:
        those hooks only edit qpos/qvel (the ENV calls ``sim.forward``
        afterwards), so reading ``site_pose(data, ...)`` there returns stale
        forward-kinematics from before the just-written qpos."""
        return self._nominal_site_pos[name]

    # ------------------------------------------------------ dynamics (via sim)

    def _need_sim(self) -> None:
        if self.sim is None:
            raise RuntimeError("Robot built without a sim backend reference")

    def mass_matrix(self, model: "mjx.Model", data: SimData) -> Float[Array, "B nv nv"]:
        """Dense joint-space inertia (B, nv, nv) for the ACTIVE model."""
        self._need_sim()
        return self.sim.mass_matrix(model, data)  # type: ignore[union-attr]

    def site_jacobian(
        self, model: "mjx.Model", data: SimData, name: str
    ) -> Float[Array, "B 6 nv"]:
        """World-frame site Jacobian, rows [linear(3); angular(3)]."""
        self._need_sim()
        return self.sim.site_jacobian(model, data, self._site_ids[name])  # type: ignore[union-attr]

    def site_vel(self, model: "mjx.Model", data: SimData, name: str) -> Float[Array, "B 6"]:
        """World-frame site spatial velocity [linear(3); angular(3)] = J @ qvel.
        No dedicated MJX field exists for this; computed via the Jacobian."""
        jac = self.site_jacobian(model, data, name)
        return jnp.einsum("bij,bj->bi", jac, data.qvel)

    def bias_forces(self, data: SimData) -> Float[Array, "B nv"]:
        """qfrc_bias: Coriolis + centrifugal + gravity (consumed by OSC)."""
        return data.qfrc_bias

    # -------------------------------------------------------- sensor contacts

    def sensor(self, data: SimData, name: str) -> Float[Array, "B s"]:
        """Named slice of data.sensordata (the only task-facing sensor path)."""
        adr, dim = self._sensor_slices[name]
        return jax.lax.dynamic_slice_in_dim(data.sensordata, adr, dim, axis=1)

    def contact_force(self, data: SimData, sensor_name: str) -> Float[Array, "B s"]:
        """Raw reading of a configured touch/force sensor."""
        if sensor_name not in self.cfg.contact_sensors:
            raise KeyError(f"'{sensor_name}' is not in RobotConfig.contact_sensors")
        return self.sensor(data, sensor_name)

    def contact_flags(self, data: SimData) -> Bool[Array, "B n_sensors"]:
        """Per configured contact sensor: force norm > threshold (config)."""
        batch = data.qpos.shape[0]
        if not self.cfg.contact_sensors:
            return jnp.zeros((batch, 0), bool)
        norms = [
            jnp.linalg.norm(self.sensor(data, n), axis=-1)
            for n in self.cfg.contact_sensors
        ]
        return jnp.stack(norms, axis=-1) > self.cfg.contact_force_threshold
