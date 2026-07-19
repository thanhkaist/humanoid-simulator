"""MjxSim: the batched physics backend.

All ``jax.vmap`` machinery over unbatched ``mjx.*`` kernels lives in this
file and nowhere else. Everything above the sim works directly against
explicit ``(B, ...)`` leading dims.

The ACTIVE model is always threaded explicitly through ``step``/``forward``
and the dynamics accessors: domain-randomized leaves are traced values inside
``EnvState``, never closure constants (closure capture would bake DR values
into the jaxpr and silently freeze them).

Implementation notes (pinned mujoco/mujoco-mjx 3.10.0):
- Mass matrix storage is impl-private; always densify via public
  ``mjx.full_m(m, d)``.
- ``mjx.jac(m, d, point, body_id)`` returns ``jacp``/``jacr`` each with shape
  (nv, 3) — TRANSPOSED relative to C MuJoCo's (3, nv). Accessors transpose
  and stack to (B, 6, nv).
- Under ``impl='warp'``, contact arrays are private: task-facing contact data
  comes exclusively from MJCF sensors (see ``Robot``); keyframes are resolved
  on the host model at init.
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import mujoco
from jaxtyping import Array, Float
from mujoco import mjx

from configs.sim import SimConfig
from sim.spatial import quat_from_mat3
from sim.types import SimData


class MjxSim:
    """Backend-agnostic batched physics. All methods are pure jax functions:
    traceable, jit-safe, no side effects, no host syncs."""

    def __init__(
        self,
        cfg: SimConfig,
        mj_model: mujoco.MjModel,
        mjx_model: mjx.Model,
        dr_fields: tuple[str, ...] = (),
    ) -> None:
        """Args:
        cfg: backend configuration.
        mj_model: host model (keyframes, name->id, viz; never enters jit).
        mjx_model: device model from ``sim.loading.load_model``.
        dr_fields: static set of mjx.Model field names that carry a leading
            (B, ...) batch dim under domain randomization. Fixed for the
            Sim's lifetime — it is the vmap in_axes spec for every internal
            mjx call. Changing the SET recompiles; resampling VALUES does not.
        """
        self.cfg = cfg
        self.mj_model = mj_model
        self.nominal_model = mjx_model
        self.nq: int = mj_model.nq
        self.nv: int = mj_model.nv
        self.nu: int = mj_model.nu
        self.physics_dt: float = cfg.physics_dt

        self.dr_fields: tuple[str, ...] = tuple(sorted(dr_fields))
        if self.dr_fields:
            axes = jax.tree.map(lambda _: None, mjx_model)
            axes = axes.tree_replace({f: 0 for f in self.dr_fields})
            self._model_axes = axes
        else:
            self._model_axes = None

    # ------------------------------------------------------------------ model

    def bind(self, dr_values: Mapping[str, jax.Array] | None) -> mjx.Model:
        """Return the ACTIVE model: nominal leaves + DR-batched leaves.

        ``dr_values`` maps field name -> (B, ...) traced array. The key set
        must equal the ``dr_fields`` fixed at construction.
        """
        if not dr_values:
            return self.nominal_model
        if tuple(sorted(dr_values)) != self.dr_fields:
            raise ValueError(
                f"DR field set {sorted(dr_values)} != configured {self.dr_fields}; "
                "changing WHICH fields are randomized is a reconfiguration."
            )
        return self.nominal_model.tree_replace(dict(dr_values))

    # ------------------------------------------------------------------- data

    def _make_data_kwargs(self) -> dict:
        kwargs: dict = {"impl": self.cfg.impl}
        if self.cfg.impl == "warp":
            if self.cfg.naconmax is not None:
                kwargs["naconmax"] = self.cfg.naconmax
            if self.cfg.njmax is not None:
                kwargs["njmax"] = self.cfg.njmax
        return kwargs

    def _forward_nominal(self, data: SimData) -> SimData:
        """forward() against the NOMINAL model specifically, always
        ``in_axes=(None, 0)`` regardless of ``self._model_axes``. Used by
        make_data/init_data, which produce a baseline snapshot before any DR
        binding is decided -- unlike ``forward()``/``step()``, whose caller
        always supplies the ACTIVE (possibly DR-bound) model explicitly, this
        internal pass is intentionally against the unbatched nominal model,
        so it must not be routed through the active-model vmap in_axes spec
        (doing so crashes as soon as any field is actually randomized: the
        nominal model's DR leaves have no batch dimension to vmap over)."""

        def _one(m: mjx.Model, d: SimData) -> SimData:
            return mjx.forward(m, d)

        return jax.vmap(_one, in_axes=(None, 0))(self.nominal_model, data)

    def make_data(self, batch_size: int) -> SimData:
        """Fresh batched data at qpos0, zero velocity, forward() applied
        against the NOMINAL model (a pre-DR baseline; the caller re-forwards
        against the active model after binding DR and editing qpos/qvel)."""
        kwargs = self._make_data_kwargs()

        def _single(_: jax.Array) -> SimData:
            return mjx.make_data(self.mj_model, **kwargs)

        data = jax.vmap(_single)(jnp.arange(batch_size))
        return self._forward_nominal(data)

    def init_data(
        self,
        batch_size: int,
        qpos: Float[Array, "B nq"] | None = None,
        qvel: Float[Array, "B nv"] | None = None,
        keyframe: str | None = None,
    ) -> SimData:
        """make_data, overwrite qpos/qvel, forward() so derived quantities are
        consistent. Keyframes resolve on the HOST model (device models may not
        carry key_* fields under impl='warp')."""
        data = self.make_data(batch_size)
        if keyframe is not None:
            key = self.mj_model.keyframe(keyframe)
            kq = jnp.broadcast_to(jnp.asarray(key.qpos, jnp.float32), (batch_size, self.nq))
            kv = jnp.broadcast_to(jnp.asarray(key.qvel, jnp.float32), (batch_size, self.nv))
            data = data.replace(qpos=kq, qvel=kv)
        if qpos is not None:
            data = data.replace(qpos=qpos)
        if qvel is not None:
            data = data.replace(qvel=qvel)
        return self._forward_nominal(data)

    # ---------------------------------------------------------------- physics

    def step(
        self, model: mjx.Model, data: SimData, tau: Float[Array, "B nu"]
    ) -> SimData:
        """Advance exactly ONE physics step of physics_dt with ctrl := tau
        (ACTUATOR order). Decimation scans live in the Env layer, never here."""

        def _one(m: mjx.Model, d: SimData, t: jax.Array) -> SimData:
            return mjx.step(m, d.replace(ctrl=t))

        return jax.vmap(_one, in_axes=(self._model_axes, 0, 0))(model, data, tau)

    def forward(self, model: mjx.Model, data: SimData) -> SimData:
        """Recompute all derived quantities after qpos/qvel surgery (reset),
        without integrating. The ENV is responsible for calling this after
        Task.reset edits state."""

        def _one(m: mjx.Model, d: SimData) -> SimData:
            return mjx.forward(m, d)

        return jax.vmap(_one, in_axes=(self._model_axes, 0))(model, data)

    # -------------------------------------------------------------- accessors

    def mass_matrix(self, model: mjx.Model, data: SimData) -> Float[Array, "B nv nv"]:
        """Dense joint-space inertia matrix via public mjx.full_m."""
        return jax.vmap(mjx.full_m, in_axes=(self._model_axes, 0))(model, data)

    def site_jacobian(
        self, model: mjx.Model, data: SimData, site_id: int
    ) -> Float[Array, "B 6 nv"]:
        """Rows [linear(3); angular(3)], world frame, at the site position."""
        body_id = int(self.mj_model.site_bodyid[site_id])

        def _one(m: mjx.Model, d: SimData) -> jax.Array:
            jacp, jacr = mjx.jac(m, d, d.site_xpos[site_id], body_id)
            return jnp.concatenate([jacp.T, jacr.T], axis=0)  # (6, nv)

        return jax.vmap(_one, in_axes=(self._model_axes, 0))(model, data)

    def body_jacobian(
        self, model: mjx.Model, data: SimData, body_id: int
    ) -> Float[Array, "B 6 nv"]:
        """Rows [linear(3); angular(3)], world frame, at the body frame origin."""

        def _one(m: mjx.Model, d: SimData) -> jax.Array:
            jacp, jacr = mjx.jac(m, d, d.xpos[body_id], body_id)
            return jnp.concatenate([jacp.T, jacr.T], axis=0)

        return jax.vmap(_one, in_axes=(self._model_axes, 0))(model, data)

    def body_pose(self, data: SimData, body_id: int) -> Float[Array, "B 7"]:
        """World pos(3) + quat wxyz(4) of a body frame. SI, radians."""
        return jnp.concatenate([data.xpos[:, body_id], data.xquat[:, body_id]], axis=-1)

    def site_pose(self, data: SimData, site_id: int) -> Float[Array, "B 7"]:
        """World pos(3) + quat wxyz(4) of a site frame (from site_xmat)."""
        mat = data.site_xmat[:, site_id].reshape(-1, 3, 3)
        return jnp.concatenate([data.site_xpos[:, site_id], quat_from_mat3(mat)], axis=-1)

    # ------------------------------------------------------------ diagnostics

    def contact_capacity_used(self, data: SimData) -> dict[str, jax.Array] | None:
        """Contact/constraint buffer saturation fractions (warp impl only).

        Under impl='warp', naconmax/njmax overflow silently drops
        contacts/constraints (kernel printf only) — the Env surfaces these
        fractions in ``info`` unconditionally; anything approaching 1.0 means
        the physics is silently degrading and capacities must be raised.
        Returns None on impl='jax', whose contact set is statically padded
        and cannot overflow.

        Note: capacity counters are only reachable via the private
        ``data._impl`` (DataWarp) — a documented, diagnostics-only exception
        to the public-mjx-API rule (DECISIONS.md); physics never reads it.
        """
        if self.cfg.impl == "jax":
            return None
        impl = data._impl  # DataWarp; verified fields: nacon (1,), nefc (B,)
        return {
            "nacon_frac": impl.nacon[0] / impl.naconmax,
            "nefc_frac_max": impl.nefc.max() / impl.njmax,
        }
