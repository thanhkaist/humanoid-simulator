"""Quaternion exponential/log maps and the orientation-error convention used
by DifferentialIKController and OperationalSpaceController.

Convention (restated per CLAUDE.md): quaternions are ``(w, x, y, z)``,
radians, world-frame axis-angle errors. Reuses ``quat_mul``/``quat_conj``
from ``sim.spatial`` rather than duplicating them.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from sim.spatial import quat_conj, quat_mul

_EPS = 1e-8


def quat_to_rotvec(q: Float[Array, "... 4"]) -> Float[Array, "... 3"]:
    """(w, x, y, z) unit quaternion -> axis-angle rotation vector, radians.

    Sign-flipped so w >= 0 (shortest-arc); the angle/|xyz| coefficient is
    replaced by its limit (2.0) below ``_EPS`` rather than dividing by a
    near-zero norm, which is safe (not a full Taylor series, but exact in
    the only place it matters: the limit is used precisely when xyz -> 0,
    at which point the resulting rotvec is itself ~0 regardless).
    """
    q = jnp.where(q[..., :1] < 0.0, -q, q)
    w = q[..., 0]
    xyz = q[..., 1:]
    xyz_norm = jnp.linalg.norm(xyz, axis=-1)
    angle = 2.0 * jnp.arctan2(xyz_norm, w)
    coeff = jnp.where(xyz_norm < _EPS, 2.0, angle / jnp.maximum(xyz_norm, _EPS))
    return coeff[..., None] * xyz


def quat_exp(rotvec: Float[Array, "... 3"]) -> Float[Array, "... 4"]:
    """Axis-angle rotation vector (radians) -> unit quaternion (w, x, y, z).

    The inverse map of :func:`quat_to_rotvec`. Branch-free via jnp.where;
    the vector-part coefficient sin(angle/2)/angle is replaced by its exact
    limit 0.5 below ``_EPS``.
    """
    angle = jnp.linalg.norm(rotvec, axis=-1)
    half = angle / 2.0
    coeff = jnp.where(angle < _EPS, 0.5, jnp.sin(half) / jnp.maximum(angle, _EPS))
    w = jnp.cos(half)
    return jnp.concatenate([w[..., None], coeff[..., None] * rotvec], axis=-1)


def orientation_error(
    q_des: Float[Array, "... 4"], q_cur: Float[Array, "... 4"]
) -> Float[Array, "... 3"]:
    """World-frame axis-angle error (rad): rotvec(q_des (x) conj(q_cur))."""
    return quat_to_rotvec(quat_mul(q_des, quat_conj(q_cur)))
