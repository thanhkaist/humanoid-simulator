"""Quaternion / rotation helpers.

Convention (everywhere in this repo): quaternions are ``(w, x, y, z)``,
angles in radians, SI units. All functions are pure, batched over arbitrary
leading dims, and jit-safe (no Python branches on traced values).
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def quat_conj(q: Float[Array, "... 4"]) -> Float[Array, "... 4"]:
    """Conjugate of a unit quaternion (w, x, y, z) == its inverse."""
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_mul(a: Float[Array, "... 4"], b: Float[Array, "... 4"]) -> Float[Array, "... 4"]:
    """Hamilton product a ⊗ b of quaternions in (w, x, y, z)."""
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_rotate(q: Float[Array, "... 4"], v: Float[Array, "... 3"]) -> Float[Array, "... 3"]:
    """Rotate vector v by unit quaternion q (w, x, y, z): R(q) @ v."""
    w = q[..., :1]
    u = q[..., 1:]
    # v' = v + 2 w (u x v) + 2 u x (u x v)
    uv = jnp.cross(u, v)
    return v + 2.0 * (w * uv + jnp.cross(u, uv))


def quat_rotate_inv(q: Float[Array, "... 4"], v: Float[Array, "... 3"]) -> Float[Array, "... 3"]:
    """Rotate v by the inverse of unit quaternion q: R(q)^T @ v."""
    return quat_rotate(quat_conj(q), v)


def quat_from_mat3(m: Float[Array, "... 3 3"]) -> Float[Array, "... 4"]:
    """Rotation matrix -> unit quaternion (w, x, y, z).

    Branch-free Shepperd-style selection via jnp.where (jit/vmap safe).
    """
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    tr = m00 + m11 + m22

    # Four candidate constructions (Shepperd's method); the numerically
    # stable one has the largest pivot. Each branch's off-diagonal terms
    # MUST be divided by its scale factor S (4w, 4x, 4y, or 4z) -- e.g.
    # m21-m12 = 4*w*x exactly, not 4*w*x*S, so dividing by S recovers x
    # (up to the branch's own overall sign, which is irrelevant: Shepperd's
    # method may yield +-q per branch, fixed up by the final w>=0 flip).
    # Omitting this division (an earlier version of this function did)
    # silently returns a wrongly-scaled quaternion -- caught by the Phase-3
    # Jacobian finite-difference test, see DECISIONS.md.
    def scale(x: jnp.ndarray) -> jnp.ndarray:
        return 2.0 * jnp.sqrt(jnp.maximum(x, 1e-12))

    s_w = scale(1.0 + tr)  # = 4w
    q_w = jnp.stack(
        [0.25 * s_w, (m21 - m12) / s_w, (m02 - m20) / s_w, (m10 - m01) / s_w], axis=-1
    )
    s_x = scale(1.0 + m00 - m11 - m22)  # = 4x
    q_x = jnp.stack(
        [(m21 - m12) / s_x, 0.25 * s_x, (m01 + m10) / s_x, (m02 + m20) / s_x], axis=-1
    )
    s_y = scale(1.0 - m00 + m11 - m22)  # = 4y
    q_y = jnp.stack(
        [(m02 - m20) / s_y, (m01 + m10) / s_y, 0.25 * s_y, (m12 + m21) / s_y], axis=-1
    )
    s_z = scale(1.0 - m00 - m11 + m22)  # = 4z
    q_z = jnp.stack(
        [(m10 - m01) / s_z, (m02 + m20) / s_z, (m12 + m21) / s_z, 0.25 * s_z], axis=-1
    )

    pivots = jnp.stack([tr, m00, m11, m22], axis=-1)
    best = jnp.argmax(pivots, axis=-1)[..., None]
    q = jnp.where(
        best == 0, q_w, jnp.where(best == 1, q_x, jnp.where(best == 2, q_y, q_z))
    )
    q = q / jnp.linalg.norm(q, axis=-1, keepdims=True)
    # Canonical sign: w >= 0.
    return q * jnp.where(q[..., :1] < 0.0, -1.0, 1.0)
