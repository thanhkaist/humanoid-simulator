"""sim/spatial.py: quaternion <-> rotation-matrix conversion.

Regression test for a real bug caught by Phase 3's Jacobian FD test:
``quat_from_mat3`` computed each Shepperd-method branch's off-diagonal
components without dividing by the branch's scale factor (4w/4x/4y/4z),
silently returning a wrongly-scaled quaternion (~2x the correct rotation
angle in the near-identity regime) for every SITE orientation in the
codebase (bodies were unaffected: they read MuJoCo's native ``xquat``
directly). See DECISIONS.md, Phase 3.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from sim.spatial import quat_from_mat3


def _mat_from_quat(q: np.ndarray) -> np.ndarray:
    """Reference quaternion -> rotation matrix (w, x, y, z), independent of
    the production code path, for round-trip testing."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_quat_from_mat3_roundtrip_all_pivot_branches() -> None:
    """Random rotations, plus fixed cases engineered to land in each of the
    four Shepperd pivot branches (near-identity/w; and large rotations about
    x, y, z that make m00, m11, m22 respectively the dominant diagonal)."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(200):
        v = rng.uniform(-3.0, 3.0, size=3)
        angle = np.linalg.norm(v)
        axis = v / angle if angle > 1e-9 else np.array([1.0, 0.0, 0.0])
        q = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)])
        cases.append(q)
    # Force each pivot branch: large rotation about a single axis (~170 deg).
    for axis in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])):
        angle = 2.9
        cases.append(np.array([np.cos(angle / 2), *(np.sin(angle / 2) * axis)]))
    cases.append(np.array([1.0, 0.0, 0.0, 0.0]))  # exact identity

    quats = np.stack(cases)
    mats = np.stack([_mat_from_quat(q) for q in quats])
    recovered = np.asarray(quat_from_mat3(jnp.asarray(mats)))
    dot = np.abs(np.sum(quats * recovered, axis=-1))
    assert np.all(dot > 1.0 - 1e-4), f"worst |dot|={dot.min()} (should be ~1.0)"


def test_quat_from_mat3_batched() -> None:
    identity = jnp.broadcast_to(jnp.eye(3), (4, 3, 3))
    q = quat_from_mat3(identity)
    assert q.shape == (4, 4)
    assert np.allclose(np.asarray(q), np.array([1.0, 0.0, 0.0, 0.0]))
