"""Core sim types.

``SimData`` is a plain alias for ``mjx.Data`` — not a wrapper. ``mjx.Data``
is already a registered pytree; wrapping it would force re-registration and
unwrapping at every ``mjx.*`` call. Batched-ness is a convention: every array
leaf carries an explicit leading batch dim, e.g. qpos (B, nq), qvel (B, nv).
"""

from __future__ import annotations

from mujoco import mjx

SimData = mjx.Data
