"""warp-lang 1.15 <-> mujoco-mjx 3.10.0 layout bridge.

mujoco-mjx 3.10.0 was built against a warp-lang development layout where
``jax_experimental`` lives under ``warp._src``; in released warp-lang 1.15.0
it is still at the public path ``warp.jax_experimental``. Everything else
mjx needs from ``warp._src`` (codegen, context, jax, types, utils) exists.
Without this bridge, ``mujoco.mjx.warp.types.GraphMode`` silently falls back
to ``int`` and ``mjx.put_model(impl='warp')`` crashes.

Remove once the pinned mujoco-mjx / warp-lang pair agrees on the layout
(tracked in DECISIONS.md).
"""

from __future__ import annotations

import sys
from typing import Any


def install() -> None:
    """Idempotent. Must run before (or repairs after) mujoco.mjx import."""
    try:
        import warp  # noqa: F401
    except ImportError:
        return  # jax impl only; nothing to bridge

    try:
        import warp._src.jax_experimental  # noqa: F401
        aliased = False  # future warp already has the layout mjx expects
    except ImportError:
        try:
            import warp.jax_experimental as _je
            import warp.jax_experimental.ffi as _ffi
        except ImportError:
            return
        sys.modules.setdefault("warp._src.jax_experimental", _je)
        sys.modules.setdefault("warp._src.jax_experimental.ffi", _ffi)
        import warp._src as _wsrc

        if not hasattr(_wsrc, "jax_experimental"):
            _wsrc.jax_experimental = _je
        aliased = True

    # warp 1.15 renamed utils.warn -> logger warning; mjx's vendored FFI
    # still calls warn(message, stacklevel=). Bridge with the old signature.
    import warp._src.utils as _wutils

    if not hasattr(_wutils, "warn"):
        import warnings as _warnings

        def _warn(message: str, category: Any = None, stacklevel: int = 1) -> None:
            _warnings.warn(message, category or UserWarning, stacklevel=stacklevel + 1)

        _wutils.warn = _warn

    # If mujoco.mjx.warp.types was already imported before the alias existed,
    # its GraphMode froze to the int fallback — repair it in place (the mjx
    # code reads it via attribute access at call time, so this is effective).
    mjx_types = sys.modules.get("mujoco.mjx.warp.types")
    if aliased and mjx_types is not None and mjx_types.GraphMode is int:
        from warp.jax_experimental.ffi import GraphMode

        mjx_types.GraphMode = GraphMode


def graph_mode_enum() -> Any:
    """The GraphMode enum, wherever the installed warp keeps it."""
    try:
        from warp._src.jax_experimental.ffi import GraphMode
    except ImportError:
        from warp.jax_experimental.ffi import GraphMode
    return GraphMode
