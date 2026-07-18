"""THE single MJCF -> mjModel -> mjx.Model compile path.

``Robot.build`` consumes the output of ``load_model`` and never compiles a
model itself. Physics options from ``SimConfig`` always overwrite the MJCF
``<option>`` element so solver settings live in exactly one place
(DECISIONS.md).
"""

from __future__ import annotations

import mujoco
from mujoco import mjx

from configs.robot import RobotConfig
from configs.sim import SimConfig

_SOLVERS = {
    "newton": mujoco.mjtSolver.mjSOL_NEWTON,
    "cg": mujoco.mjtSolver.mjSOL_CG,
}
_JACOBIANS = {
    "dense": mujoco.mjtJacobian.mjJAC_DENSE,
    "sparse": mujoco.mjtJacobian.mjJAC_SPARSE,
    "auto": mujoco.mjtJacobian.mjJAC_AUTO,
}


def load_model(
    robot_cfg: RobotConfig, sim_cfg: SimConfig
) -> tuple[mujoco.MjModel, mjx.Model]:
    """Compile the scene MJCF and place it on device.

    Returns:
        (mj_model, mjx_model): the host model (visualization, keyframes,
        name->id resolution, cross-check tests — never enters jit) and the
        device model for the configured ``impl``.
    """
    mj_model = mujoco.MjModel.from_xml_path(robot_cfg.mjcf_path)

    mj_model.opt.timestep = sim_cfg.physics_dt
    mj_model.opt.solver = _SOLVERS[sim_cfg.solver]
    mj_model.opt.iterations = sim_cfg.iterations
    mj_model.opt.ls_iterations = sim_cfg.ls_iterations
    mj_model.opt.jacobian = _JACOBIANS[sim_cfg.jacobian]

    mjx_model = mjx.put_model(mj_model, **_put_model_kwargs(sim_cfg))
    return mj_model, mjx_model


def _put_model_kwargs(sim_cfg: SimConfig) -> dict:
    kwargs: dict = {"impl": sim_cfg.impl}
    if sim_cfg.impl == "warp":
        # Always pass graph_mode explicitly: mjx's own default resolution
        # relies on a warp layout that released warp-lang doesn't have yet
        # (see sim/_warp_compat.py).
        from sim._warp_compat import graph_mode_enum

        gm = graph_mode_enum()
        kwargs["graph_mode"] = (
            gm.WARP_STAGED if sim_cfg.graph_mode == "warp_staged" else gm.WARP
        )
    return kwargs
