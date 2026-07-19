"""The functional Env core: Env = Robot + Controller + Task + Sim.

``step``/``reset`` are pure and ``jax.jit``-able; the only mutable state
anywhere is owned by the adapters (envs/adapters.py). Three rates are
enforced and logged here: physics dt (from SimConfig via Sim), controller
dt (``ctrl_decimation`` from the control config), policy dt
(``policy_decimation`` from EnvConfig).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from configs.control import ControlConfig
from controllers.registry import make_controller
from envs.latency import (
    push_action,
    push_obs,
    read_action,
    read_obs,
    reset_latency_state,
    sample_latency_delays,
)
from envs.obs_spec import ObsSpec
from envs.rng import Stream, env_indices, episode_key, step_key
from envs.task import Task
from envs.types import EnvState, Obs, StepContext, TaskState
from randomization.model_dr import DRState, sample_gain_scale, sample_model_fields
from rewards.manager import RewardManager

if TYPE_CHECKING:  # avoid a runtime dependency on configs.env (which depends on envs.latency)
    from configs.env import EnvConfig
from robots.robot import Robot
from sim.mjx_sim import MjxSim


class Env:
    def __init__(
        self,
        robot: Robot,
        sim: MjxSim,
        task: Task,
        control_cfg: ControlConfig,
        cfg: EnvConfig,
    ) -> None:
        if cfg.policy_decimation % control_cfg.ctrl_decimation != 0:
            raise ValueError(
                f"policy_decimation ({cfg.policy_decimation}) must be a multiple of "
                f"ctrl_decimation ({control_cfg.ctrl_decimation})"
            )
        if control_cfg.type not in task.supported_controllers:
            raise ValueError(
                f"control.type='{control_cfg.type}' is not supported by this task "
                f"(supported: {sorted(task.supported_controllers)})"
            )
        if sim.cfg.impl == "warp":
            # The in-graph auto-reset merge (jax.tree_util.tree_map(jnp.where,
            # cont_state, reset_state)) recurses into the SimData/mjx.Data
            # leaf. Under impl='jax' every leaf is (B, ...)-shaped and this is
            # correct; under impl='warp', mjx.Data carries additional
            # non-batched scratch arrays (e.g. naconmax-sized contact
            # buffers) that break generic tree_map -- reproduced directly:
            # `ValueError: Incompatible shapes for broadcasting: shapes=
            # [(4,), (48,), (48,)]` on the very first auto-reset. DESIGN.md's
            # originally-assumed `Data.where(...)` API does not exist in
            # mujoco-mjx 3.10.0 (DECISIONS.md, Phase 4); until a warp-aware
            # merge is implemented, fail loudly here rather than deep inside
            # a jitted step the first time any env in the batch resets.
            raise NotImplementedError(
                "Env does not yet support impl='warp': the in-graph auto-reset "
                "merge is untested/broken against mjx.Data's warp-backend "
                "layout (see DECISIONS.md, Phase 4). Use impl='jax' for now."
            )

        self.robot = robot
        self.sim = sim
        self.task = task
        self.cfg = cfg
        self.controller = make_controller(control_cfg, robot, sim.physics_dt)

        self.n_ctrl = cfg.policy_decimation // control_cfg.ctrl_decimation
        self.ctrl_decimation = control_cfg.ctrl_decimation
        self.physics_dt = sim.physics_dt
        self.ctrl_dt = sim.physics_dt * control_cfg.ctrl_decimation
        self.policy_dt = sim.physics_dt * cfg.policy_decimation
        self.episode_len_steps = max(1, round(cfg.episode_len_s / self.policy_dt))

        self.num_envs = cfg.num_envs
        self.action_size = self.controller.action_size
        self.action_terms = self.controller.action_terms
        self.obs_spec = ObsSpec(task.obs_terms(robot, self.action_size))
        self.reward_manager = RewardManager(
            task.reward_terms(robot), cfg.reward_weights, self.policy_dt, cfg.reward_scale_by_dt
        )
        self.reward_term_names = self.reward_manager.term_names

        print(
            f"[Env] physics_dt={self.physics_dt:g}s  "
            f"ctrl_dt={self.ctrl_dt:g}s (x{control_cfg.ctrl_decimation})  "
            f"policy_dt={self.policy_dt:g}s (x{cfg.policy_decimation})  "
            f"episode_len={self.episode_len_steps} policy steps  "
            f"num_envs={self.num_envs}  control={control_cfg.type}"
        )

    # ------------------------------------------------------------------ reset

    def reset(self, rng: Float[Array, "2"]) -> tuple[EnvState, Obs]:
        del rng  # root key: streams derive from cfg.seed, not from this arg (envs/rng.py)
        batch = self.num_envs
        env_idx = env_indices(batch)
        episode0 = jnp.zeros(batch, jnp.int32)

        k_reset = episode_key(self.cfg.seed, Stream.ENV_RESET, env_idx, episode0)
        k_dr = episode_key(self.cfg.seed, Stream.DOMAIN_RANDOMIZATION, env_idx, episode0)

        dr = DRState(
            model_fields=sample_model_fields(self.cfg.randomization, self.robot, k_dr),
            gain_scale=sample_gain_scale(self.cfg.randomization, self.robot, k_dr, batch),
        )
        model = self.sim.bind(dr.model_fields)
        data = self.sim.make_data(batch)
        data, task_state = self.task.reset(self.robot, data, k_reset)
        data = self.sim.forward(model, data)
        ctrl_state = self.controller.reset(self.robot, model, data, dr.gain_scale)

        step_count0 = jnp.zeros(batch, jnp.int32)
        last_action0 = jnp.zeros((batch, self.action_size), jnp.float32)
        command0 = self.controller.command_from_action(last_action0, self.robot, model, data)
        ctx0 = StepContext(
            model=model,
            data=data,
            prev_data=None,
            task=task_state,
            ctrl=ctrl_state,
            dr=dr,
            command=command0,
            action=last_action0,
            last_action=last_action0,
            tau_sq_mean=jnp.zeros((batch, self.robot.nu), jnp.float32),
        )
        k_noise0 = (
            step_key(self.cfg.seed, Stream.OBS_NOISE, env_idx, episode0, step_count0)
            if self.cfg.obs_noise_enable
            else None
        )
        raw0 = self.obs_spec.compute(self.robot, ctx0, noise_key=k_noise0)

        obs_delay0, act_delay0 = sample_latency_delays(self.cfg.latency, k_dr, batch)
        obs_dim = self.obs_spec.deployable_size
        latency = reset_latency_state(
            self.cfg.latency,
            raw0.deployable,
            self.action_size,
            obs_delay=obs_delay0,
            act_delay=act_delay0,
        )
        del obs_dim

        state = EnvState(
            data=data,
            ctrl=ctrl_state,
            task=task_state,
            dr=dr,
            latency=latency,
            episode=episode0,
            step_count=step_count0,
            last_action=last_action0,
        )
        return state, Obs(deployable=raw0.deployable, privileged=raw0.privileged)

    # ------------------------------------------------------------------- step

    def step(
        self, state: EnvState, action: Float[Array, "B A"]
    ) -> tuple[EnvState, Obs, Float[Array, "B"], Bool[Array, "B"], Bool[Array, "B"], dict]:
        batch = self.num_envs
        env_idx = env_indices(batch)
        action = jnp.clip(action, -1.0, 1.0)

        model = self.sim.bind(state.dr.model_fields)
        latency = push_action(state.latency, state.step_count, action)
        a_eff = read_action(latency, state.step_count)
        command = self.controller.command_from_action(a_eff, self.robot, model, state.data)

        def ctrl_update(carry, _):
            data, cs, tau_sq_acc = carry
            tau, cs = self.controller.compute_torques(self.robot, model, data, command, cs)

            def phys_step(d, _):
                return self.sim.step(model, d, tau), None

            data, _ = jax.lax.scan(phys_step, data, None, length=self.ctrl_decimation)
            return (data, cs, tau_sq_acc + tau**2), None

        init_tau_acc = jnp.zeros((batch, self.robot.nu), jnp.float32)
        (data, ctrl_state, tau_sq_sum), _ = jax.lax.scan(
            ctrl_update, (state.data, state.ctrl, init_tau_acc), None, length=self.n_ctrl
        )
        tau_sq_mean = tau_sq_sum / self.n_ctrl

        k_task = episode_key(self.cfg.seed, Stream.TASK_GOALS, env_idx, state.episode)
        k_noise = (
            step_key(self.cfg.seed, Stream.OBS_NOISE, env_idx, state.episode, state.step_count)
            if self.cfg.obs_noise_enable
            else None
        )

        task_state = self.task.update(self.robot, data, state.task, k_task)
        prev_data = state.data if self.cfg.keep_prev_data else None
        ctx = StepContext(
            model=model,
            data=data,
            prev_data=prev_data,
            task=task_state,
            ctrl=ctrl_state,
            dr=state.dr,
            command=command,
            action=action,
            last_action=state.last_action,
            tau_sq_mean=tau_sq_mean,
        )
        terminated = self.task.termination(self.robot, ctx)
        truncated = (state.step_count + 1 >= self.episode_len_steps) & ~terminated
        total, per_term = self.reward_manager(self.robot, ctx)

        raw = self.obs_spec.compute(self.robot, ctx, k_noise)
        latency = push_obs(latency, state.step_count, raw.deployable)
        delayed_deployable = read_obs(latency, state.step_count)
        final_obs = Obs(deployable=delayed_deployable, privileged=raw.privileged)

        done = terminated | truncated
        episode_next = state.episode + done.astype(jnp.int32)
        k_reset = episode_key(self.cfg.seed, Stream.ENV_RESET, env_idx, episode_next)
        k_dr = episode_key(self.cfg.seed, Stream.DOMAIN_RANDOMIZATION, env_idx, episode_next)

        dr_new = DRState(
            model_fields=sample_model_fields(self.cfg.randomization, self.robot, k_dr),
            gain_scale=sample_gain_scale(self.cfg.randomization, self.robot, k_dr, batch),
        )
        reset_model = self.sim.bind(dr_new.model_fields)
        reset_template = self.sim.make_data(batch)
        reset_data, reset_task = self.task.auto_reset(self.robot, reset_template, k_reset, state.task)
        reset_data = self.sim.forward(reset_model, reset_data)
        reset_ctrl = self.controller.reset(self.robot, reset_model, reset_data, dr_new.gain_scale)

        reset_last_action = jnp.zeros_like(action)
        reset_command = self.controller.command_from_action(
            reset_last_action, self.robot, reset_model, reset_data
        )
        reset_ctx = StepContext(
            model=reset_model,
            data=reset_data,
            prev_data=None,
            task=reset_task,
            ctrl=reset_ctrl,
            dr=dr_new,
            command=reset_command,
            action=reset_last_action,
            last_action=reset_last_action,
            tau_sq_mean=jnp.zeros((batch, self.robot.nu), jnp.float32),
        )
        k_noise_reset = (
            step_key(self.cfg.seed, Stream.OBS_NOISE, env_idx, episode_next, jnp.zeros(batch, jnp.int32))
            if self.cfg.obs_noise_enable
            else None
        )
        reset_raw = self.obs_spec.compute(self.robot, reset_ctx, noise_key=k_noise_reset)
        obs_delay_reset, act_delay_reset = sample_latency_delays(self.cfg.latency, k_dr, batch)
        reset_latency_buf = reset_latency_state(
            self.cfg.latency,
            reset_raw.deployable,
            self.action_size,
            obs_delay=obs_delay_reset,
            act_delay=act_delay_reset,
        )

        reset_state = EnvState(
            data=reset_data,
            ctrl=reset_ctrl,
            task=reset_task,
            dr=dr_new,
            latency=reset_latency_buf,
            episode=episode_next,
            step_count=jnp.zeros(batch, jnp.int32),
            last_action=reset_last_action,
        )
        cont_state = EnvState(
            data=data,
            ctrl=ctrl_state,
            task=task_state,
            dr=state.dr,
            latency=latency,
            episode=state.episode,
            step_count=state.step_count + 1,
            last_action=action,
        )

        def merge(c, r):
            mask_shape = (batch,) + (1,) * (c.ndim - 1)
            return jnp.where(done.reshape(mask_shape), r, c)

        new_state: EnvState = jax.tree_util.tree_map(merge, cont_state, reset_state)
        obs: Obs = jax.tree_util.tree_map(merge, final_obs, reset_raw)

        info = {
            "final_obs": final_obs,
            "reward_terms": per_term,
            "metrics": task_state.metrics,
            "episode_steps": state.step_count + 1,
        }
        return new_state, obs, total, terminated, truncated, info
