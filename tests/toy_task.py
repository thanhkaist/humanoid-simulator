"""A minimal, fast Task for Env-API conformance tests, built on the Phase-3
arm fixture (8-DoF, fixed base -- no G1 compile cost). Not part of the
project's registered task set; test infrastructure only.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from envs.obs_spec import ObsTerm
from envs.task import default_auto_reset
from envs.types import StepContext, TaskState
from robots.robot import Robot
from rewards.base import RewardTerm
from sim.types import SimData


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ToyCommand:
    target: Float[Array, "B nj"]


class ToyTask:
    """Reward: stay near the (fixed, zero) default pose. Termination:
    joint 0 (spine_yaw) magnitude exceeds a threshold -- easily and
    deliberately triggerable via a large joint_position action on that
    joint, so tests can reliably produce a mixed batch of
    terminated/truncated/continuing envs."""

    supported_controllers = frozenset({"joint_position"})

    def __init__(self, term_threshold: float = 1.0) -> None:
        self._term_threshold = term_threshold

    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]:
        del action_size  # this fixture has no last_action-style term
        def joint_pos(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return robot.joint_pos(ctx.data)

        def joint_vel(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return robot.joint_vel(ctx.data)

        def joint_pos_priv(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return robot.joint_pos(ctx.data)

        return (
            ObsTerm("joint_pos", robot.nj, joint_pos),
            ObsTerm("joint_vel", robot.nj, joint_vel),
            ObsTerm("joint_pos_priv", robot.nj, joint_pos_priv, privileged=True),
        )

    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]:
        def stay_near_default(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return -jnp.sum(robot.joint_pos(ctx.data) ** 2, axis=-1)

        return (RewardTerm("stay_near_default", stay_near_default),)

    def reset(self, robot: Robot, data: SimData, key: jax.Array) -> tuple[SimData, TaskState]:
        batch = data.qpos.shape[0]
        state = TaskState(
            command=ToyCommand(target=jnp.zeros((batch, robot.nj), jnp.float32)),
            steps_since_resample=jnp.zeros((batch,), jnp.int32),
            curriculum=jnp.zeros((batch,), jnp.int32),
            metrics={"dummy": jnp.zeros((batch,), jnp.float32)},
        )
        return data, state

    def auto_reset(self, robot, data, key, prev):
        return default_auto_reset(self, robot, data, key, prev)

    def update(self, robot: Robot, data: SimData, state: TaskState, key: jax.Array) -> TaskState:
        return TaskState(
            command=state.command,
            steps_since_resample=state.steps_since_resample + 1,
            curriculum=state.curriculum,
            metrics={"dummy": robot.joint_pos(data)[:, 0]},
        )

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        return jnp.abs(robot.joint_pos(ctx.data)[:, 0]) > self._term_threshold


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class CounterCommand:
    counter: Float[Array, "B"]  # monotonic since episode start; mirrors step count


class CounterSentinelTask:
    """Phase-5 sim-to-real hook fixture: a deployable ``counter`` term that
    mirrors ``TaskState`` (for the latency-shift test -- its value at env.step
    call ``i`` is exactly ``i``, deterministic and delay-observable) and a
    privileged ``sentinel`` term emitting a constant that can never
    legitimately appear in any deployable element (for the leak canary).
    Never terminates -- truncation only, so a rollout's episode boundaries
    are fully controlled by ``episode_len_s``."""

    supported_controllers = frozenset({"joint_position"})

    SENTINEL = 1.0e6

    def obs_terms(self, robot: Robot, action_size: int) -> tuple[ObsTerm, ...]:
        del action_size

        def counter(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return ctx.task.command.counter[:, None]

        def sentinel(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            batch = ctx.data.qpos.shape[0]
            return jnp.full((batch, 1), self.SENTINEL, jnp.float32)

        return (
            ObsTerm("counter", 1, counter),
            ObsTerm("sentinel", 1, sentinel, privileged=True),
        )

    def reward_terms(self, robot: Robot) -> tuple[RewardTerm, ...]:
        def zero(robot: Robot, ctx: StepContext) -> Float[Array, "B"]:
            return jnp.zeros((ctx.data.qpos.shape[0],), jnp.float32)

        return (RewardTerm("zero", zero),)

    def reset(self, robot: Robot, data: SimData, key: jax.Array) -> tuple[SimData, TaskState]:
        batch = data.qpos.shape[0]
        state = TaskState(
            command=CounterCommand(counter=jnp.zeros((batch,), jnp.float32)),
            steps_since_resample=jnp.zeros((batch,), jnp.int32),
            curriculum=jnp.zeros((batch,), jnp.int32),
            metrics={},
        )
        return data, state

    def auto_reset(self, robot, data, key, prev):
        return default_auto_reset(self, robot, data, key, prev)

    def update(self, robot: Robot, data: SimData, state: TaskState, key: jax.Array) -> TaskState:
        return TaskState(
            command=CounterCommand(counter=state.command.counter + 1.0),
            steps_since_resample=state.steps_since_resample + 1,
            curriculum=state.curriculum,
            metrics={},
        )

    def termination(self, robot: Robot, ctx: StepContext) -> Bool[Array, "B"]:
        return jnp.zeros((ctx.data.qpos.shape[0],), bool)
