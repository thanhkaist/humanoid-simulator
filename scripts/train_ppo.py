"""Standalone PPO showcase: trains a policy on a registered task (default
``locomotion_velocity_track``), saves the trained params, runs a
deterministic inference rollout with them, and renders that rollout to an
MP4. This project ships no RL algorithm (CLAUDE.md) -- this script is a
self-contained demonstration one, not a production trainer: no
observation/reward normalization, a plain 2-layer-MLP actor+critic with a
state-independent log_std, one shared Adam optimizer over both. Expect a
short run to produce a visibly-improving but still-imperfect gait, not a
converged policy.

Respects the project's actual contracts, not a simplified copy of them:
- Asymmetric actor-critic: the policy sees ONLY the deployable obs; the
  critic sees deployable+privileged (CLAUDE.md's privileged/deployable
  split exists precisely for this).
- Truncation bootstrapping done correctly (CLAUDE.md flags this as a
  common silent bug): on a real fall (``terminated``) the bootstrap value
  is 0; on an episode-length cutoff (``truncated``, not terminated) the
  bootstrap value is V(info["final_obs"]) -- the actual pre-reset
  observation -- never V of the auto-reset env's fresh restart, which
  ``Env.step``'s returned ``obs`` would otherwise silently substitute
  (DESIGN.md's SAME_STEP auto-reset semantics).
- Actions are an unbounded Gaussian, clipped to [-1, 1] before stepping
  the env (standard PPO practice, e.g. SB3's continuous-control default);
  log-probs are computed on the pre-clip sample, not tanh-corrected.

GPU selection: picks whichever GPU currently has the LEAST memory used by
other processes (via ``nvidia-smi``) unless ``--gpu``/``--cpu`` is passed,
and caps this process's own memory growth (``XLA_PYTHON_CLIENT_
PREALLOCATE=false``) so it doesn't grab the whole device from other
tenants on this shared host. impl='jax' is used regardless of device --
``Env`` does not yet support impl='warp' (DECISIONS.md, Phase 4) -- so GPU
training here gets JAX's plain-CPU/GPU dispatch speedup, not warp's.

Usage:
    .venv/bin/python scripts/train_ppo.py \
        --task locomotion_velocity_track --control joint_position \
        --num-envs 1024 --rollout-len 64 --updates 150 \
        --model-out ppo_model.pkl --video-out ppo_demo.mp4
"""

from __future__ import annotations

import argparse
import os
import pickle
import subprocess
import time
from dataclasses import dataclass


def _pick_gpu() -> int | None:
    """Index of the GPU with the least memory currently used by OTHER
    processes, or None if nvidia-smi is unavailable (falls back to CPU)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    rows = [line.split(",") for line in out.strip().splitlines() if line.strip()]
    usage = [(int(idx), int(used)) for idx, used in rows]
    if not usage:
        return None
    best_idx, best_used = min(usage, key=lambda r: r[1])
    print(f"GPU memory used (MiB): {usage} -> picking gpu:{best_idx} ({best_used} MiB used)")
    return best_idx


def _configure_device(args: argparse.Namespace) -> None:
    """Must run BEFORE any jax import -- device visibility is fixed at
    JAX's CUDA-backend init, not changeable afterwards."""
    if args.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
        return
    gpu = args.gpu if args.gpu is not None else _pick_gpu()
    if gpu is None:
        print("no GPU found / nvidia-smi unavailable -- falling back to CPU")
        os.environ["JAX_PLATFORMS"] = "cpu"
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    print(f"training on gpu:{gpu} (impl='jax' -- Env doesn't support impl='warp' yet)")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="locomotion_velocity_track")
    p.add_argument("--control", default="joint_position")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-len", type=int, default=64, help="steps per PPO rollout")
    p.add_argument("--updates", type=int, default=150, help="number of rollout+update cycles")
    p.add_argument("--epochs", type=int, default=4, help="PPO epochs per update")
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.0)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu", type=int, default=None, help="force a specific GPU index")
    p.add_argument("--cpu", action="store_true", help="force CPU")
    p.add_argument("--model-out", default="ppo_model.pkl")
    p.add_argument("--video-out", default="ppo_demo.mp4")
    p.add_argument("--inference-steps", type=int, default=200)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=25)
    return p.parse_args()


ARGS = _parse_args()
_configure_device(ARGS)
os.environ.setdefault("MUJOCO_GL", "egl")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

import envs  # noqa: E402,F401  (populates the task registry)
from configs.env import EnvConfig  # noqa: E402
from configs.g1 import g1_control_config, g1_robot_config, g1_sim_config  # noqa: E402
from configs.g1_hands import (  # noqa: E402
    g1_hands_control_config,
    g1_hands_grasp_robot_config,
    g1_hands_sim_config,
)
from envs.env import Env  # noqa: E402
from envs.registry import make_task  # noqa: E402
from envs.rng import SeedConfig  # noqa: E402
from envs.types import Obs  # noqa: E402
from robots.robot import Robot  # noqa: E402
from sim.loading import load_model  # noqa: E402
from sim.mjx_sim import MjxSim  # noqa: E402

print(f"jax devices: {jax.devices()}")

_HANDS_TASKS = frozenset({"manipulation_grasp"})


def build_env(task_name: str, control_type: str, num_envs: int) -> tuple[Env, mujoco.MjModel]:
    if task_name in _HANDS_TASKS:
        robot_cfg = g1_hands_grasp_robot_config()
        sim_cfg = g1_hands_sim_config(impl="jax")
        control_cfg = g1_hands_control_config(type=control_type)
    else:
        robot_cfg = g1_robot_config()
        sim_cfg = g1_sim_config(impl="jax")
        control_cfg = g1_control_config(type=control_type)

    mj_model, mjx_model = load_model(robot_cfg, sim_cfg)
    sim = MjxSim(sim_cfg, mj_model, mjx_model)
    robot = Robot.build(robot_cfg, mj_model, sim=sim)

    policy_decimation = 4
    policy_dt = sim.physics_dt * policy_decimation
    task = make_task(task_name, policy_dt)
    env_cfg = EnvConfig(
        num_envs=num_envs,
        policy_decimation=policy_decimation,
        episode_len_s=20.0,
        seed=SeedConfig(env=0, randomization=1, policy=2),
        reward_weights={t.name: (-1.0 if t.penalty else 1.0) for t in task.reward_terms(robot)},
    )
    return Env(robot, sim, task, control_cfg, env_cfg), mj_model


# --------------------------------------------------------------------- net

def _init_mlp(key: jax.Array, sizes: list[int]) -> list[dict]:
    layers = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        key, wk = jax.random.split(key)
        scale = jnp.sqrt(2.0 / fan_in)
        layers.append({"w": jax.random.normal(wk, (fan_in, fan_out)) * scale, "b": jnp.zeros(fan_out)})
    return layers


def _mlp_forward(layers: list[dict], x: jax.Array) -> jax.Array:
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i < len(layers) - 1:
            x = jnp.tanh(x)
    return x


def init_agent(key: jax.Array, obs_dim: int, priv_dim: int, act_dim: int, hidden: int) -> dict:
    kp, kv = jax.random.split(key)
    return {
        "policy": _init_mlp(kp, [obs_dim, hidden, hidden, act_dim]),
        "log_std": jnp.full((act_dim,), -0.5, dtype=jnp.float32),  # std ~= 0.6 initially
        "value": _init_mlp(kv, [obs_dim + priv_dim, hidden, hidden, 1]),
    }


def policy_mean(params: dict, deployable_obs: jax.Array) -> jax.Array:
    return _mlp_forward(params["policy"], deployable_obs)


def value_fn(params: dict, deployable_obs: jax.Array, privileged_obs: jax.Array) -> jax.Array:
    x = jnp.concatenate([deployable_obs, privileged_obs], axis=-1)
    return _mlp_forward(params["value"], x)[..., 0]


def _gaussian_log_prob(x: jax.Array, mean: jax.Array, log_std: jax.Array) -> jax.Array:
    std = jnp.exp(log_std)
    return (-0.5 * ((x - mean) / std) ** 2 - log_std - 0.5 * jnp.log(2.0 * jnp.pi)).sum(-1)


# ----------------------------------------------------------------- rollout

@jax.tree_util.register_dataclass
@dataclass
class Transition:
    deployable: jax.Array
    privileged: jax.Array
    action: jax.Array
    log_prob: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array
    next_value: jax.Array  # correctly-bootstrapped V(s') per CLAUDE.md's truncation rule


def make_rollout_fn(env: Env, rollout_len: int):
    def step_once(carry, key):
        state, obs, params = carry
        act_key, step_key = jax.random.split(key)

        mean = policy_mean(params, obs.deployable)
        std = jnp.exp(params["log_std"])
        raw_action = mean + std * jax.random.normal(act_key, mean.shape)
        action = jnp.clip(raw_action, -1.0, 1.0)
        log_prob = _gaussian_log_prob(raw_action, mean, params["log_std"])
        value = value_fn(params, obs.deployable, obs.privileged)

        next_state, next_obs, reward, terminated, truncated, info = env.step(state, action)
        done = terminated | truncated
        final_obs: Obs = info["final_obs"]

        v_continue = value_fn(params, next_obs.deployable, next_obs.privileged)
        v_final = value_fn(params, final_obs.deployable, final_obs.privileged)
        bootstrap = jnp.where(done, v_final, v_continue)
        next_value = jnp.where(terminated, 0.0, bootstrap)  # true fall -> 0; truncation -> real V

        transition = Transition(
            deployable=obs.deployable, privileged=obs.privileged, action=raw_action,
            log_prob=log_prob, value=value, reward=reward, done=done, next_value=next_value,
        )
        return (next_state, next_obs, params), transition

    def rollout(state, obs, params, key):
        keys = jax.random.split(key, rollout_len)
        (state, obs, _), transitions = jax.lax.scan(step_once, (state, obs, params), keys)
        return state, obs, transitions

    return rollout


def compute_gae(transitions: Transition, gamma: float, lam: float) -> tuple[jax.Array, jax.Array]:
    """Reverse scan over the rollout's time axis (axis 0). Advantage chain
    is cut at every `done` (both termination and truncation) -- only the
    BOOTSTRAP VALUE distinguishes the two (see Transition.next_value)."""
    delta = transitions.reward + gamma * transitions.next_value - transitions.value
    not_done = (~transitions.done).astype(jnp.float32)

    def backward(carry_adv, x):
        delta_t, nd_t = x
        adv_t = delta_t + gamma * lam * nd_t * carry_adv
        return adv_t, adv_t

    _, advantages = jax.lax.scan(backward, jnp.zeros_like(delta[0]), (delta, not_done), reverse=True)
    returns = advantages + transitions.value
    return advantages, returns


# ------------------------------------------------------------------- loss

def ppo_loss(params, batch, clip_eps, entropy_coef, value_coef):
    mean = policy_mean(params, batch["deployable"])
    log_prob = _gaussian_log_prob(batch["action"], mean, params["log_std"])
    ratio = jnp.exp(log_prob - batch["old_log_prob"])

    adv = batch["advantage"]
    unclipped = ratio * adv
    clipped = jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_loss = -jnp.mean(jnp.minimum(unclipped, clipped))

    value = value_fn(params, batch["deployable"], batch["privileged"])
    value_loss = jnp.mean((value - batch["return"]) ** 2)

    entropy = jnp.mean(params["log_std"] + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e))

    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy
    return loss, (policy_loss, value_loss, entropy)


# -------------------------------------------------------------- rendering

def _make_camera(mj_model: mujoco.MjModel):
    cam_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "track")
    if cam_id >= 0:
        return cam_id
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance, cam.azimuth, cam.elevation = 2.8, 120, -15
    cam.lookat[:] = [0.0, 0.0, 0.7]
    return cam


def render_inference_video(params, args) -> None:
    print(f"\nbuilding a single-env copy of '{args.task}' for inference + rendering...")
    env, mj_model = build_env(args.task, args.control, num_envs=1)
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    key = jax.random.key(args.seed + 12345)
    state, obs = reset_fn(key)

    render_data = mujoco.MjData(mj_model)
    renderer = mujoco.Renderer(mj_model, height=args.height, width=args.width)
    camera = _make_camera(mj_model)

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{args.width}x{args.height}", "-r", str(args.fps),
            "-i", "-", "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            args.video_out,
        ],
        stdin=subprocess.PIPE,
    )

    print(f"rendering {args.inference_steps} DETERMINISTIC (mean-action) policy steps to {args.video_out} ...")
    for i in range(args.inference_steps):
        mean_action = policy_mean(params, obs.deployable)  # deterministic inference: no sampling noise
        action = jnp.clip(mean_action, -1.0, 1.0)
        state, obs, reward, terminated, truncated, info = step_fn(state, action)

        render_data.qpos[:] = np.asarray(state.data.qpos[0])
        mujoco.mj_forward(mj_model, render_data)
        renderer.update_scene(render_data, camera=camera)
        ffmpeg.stdin.write(renderer.render().tobytes())

        if (i + 1) % 50 == 0:
            print(f"  step {i + 1}/{args.inference_steps}")

    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"wrote {args.video_out}")


# --------------------------------------------------------------------- main

def main() -> None:
    args = ARGS
    env, _ = build_env(args.task, args.control, args.num_envs)
    print(
        f"task={args.task} control={args.control} num_envs={args.num_envs} "
        f"obs(deployable={env.obs_spec.deployable_size}, privileged={env.obs_spec.privileged_size}) "
        f"action_size={env.action_size}"
    )

    key = jax.random.key(args.seed)
    key, init_key = jax.random.split(key)
    params = init_agent(
        init_key, env.obs_spec.deployable_size, env.obs_spec.privileged_size, env.action_size, args.hidden
    )

    optimizer = optax.adam(args.lr)
    opt_state = optimizer.init(params)

    rollout_fn = make_rollout_fn(env, args.rollout_len)
    reset_fn = jax.jit(env.reset)
    rollout_jit = jax.jit(rollout_fn)

    grad_fn = jax.value_and_grad(ppo_loss, has_aux=True)

    @jax.jit
    def update_minibatch(params, opt_state, batch):
        (loss, aux), grads = grad_fn(params, batch, args.clip_eps, args.entropy_coef, args.value_coef)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss, aux

    key, reset_key = jax.random.split(key)
    state, obs = reset_fn(reset_key)

    batch_size = args.num_envs * args.rollout_len
    minibatch_size = batch_size // args.minibatches
    assert minibatch_size > 0, "num_envs * rollout_len must be >= minibatches"

    print(f"\ntraining: {args.updates} updates x {args.rollout_len} steps x {args.num_envs} envs "
          f"({batch_size} transitions/update, {minibatch_size}/minibatch)\n")

    t_start = time.perf_counter()
    for update_i in range(args.updates):
        key, rollout_key, shuffle_key = jax.random.split(key, 3)
        state, obs, transitions = rollout_jit(state, obs, params, rollout_key)

        advantages, returns = compute_gae(transitions, args.gamma, args.gae_lambda)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        flat = {
            "deployable": transitions.deployable.reshape(batch_size, -1),
            "privileged": transitions.privileged.reshape(batch_size, -1),
            "action": transitions.action.reshape(batch_size, -1),
            "old_log_prob": transitions.log_prob.reshape(batch_size),
            "advantage": advantages.reshape(batch_size),
            "return": returns.reshape(batch_size),
        }

        last_loss, last_aux = None, None
        for _epoch in range(args.epochs):
            shuffle_key, perm_key = jax.random.split(shuffle_key)
            perm = jax.random.permutation(perm_key, batch_size)
            for mb in range(args.minibatches):
                idx = perm[mb * minibatch_size:(mb + 1) * minibatch_size]
                mb_batch = {k: v[idx] for k, v in flat.items()}
                params, opt_state, last_loss, last_aux = update_minibatch(params, opt_state, mb_batch)

        if update_i % 5 == 0 or update_i == args.updates - 1:
            mean_reward = float(transitions.reward.mean())
            fall_rate = float(transitions.done.mean())
            policy_loss, value_loss, entropy = (float(x) for x in last_aux)
            elapsed = time.perf_counter() - t_start
            print(
                f"update {update_i:4d}/{args.updates}  mean_reward={mean_reward:+.4f}  "
                f"done_rate={fall_rate:.3f}  policy_loss={policy_loss:+.4f}  "
                f"value_loss={value_loss:.4f}  std={float(jnp.exp(params['log_std']).mean()):.3f}  "
                f"({elapsed:.1f}s elapsed)"
            )

    total_time = time.perf_counter() - t_start
    total_env_steps = args.updates * batch_size
    print(f"\ntraining done: {total_env_steps:,} env-steps in {total_time:.1f}s "
          f"({total_env_steps / total_time:,.0f} steps/sec)")

    with open(args.model_out, "wb") as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)
    print(f"saved model to {args.model_out}")

    render_inference_video(params, args)


if __name__ == "__main__":
    main()
