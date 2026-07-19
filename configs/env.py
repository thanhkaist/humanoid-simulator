"""Top-level environment configuration — the home of ``policy_decimation``,
one of the three ground-truth timing integers (DESIGN.md section 9.3).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from configs.randomization import RandomizationConfig
from envs.latency import LatencyConfig
from envs.rng import SeedConfig


@dataclass(frozen=True)
class EnvConfig:
    num_envs: int
    policy_decimation: int  # physics steps per policy step
    episode_len_s: float
    seed: SeedConfig
    reward_weights: dict[str, float] = field(default_factory=dict)
    reward_scale_by_dt: bool = True
    obs_noise_enable: bool = False  # mechanism is live; no reference task sets NoiseConfig yet
    latency: LatencyConfig = field(default_factory=LatencyConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    keep_prev_data: bool = False  # static; enables StepContext.prev_data
