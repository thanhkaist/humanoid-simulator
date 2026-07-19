"""ObsSpec: privileged/deployable split enforced structurally, not just by
convention. Fingerprint canary: privileged terms emit a unique constant and
must never appear in the deployable vector (the same class of test Phase 5
runs on a full rollout; here it validates the mechanism itself in isolation)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from envs.obs_spec import NoiseConfig, ObsSpec, ObsTerm


def _fingerprint_term(name: str, size: int, value: float, privileged: bool) -> ObsTerm:
    def fn(robot, ctx):
        return jnp.full((2, size), value, jnp.float32)

    return ObsTerm(name, size, fn, privileged=privileged)


def test_privileged_cannot_leak_into_deployable() -> None:
    terms = (
        _fingerprint_term("a", 2, 1000.0, privileged=False),
        _fingerprint_term("secret", 3, 2000.0, privileged=True),
        _fingerprint_term("b", 1, 1001.0, privileged=False),
    )
    spec = ObsSpec(terms)
    assert spec.deployable_size == 3
    assert spec.privileged_size == 3

    obs = spec.compute(robot=None, ctx=None, noise_key=None)
    deployable_values = set(np.asarray(obs.deployable).ravel().tolist())
    assert 2000.0 not in deployable_values
    assert deployable_values == {1000.0, 1001.0}
    assert set(np.asarray(obs.privileged).ravel().tolist()) == {2000.0}

    assert spec.deployable_slice("a") == slice(0, 2)
    assert spec.deployable_slice("b") == slice(2, 3)
    with pytest.raises(KeyError):
        spec.deployable_slice("secret")
    assert spec.privileged_slice("secret") == slice(0, 3)
    assert not hasattr(spec, "combined") and not hasattr(spec, "full_obs")


def test_duplicate_term_names_rejected() -> None:
    terms = (_fingerprint_term("a", 1, 1.0, False), _fingerprint_term("a", 1, 2.0, False))
    with pytest.raises(ValueError, match="duplicate"):
        ObsSpec(terms)


def test_privileged_term_with_noise_rejected() -> None:
    def fn(robot, ctx):
        return jnp.zeros((2, 1))

    bad = ObsTerm("x", 1, fn, privileged=True, noise=NoiseConfig(kind="gaussian", scale=0.1))
    with pytest.raises(ValueError, match="privileged"):
        ObsSpec((bad,))


def test_zero_size_term_rejected() -> None:
    def fn(robot, ctx):
        return jnp.zeros((2, 0))

    with pytest.raises(ValueError, match="size > 0"):
        ObsSpec((ObsTerm("x", 0, fn),))
