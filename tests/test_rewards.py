"""RewardManager: weight validation and the per-term-sums-to-total contract
(CLAUDE.md: no monolithic reward function; every term logged separately)."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from rewards.base import RewardTerm
from rewards.manager import RewardManager


def _dummy_ctx_ish():
    class _Ctx:
        pass

    return _Ctx()


def _term(name: str, value: float) -> RewardTerm:
    return RewardTerm(name, lambda robot, ctx: jnp.full((3,), value, jnp.float32))


def test_missing_weight_rejected() -> None:
    terms = [_term("a", 1.0), _term("b", 2.0)]
    with pytest.raises(ValueError, match="missing a weight"):
        RewardManager(terms, weights={"a": 1.0}, policy_dt=0.02)


def test_unknown_weight_rejected() -> None:
    terms = [_term("a", 1.0)]
    with pytest.raises(ValueError, match="unknown"):
        RewardManager(terms, weights={"a": 1.0, "typo": 2.0}, policy_dt=0.02)


def test_per_term_sums_to_total_weighted_and_scaled() -> None:
    terms = [_term("a", 2.0), _term("b", -1.0)]
    mgr = RewardManager(terms, weights={"a": 3.0, "b": 0.5}, policy_dt=0.1, scale_by_dt=True)
    total, per_term = mgr(None, _dummy_ctx_ish())
    assert per_term.shape == (3, 2)
    assert np.allclose(np.asarray(per_term.sum(-1)), np.asarray(total))
    # a: 2.0 * 3.0 * 0.1 = 0.6 ; b: -1.0 * 0.5 * 0.1 = -0.05
    assert np.allclose(np.asarray(per_term[:, 0]), 0.6)
    assert np.allclose(np.asarray(per_term[:, 1]), -0.05)
    assert mgr.term_names == ("a", "b")


def test_scale_by_dt_false_leaves_weights_unscaled() -> None:
    terms = [_term("a", 2.0)]
    mgr = RewardManager(terms, weights={"a": 3.0}, policy_dt=0.1, scale_by_dt=False)
    total, per_term = mgr(None, _dummy_ctx_ish())
    assert np.allclose(np.asarray(total), 6.0)
