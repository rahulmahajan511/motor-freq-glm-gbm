"""Metric tests (issue #4, moved to #10). Hand cases derived in the Day 23 notes."""
import math

import numpy as np
import pytest
from sklearn.metrics import mean_poisson_deviance

from motorfreq.metrics import gini, lift_table, poisson_deviance


def test_poisson_deviance_matches_sklearn_with_exposure_weights():
    rng = np.random.default_rng(0)
    n = 5_000
    exposure = rng.uniform(0.1, 1.0, n)
    claims = rng.poisson(0.1 * exposure).astype(float)
    freq = claims / exposure
    pred = rng.uniform(0.02, 0.3, n)
    ours = poisson_deviance(freq, pred, exposure)
    theirs = mean_poisson_deviance(freq, pred, sample_weight=exposure)
    assert ours == pytest.approx(theirs, rel=1e-12)


def test_poisson_deviance_zero_claims_is_finite():
    # y = 0 is the branch that needs the limit handling in metrics.py
    d = poisson_deviance(np.zeros(3), np.array([0.1, 0.2, 0.3]), np.ones(3))
    assert math.isfinite(d)
    assert d == pytest.approx(2 * (0.1 + 0.2 + 0.3) / 3)


def test_gini_perfect_ranking_is_half():
    # claims [0,1], pred [0.1,0.9], exposure [1,1]
    assert gini([0, 1], [0.1, 0.9], [1, 1]) == pytest.approx(0.5)


def test_gini_reversed_ranking_is_minus_half():
    # claims [1,0], pred [0.1,0.9], exposure [1,1]
    assert gini([1, 0], [0.1, 0.9], [1, 1]) == pytest.approx(-0.5)


def test_gini_ties_are_zero():
    # claims [0,1], pred [0.5,0.5], exposure [1,1]: one pooled step, no ranking power
    assert gini([0, 1], [0.5, 0.5], [1, 1]) == pytest.approx(0.0)


def test_gini_no_claims_is_nan():
    assert math.isnan(gini([0, 0], [0.1, 0.9], [1, 1]))


def test_gini_is_row_order_invariant():
    claims = [0, 1, 0, 1]
    pred = [0.1, 0.9, 0.5, 0.3]
    expo = [1, 1, 1, 1]
    a = gini(claims, pred, expo)
    b = gini(claims[::-1], pred[::-1], expo[::-1])
    assert a == pytest.approx(b)


def test_lift_table_equal_exposure_buckets():
    rng = np.random.default_rng(1)
    n = 3_000
    exposure = rng.uniform(0.1, 1.0, n)
    claims = rng.poisson(0.1 * exposure).astype(float)
    pred = rng.uniform(0.02, 0.3, n)
    t = lift_table(claims, pred, exposure, n=10)
    target = exposure.sum() / 10
    # each bucket within one policy's exposure of the target (policies are not split)
    assert len(t) == 10
    assert np.abs(t['exposure'] - target).max() <= exposure.max() + 1e-9
    assert t['policies'].sum() == n
    assert t['claims'].sum() == pytest.approx(claims.sum())
    assert t['exposure'].sum() == pytest.approx(exposure.sum())