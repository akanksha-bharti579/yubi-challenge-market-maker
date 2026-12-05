"""GLFT closed form: independent re-derivation, monotonicity and input validation."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from yubimm.strategy.glft import glft_quote


def _reference(sigma, a, k, g, d):
    # literal transcription of Gueant (2017) eq. for model A, written separately
    c1 = (1 / (g * d)) * math.log(1 + g * d / k)
    c2 = math.sqrt(g / (2 * a * d * k) * (1 + g * d / k) ** (k / (g * d) + 1))
    return c1 + d / 2 * sigma * c2, sigma * c2


def test_matches_reference_formula():
    q = glft_quote(1.0, 0.6, 0.35, 0.02, 5)
    half, skew = _reference(1.0, 0.6, 0.35, 0.02, 5)
    assert q.half_spread == pytest.approx(half, rel=1e-12)
    assert q.skew_per_lot == pytest.approx(skew, rel=1e-12)
    assert q.half_spread == pytest.approx(2.9426, abs=1e-3)


pos = st.floats(0.05, 5.0)


@given(pos, pos, st.floats(0.1, 2.0), st.floats(0.001, 0.2), st.integers(1, 20))
def test_monotonicity(sigma, a, k, g, d):
    base = glft_quote(sigma, a, k, g, d)
    assert base.half_spread > 0 and base.skew_per_lot > 0
    # more volatility => wider and more inventory-averse
    hi = glft_quote(sigma * 2, a, k, g, d)
    assert hi.half_spread > base.half_spread and hi.skew_per_lot > base.skew_per_lot
    # more risk aversion => stronger inventory skew
    assert glft_quote(sigma, a, k, g * 2, d).skew_per_lot > base.skew_per_lot


def test_inventory_skew_direction():
    q = glft_quote(1.0, 0.6, 0.35, 0.02, 5)
    fair = 100.0
    for inv, direction in ((10, -1), (-10, 1), (0, 0)):
        r = fair - inv * q.skew_per_lot
        assert math.copysign(1, r - fair) == direction or (direction == 0 and r == fair)


@pytest.mark.parametrize("bad", [(0, 1, 1, 1, 1), (1, -1, 1, 1, 1), (1, 1, 0, 1, 1), (1, 1, 1, 0, 1), (1, 1, 1, 1, 0)])
def test_rejects_non_positive(bad):
    with pytest.raises(ValueError):
        glft_quote(*bad)


def test_tiny_gamma_no_overflow():
    q = glft_quote(1.0, 0.6, 0.35, 1e-9, 5)
    assert math.isfinite(q.half_spread) and math.isfinite(q.skew_per_lot)
