"""Estimators recover known parameters from synthetic data and resist outliers."""

import math
import random

import pytest

from yubimm.strategy.estimators import (
    FillIntensityEstimator, FlowImbalance, MarkoutTracker, VolatilityEstimator,
)


def _walk(sigma, n, seed, noise=0.0, jump_rate=0.0, jump=0.0):
    rng = random.Random(seed)
    v, out = 1000.0, []
    for _ in range(n):
        v += rng.gauss(0, sigma)
        if rng.random() < jump_rate:
            v += rng.choice((-1, 1)) * jump
        out.append(v + rng.gauss(0, noise))
    return out


@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.0])
def test_vol_recovers_sigma_despite_microstructure_noise(sigma):
    est = VolatilityEstimator(60, prior_sigma=5.0, floor=0.01)
    for f in _walk(sigma, 4000, 1, noise=0.7):
        est.update(f)
    assert est.sigma == pytest.approx(sigma, rel=0.2)


def test_vol_is_robust_to_jumps():
    clean, jumpy = (VolatilityEstimator(60, 1.0, 0.01) for _ in range(2))
    for f in _walk(1.0, 4000, 2):
        clean.update(f)
    for f in _walk(1.0, 4000, 2, jump_rate=0.02, jump=25):
        jumpy.update(f)
    assert jumpy.sigma == pytest.approx(clean.sigma, rel=0.25)
    assert jumpy.step_rms > clean.step_rms  # the jump detector *does* see jumps


def test_markout_toxicity_detects_informed_flow_only():
    rng = random.Random(3)
    tox, benign = MarkoutTracker(10, 40), MarkoutTracker(10, 40)
    fair = 1000.0
    for t in range(3000):
        fair += rng.gauss(0, 1)
        if t % 5 == 0:
            # informed seller: our recorded fair at the fill is ~4 ticks above
            # where the market settles => post-fill drift of about -4 per lot
            tox.record_fill(t, +1, fair + 4.0, 1)
            benign.record_fill(t, rng.choice((1, -1)), fair, 1)
        tox.update(t, fair, 1.0)
        benign.update(t, fair, 1.0)
    assert tox.toxicity(+1, 1.0) > 0.5
    assert benign.toxicity(+1, 1.0) < 0.35 and benign.toxicity(-1, 1.0) < 0.35


def test_toxicity_decays_without_new_fills():
    m = MarkoutTracker(1, 10, time_halflife=50)
    for t in range(20):
        m.record_fill(t, 1, 100.0, 1)
        m.update(t + 1, 97.0, 1.0)
    before = m.toxicity(1, 1.0)
    for t in range(21, 400):
        m.update(t, 97.0, 1.0)
    assert before > 0.5 and m.toxicity(1, 1.0) < 0.01 * before


def test_fill_intensity_recovers_kappa():
    rng = random.Random(4)
    true_a, true_k = 0.8, 0.5
    est = FillIntensityEstimator(prior_a=0.3, prior_kappa=1.2, prior_strength=1.0, decay=1.0)
    for _ in range(60_000):
        d = rng.randint(0, 8)
        est.observe(d, rng.random() < min(1.0, true_a * math.exp(-true_k * d)))
        est.step()
    assert est.kappa == pytest.approx(true_k, rel=0.15)
    assert est.a == pytest.approx(true_a, rel=0.2)


def test_fill_intensity_shrinks_thin_samples_to_prior():
    est = FillIntensityEstimator(prior_a=0.6, prior_kappa=0.35)
    for _ in range(60):  # tiny, degenerate sample
        est.observe(12, True)
        est.step()
    assert est.kappa == pytest.approx(0.35) and est.a == pytest.approx(0.6)


def test_flow_imbalance_sign_and_bounds():
    f = FlowImbalance(5)
    for _ in range(50):
        f.update(+10, 10)
    assert 0.9 < f.value <= 1.0
    for _ in range(200):
        f.update(-3, 3)
    assert -1.0 <= f.value < -0.9
