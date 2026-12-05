"""Online estimators. All are O(1) per update and allocation-free in steady state,
so the agent's per-step decision cost does not grow with episode length.
"""

from __future__ import annotations

import bisect
import math
from collections import deque


def _alpha(halflife: float) -> float:
    return 1.0 - 0.5 ** (1.0 / max(halflife, 1e-9))


class Ewma:
    __slots__ = ("alpha", "value", "initialised")

    def __init__(self, halflife: float, init: float = 0.0) -> None:
        self.alpha = _alpha(halflife)
        self.value = init
        self.initialised = False

    def update(self, x: float) -> float:
        if not self.initialised:
            self.value, self.initialised = x, True
        else:
            self.value += self.alpha * (x - self.value)
        return self.value


class VolatilityEstimator:
    """Sub-sampled realised volatility -> sigma in ticks/sqrt(step).

    Observed fair value = true value + microstructure noise (eta). One-step
    squared changes estimate  sigma^2 + 2*eta^2 / 1, which is badly biased when the
    book is noisy relative to the true diffusion. Using k-step changes,
    (f_t - f_{t-k})^2 / k  estimates  sigma^2 + 2*eta^2/k, so the noise bias
    shrinks by a factor k (Zhang, Mykland & Ait-Sahalia 2005 idea, single scale).

    ``step_rms`` (one-step RMS change, noise included) is kept separately: it is
    the right yardstick for *jump detection*, where we ask "is this one-step move
    abnormal relative to normal one-step moves?".

    Jump robustness: the diffusive sigma is a *rolling median* estimator,

        sigma = 1.4826 * median(|r|) / sqrt(k),   r_t = f_t - f_{t-k}

    over the last ``window`` k-step returns (1.4826 makes the MAD consistent
    for a Gaussian). The median has a 50% breakdown point, so jumps barely move it.
    That includes the multi-step "staircase" re-pricing after a jump while the
    book catches up, which defeats bipower variation. Jumps are handled by the
    agent's shock guard instead of by inflating the diffusive sigma (which
    would widen GLFT quotes for hundreds of steps after every jump).
    Until ``window/4`` returns are available the prior is used.
    Cost: O(window) per update via bisect insort into a sorted list
    (window=300 => a few microseconds).
    """

    def __init__(self, halflife: float, prior_sigma: float, floor: float,
                 clip: float = 6.0, k: int = 10, window: int = 300):
        self.k = k
        self.prior_sigma = prior_sigma
        self._step_var = Ewma(halflife, prior_sigma ** 2)
        self._step_var.initialised = True
        self.floor = floor
        self.clip = clip
        self._hist: deque[float] = deque(maxlen=k + 1)
        self._abs_r: deque[float] = deque()
        self._sorted: list[float] = []
        self.window = window
        self._sigma = prior_sigma

    @property
    def sigma(self) -> float:
        return max(self._sigma, self.floor)

    @property
    def step_rms(self) -> float:
        return max(math.sqrt(self._step_var.value), self.floor)

    def update(self, fair: float) -> float:
        h = self._hist
        if h:
            d1 = fair - h[-1]
            cap1 = self.clip * self.step_rms
            d1 = max(-cap1, min(cap1, d1))
            self._step_var.update(d1 * d1)
        h.append(fair)
        if len(h) == h.maxlen:
            x = abs(fair - h[0])
            self._abs_r.append(x)
            bisect.insort(self._sorted, x)
            if len(self._abs_r) > self.window:
                old = self._abs_r.popleft()
                del self._sorted[bisect.bisect_left(self._sorted, old)]
            n = len(self._sorted)
            if n >= self.window // 4:
                s = self._sorted
                med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
                self._sigma = 1.4826 * med / math.sqrt(self.k)
        return self.sigma


class FlowImbalance:
    """Signed aggressor volume imbalance in [-1, 1] (EWMA of buys-sells / total).

    Positive => persistent aggressive buying, i.e. the market is being lifted.
    """

    def __init__(self, halflife: float) -> None:
        self._signed = Ewma(halflife, 0.0)
        self._total = Ewma(halflife, 0.0)
        self._signed.initialised = self._total.initialised = True

    def update(self, signed_volume: float, total_volume: float) -> float:
        self._signed.update(signed_volume)
        self._total.update(total_volume)
        return self.value

    @property
    def value(self) -> float:
        if self._total.value <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, self._signed.value / self._total.value))


class MarkoutTracker:
    """Measures adverse selection directly from our own fills.

    For a fill on side s (+1 we bought, -1 we sold) at step t we record our fair
    value f_t, and ``horizon`` steps later score the *post-fill drift*

        adverse = s * (f_{t+h} - f_t)

    i.e. how far the market moved against (negative) or for us after we traded.
    This deliberately excludes the spread we captured (s*(f_t - price)): a
    profitable-looking fill can still be toxic, and mixing the two lets a wide
    spread mask an informed counterparty. Under uninformed flow E[adverse] = 0.

    Persistent negative drift on bid fills means the people selling to us know
    something (toxic sellers); likewise for ask fills. Toxicity per side is the
    EWMA of that drift's *losses*, scaled by the expected random move
    sigma*sqrt(h), so it is dimensionless and comparable across vol regimes.

    Two guards against a self-reinforcing "toxic -> quote wide -> no fills ->
    toxicity never updates" spiral:
      * each scored drift is winsorised at +-clip*sigma*sqrt(h): a single jump
        (handled by the shock guard) cannot dominate the persistent signal;
      * the estimate decays toward 0 in *time* (``time_halflife`` steps), not
        only per fill, so the agent re-tests the market after flow normalises.
    """

    def __init__(self, horizon: int, halflife: float, time_halflife: float = 150.0,
                 clip: float = 3.0) -> None:
        self.horizon = horizon
        self.clip = clip
        self._time_decay = 0.5 ** (1.0 / time_halflife)
        self._pending: deque[tuple[int, int, float, int]] = deque()  # (step, sign, fair@fill, qty)
        self._mk = {1: Ewma(halflife, 0.0), -1: Ewma(halflife, 0.0)}
        for e in self._mk.values():
            e.initialised = True
        self.n_scored = 0

    def record_fill(self, step: int, sign: int, fair_at_fill: float, qty: int) -> None:
        self._pending.append((step, sign, fair_at_fill, qty))

    def update(self, step: int, fair: float, sigma: float = 1.0) -> None:
        for ew in self._mk.values():
            ew.value *= self._time_decay
        cap = self.clip * sigma * math.sqrt(self.horizon)
        while self._pending and step - self._pending[0][0] >= self.horizon:
            _, sign, f0, qty = self._pending.popleft()
            mk = max(-cap, min(cap, sign * (fair - f0)))
            ew = self._mk[sign]
            # qty-weighted EWMA: apply the update once per lot (capped for O(1))
            for _ in range(min(qty, 5)):
                ew.update(mk)
            self.n_scored += 1

    def markout(self, sign: int) -> float:
        return self._mk[sign].value

    def toxicity(self, sign: int, sigma: float) -> float:
        scale = max(sigma * math.sqrt(self.horizon), 1e-9)
        return max(0.0, -self._mk[sign].value) / scale


class FillIntensityEstimator:
    """Online estimate of the fill-intensity curve lambda(delta) = A * exp(-kappa*delta)
    used by the GLFT model, from our *own* quoting history.

    Each step we record, per side, the distance (ticks from fair) at which we
    were quoting ("exposure") and whether that quote was hit ("hits").
    log(hits/exposure) is regressed on delta with exposure weights. Counts decay
    geometrically so the estimate tracks regime changes. Falls back to priors
    until enough distinct distances have been observed, and is clamped to a
    sane range so a degenerate sample cannot produce absurd quotes.
    """

    def __init__(self, prior_a: float, prior_kappa: float, max_delta: int = 15,
                 decay: float = 0.999, min_exposure: float = 30.0,
                 kappa_bounds: tuple[float, float] = (0.15, 1.5),
                 a_bounds: tuple[float, float] = (0.05, 3.0),
                 prior_strength: float = 400.0) -> None:
        self.prior_a, self.prior_kappa = prior_a, prior_kappa
        self.max_delta = max_delta
        self.decay = decay
        self.min_exposure = min_exposure
        self.kappa_bounds, self.a_bounds = kappa_bounds, a_bounds
        self.prior_strength = prior_strength
        self._exp = [0.0] * (max_delta + 1)
        self._hit = [0.0] * (max_delta + 1)
        self.a, self.kappa = prior_a, prior_kappa
        self._since_fit = 0

    def observe(self, delta: float, hit: bool) -> None:
        d = int(round(max(0.0, min(float(self.max_delta), delta))))
        self._exp[d] += 1.0
        if hit:
            self._hit[d] += 1.0

    def step(self) -> None:
        dec = self.decay
        for i in range(len(self._exp)):
            self._exp[i] *= dec
            self._hit[i] *= dec
        self._since_fit += 1
        if self._since_fit >= 50:
            self._since_fit = 0
            self._fit()

    def _fit(self) -> None:
        xs, ys, ws = [], [], []
        for d, (e, h) in enumerate(zip(self._exp, self._hit)):
            if e >= self.min_exposure and h > 0:
                xs.append(float(d))
                ys.append(math.log(h / e))
                ws.append(e)
        if len(xs) < 3:
            return  # need >= 3 distinct distances for a meaningful slope
        sw = sum(ws)
        mx = sum(w * x for w, x in zip(ws, xs)) / sw
        my = sum(w * y for w, y in zip(ws, ys)) / sw
        sxx = sum(w * (x - mx) ** 2 for w, x in zip(ws, xs))
        if sxx <= 1e-9:
            return
        slope = sum(w * (x - mx) * (y - my) for w, x, y in zip(ws, xs, ys)) / sxx
        kappa_fit = -slope
        if not (kappa_fit > 0):
            return  # fill rate not decreasing with distance: keep previous fit
        a_fit = math.exp(my + kappa_fit * mx)
        # Shrink toward the prior with weight n/(n + n0): a thin or one-sided
        # sample cannot drag the model into a self-reinforcing wide-quote spiral
        # (wide quotes -> few fills -> low kappa -> wider quotes).
        w = sw / (sw + self.prior_strength)
        kappa = w * kappa_fit + (1 - w) * self.prior_kappa
        a = math.exp(w * math.log(a_fit) + (1 - w) * math.log(self.prior_a))
        lo, hi = self.kappa_bounds
        self.kappa = min(hi, max(lo, kappa))
        self.a = min(self.a_bounds[1], max(self.a_bounds[0], a))
