"""Gueant-Lehalle-Fernandez-Tapia (GLFT) optimal market-making quotes.

Model (Avellaneda & Stoikov 2008; closed-form asymptotics: Gueant, Lehalle &
Fernandez-Tapia 2013, Gueant 2017 "Optimal market making"):

* mid-price  dS_t = sigma dW_t
* our bid/ask at distances delta_b, delta_a from S are hit by Poisson flow with
  intensity  lambda(delta) = A * exp(-kappa * delta)
* the agent maximises E[-exp(-gamma * terminal wealth)] (CARA utility),
  infinite-horizon / ergodic regime (no terminal time), quote size Delta.

The asymptotic optimal quotes are

    delta_b(q) = c1 + (Delta/2) * sigma * c2 + q * sigma * c2
    delta_a(q) = c1 + (Delta/2) * sigma * c2 - q * sigma * c2

    c1 = 1/(gamma*Delta) * ln(1 + gamma*Delta/kappa)
    c2 = sqrt( gamma / (2*A*Delta*kappa) * (1 + gamma*Delta/kappa)^(kappa/(gamma*Delta) + 1) )

so ``half_spread = c1 + Delta*sigma*c2/2`` is inventory-independent and the
*reservation price* shifts linearly in inventory: ``r = S - q*sigma*c2``.
Units: delta and sigma in ticks, A in fills/step, kappa in 1/tick,
gamma in 1/(tick*lot), q and Delta in lots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GlftQuote:
    half_spread: float  # ticks, before inventory skew
    skew_per_lot: float  # ticks of reservation-price shift per lot of inventory
    c1: float
    c2: float


def glft_quote(sigma: float, a: float, kappa: float, gamma: float, delta_size: float) -> GlftQuote:
    if min(sigma, a, kappa, gamma, delta_size) <= 0:
        raise ValueError("GLFT parameters must be strictly positive")
    x = gamma * delta_size / kappa
    c1 = math.log1p(x) / (gamma * delta_size)
    # exponent (kappa/(gamma*Delta) + 1) can be large when gamma is tiny; use logs
    log_term = (1.0 / x + 1.0) * math.log1p(x)
    c2 = math.sqrt(gamma / (2.0 * a * delta_size * kappa) * math.exp(min(log_term, 700.0)))
    half = c1 + 0.5 * delta_size * sigma * c2
    return GlftQuote(half_spread=half, skew_per_lot=sigma * c2, c1=c1, c2=c2)
