"""Baseline market makers used as benchmarks and as tournament opponents.

Both use the *same* RiskGate limits as the adaptive agent, so any performance
difference comes from the quoting logic, not from looser risk.
"""

from __future__ import annotations

import math

from yubimm.strategy.common import external_book, reconcile
from yubimm.strategy.glft import glft_quote
from yubimm.strategy.risk import RiskGate, RiskLimits
from yubimm.types import Action, MarketView, Side


def _mid(view: MarketView, last: float | None) -> float | None:
    bids, asks = external_book(view)
    if bids and asks:
        return (bids[0][0] + asks[0][0]) / 2.0
    if view.tape:
        return float(view.tape[-1].price)
    return last


class NaiveMarketMaker:
    """Symmetric fixed-width quotes around the external mid. No inventory skew,
    no volatility or toxicity awareness: the textbook victim of adverse selection."""

    def __init__(self, name: str = "naive", half_spread: int = 2, size: int = 5,
                 limits: RiskLimits | None = None) -> None:
        self.name, self.half, self.size = name, half_spread, size
        self.gate = RiskGate(limits or RiskLimits())
        self.mid: float | None = None

    def on_step(self, view: MarketView) -> list[Action]:
        self.mid = _mid(view, self.mid)
        if self.mid is None:
            return []
        bid = math.floor(self.mid - self.half)
        ask = math.ceil(self.mid + self.half)
        acts = reconcile(view, Side.BUY, bid, self.size) + reconcile(view, Side.SELL, ask, self.size)
        return self.gate.filter(view, acts, self.mid)


class PennyJumper:
    """The most common hand-written tournament strategy: improve the external
    best bid and ask by one tick whenever the spread allows, light inventory
    skew. It wins queue priority on every trade, toxic ones included."""

    def __init__(self, name: str = "penny", size: int = 5, skew_every: int = 15,
                 limits: RiskLimits | None = None) -> None:
        self.name, self.size, self.skew_every = name, size, skew_every
        self.gate = RiskGate(limits or RiskLimits())
        self.mid: float | None = None

    def on_step(self, view: MarketView) -> list[Action]:
        bids, asks = external_book(view)
        self.mid = _mid(view, self.mid)
        if self.mid is None or not bids or not asks:
            return []
        bid, ask = bids[0][0] + 1, asks[0][0] - 1
        shift = int(view.position / self.skew_every)  # lean against inventory
        bid, ask = bid - max(shift, 0), ask - min(shift, 0)
        if ask - bid < 2:
            bid, ask = bids[0][0], asks[0][0]  # spread too tight to jump: join
        acts = reconcile(view, Side.BUY, bid, self.size) + reconcile(view, Side.SELL, ask, self.size)
        return self.gate.filter(view, acts, self.mid)


class AvellanedaStoikovMarketMaker:
    """Classic static-parameter GLFT/Avellaneda-Stoikov: inventory skew, but fixed
    sigma/A/kappa and no flow, toxicity or shock awareness."""

    def __init__(self, name: str = "avellaneda", sigma: float = 1.0, a: float = 0.6,
                 kappa: float = 0.35, gamma: float = 0.02, size: int = 5,
                 limits: RiskLimits | None = None) -> None:
        self.name, self.size = name, size
        self.quote = glft_quote(sigma, a, kappa, gamma, size)
        self.gate = RiskGate(limits or RiskLimits())
        self.mid: float | None = None

    def on_step(self, view: MarketView) -> list[Action]:
        self.mid = _mid(view, self.mid)
        if self.mid is None:
            return []
        r = self.mid - view.position * self.quote.skew_per_lot
        h = max(1.0, self.quote.half_spread)
        bid, ask = math.floor(r - h), math.ceil(r + h)
        bids, asks = external_book(view)
        if asks:
            bid = min(bid, asks[0][0] - 1)
        if bids:
            ask = max(ask, bids[0][0] + 1)
        if ask <= bid:
            ask = bid + 1
        acts = reconcile(view, Side.BUY, bid, self.size) + reconcile(view, Side.SELL, ask, self.size)
        return self.gate.filter(view, acts, self.mid)
