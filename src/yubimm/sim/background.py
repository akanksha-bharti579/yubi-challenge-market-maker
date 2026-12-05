"""Background participants: liquidity, noise and the adversaries.

These are *privileged* where realism calls for it (informed traders and the
sniper read the hidden fundamental) and they share the world's seeded RNG so
runs are exactly reproducible.
"""

from __future__ import annotations

import math

from yubimm.sim.world import World
from yubimm.types import (
    Action, CancelAll, CancelOrder, MarketView, PlaceOrder, Side, TimeInForce,
)


def _ioc(side: Side, price: int, qty: int) -> PlaceOrder:
    return PlaceOrder(side, max(1, price), qty, TimeInForce.IOC)


class LiquidityProvider:
    """Slow institutional LP: wide multi-level quotes around a *lagged, noisy*
    view of the fundamental, refreshed stochastically. Its staleness after a
    jump is exactly what snipers exploit."""

    def __init__(self, world: World, name: str = "bg_lp") -> None:
        self.world, self.name = world, name

    def on_step(self, view: MarketView) -> list[Action]:
        sc, rng = self.world.scenario, self.world.rng
        if view.step > 0 and rng.random() > sc.lp_refresh:
            return []
        ref = self.world.value(max(0, view.step - sc.lp_lag)) + rng.gauss(0.0, 0.5)
        acts: list[Action] = [CancelAll()]
        for k in range(sc.lp_levels):
            off = sc.lp_half_spread + sc.lp_level_gap * k
            acts.append(PlaceOrder(Side.BUY, max(1, math.floor(ref - off)), sc.lp_size * (k + 1)))
            acts.append(PlaceOrder(Side.SELL, math.ceil(ref + off), sc.lp_size * (k + 1)))
        return acts


class NoiseTraders:
    """Uninformed liquidity takers: Poisson-many market orders per step, random
    side and size. This is the flow a market maker is paid to serve."""

    def __init__(self, world: World, name: str = "bg_noise") -> None:
        self.world, self.name = world, name

    def _poisson(self, lam: float) -> int:
        rng = self.world.rng
        limit, k, p = math.exp(-lam), 0, 1.0
        while True:
            p *= rng.random()
            if p <= limit:
                return k
            k += 1

    def on_step(self, view: MarketView) -> list[Action]:
        sc, rng = self.world.scenario, self.world.rng
        acts: list[Action] = []
        for _ in range(self._poisson(sc.noise_rate)):
            qty = rng.randint(1, sc.noise_max_qty)
            if rng.random() < 0.5:
                if view.best_ask is not None:
                    acts.append(_ioc(Side.BUY, view.best_ask + sc.taker_slippage, qty))
            elif view.best_bid is not None:
                acts.append(_ioc(Side.SELL, view.best_bid - sc.taker_slippage, qty))
        return acts


class InformedTrader:
    """Knows the fundamental (optionally ``lookahead`` steps into the future) and
    takes any quote mispriced by at least ``edge`` ticks: toxic flow."""

    def __init__(self, world: World, name: str = "bg_informed") -> None:
        self.world, self.name = world, name

    def on_step(self, view: MarketView) -> list[Action]:
        sc, rng = self.world.scenario, self.world.rng
        if rng.random() > sc.informed_rate:
            return []
        v = self.world.value(view.step + sc.informed_lookahead)
        if view.best_ask is not None and v - view.best_ask >= sc.informed_edge:
            return [_ioc(Side.BUY, math.floor(v - sc.informed_edge), sc.informed_qty)]
        if view.best_bid is not None and view.best_bid - v >= sc.informed_edge:
            return [_ioc(Side.SELL, math.ceil(v + sc.informed_edge), sc.informed_qty)]
        return []


class Sniper:
    """Latency-advantaged arbitrageur: on jump steps it often acts *before* the
    market makers (see Simulation) and sweeps every quote that is now stale."""

    def __init__(self, world: World, name: str = "bg_sniper", max_qty: int = 40) -> None:
        self.world, self.name, self.max_qty = world, name, max_qty

    def on_step(self, view: MarketView) -> list[Action]:
        v = self.world.value(view.step)
        if view.best_ask is not None and v - view.best_ask >= 1.0:
            return [_ioc(Side.BUY, math.floor(v - 1.0), self.max_qty)]
        if view.best_bid is not None and view.best_bid - v >= 1.0:
            return [_ioc(Side.SELL, math.ceil(v + 1.0), self.max_qty)]
        return []


class MomentumTraders:
    """Trend chasers: market orders in the direction of the recent price move.
    Not informed, but correlated: they make inventory pile up one way."""

    def __init__(self, world: World, name: str = "bg_momentum", window: int = 20) -> None:
        self.world, self.name, self.window = world, name, window
        self._mids: list[float] = []

    def on_step(self, view: MarketView) -> list[Action]:
        sc, rng = self.world.scenario, self.world.rng
        if view.best_bid is not None and view.best_ask is not None:
            self._mids.append((view.best_bid + view.best_ask) / 2)
            self._mids = self._mids[-self.window:]
        if len(self._mids) < self.window or rng.random() > sc.momentum_rate:
            return []
        move = self._mids[-1] - self._mids[0]
        if abs(move) < 2:
            return []
        qty = rng.randint(1, 4)
        if move > 0 and view.best_ask is not None:
            return [_ioc(Side.BUY, view.best_ask + 5, qty)]
        if move < 0 and view.best_bid is not None:
            return [_ioc(Side.SELL, view.best_bid - 5, qty)]
        return []


class Spoofer:
    """Manipulator. Phase 1: post a large *fake* wall one tick behind the touch
    to skew the book imbalance. Phase 2: trade aggressively the other way into
    market makers that moved their quotes toward the wall. Phase 3: pull the wall.
    """

    def __init__(self, world: World, name: str = "bg_spoofer", wall: int = 300,
                 hold: int = 3, period: int = 25) -> None:
        self.world, self.name = world, name
        self.wall, self.hold, self.period = wall, hold, period
        self._phase_start = 0
        self._dir = Side.BUY

    def on_step(self, view: MarketView) -> list[Action]:
        rng = self.world.rng
        t = view.step - self._phase_start
        if t == 0:
            self._dir = rng.choice((Side.BUY, Side.SELL))
            if self._dir is Side.BUY and view.best_bid is not None:
                return [PlaceOrder(Side.BUY, view.best_bid - 1, self.wall)]
            if self._dir is Side.SELL and view.best_ask is not None:
                return [PlaceOrder(Side.SELL, view.best_ask + 1, self.wall)]
            return []
        if t == self.hold:
            # fake bids are up -> sell into inflated bids (and vice versa)
            acts: list[Action] = []
            if self._dir is Side.BUY and view.best_bid is not None:
                acts.append(_ioc(Side.SELL, view.best_bid, 8))
            elif self._dir is Side.SELL and view.best_ask is not None:
                acts.append(_ioc(Side.BUY, view.best_ask, 8))
            acts += [CancelOrder(oid) for oid in view.my_open_orders]
            return acts
        if t >= self.period:
            self._phase_start = view.step + 1  # next step starts a new cycle
        return []
