"""Pre-trade risk gate: "the strategy proposes, the risk gate disposes".

The gate is the *only* path from strategy to exchange, it is stateless with
respect to strategy internals, and it is deliberately simple enough to verify
by inspection. Every guarantee below holds regardless of what the strategy
(or a bug in it) proposes:

G1  Worst-case inventory: position + sum(open bid qty) <= max_position and
    position - sum(open ask qty) >= -max_position, *after* every action.
    Hence |position| <= max_position at all times, even if every resting order
    fills simultaneously (no reliance on cancels arriving in time).
G2  No self-crossing: a new buy is strictly below every own resting/new ask and
    vice-versa, so the agent never trades with itself.
G3  Fat-finger band: limit prices within +-price_band ticks of the reference
    price; order qty in [1, max_order_qty]; prices positive integers.
G4  Message-rate limit: at most max_actions per step (cancels prioritised, so
    the gate can always *reduce* risk).
G5  Drawdown kill-switch: if equity falls more than max_drawdown below its peak
    the agent enters reduce-only mode for ``cooldown`` steps: the gate itself
    cancels resting orders that add exposure, and only orders that move the
    worst-case inventory toward (never through) zero may be placed. Forced
    cancels are emitted first, so the rate limit can never crowd them out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from yubimm.types import Action, CancelAll, CancelOrder, MarketView, PlaceOrder, Side


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_position: int = 50
    max_order_qty: int = 20
    price_band: int = 60
    max_actions: int = 8
    max_drawdown: float = 2_500.0  # tick-lots
    cooldown: int = 150


@dataclass(slots=True)
class RiskState:
    peak_equity: float = 0.0
    reduce_only_until: int = -1
    kill_events: int = 0
    rejected: int = 0
    clipped: int = 0
    log: list[str] = field(default_factory=list)


class RiskGate:
    def __init__(self, limits: RiskLimits) -> None:
        self.limits = limits
        self.state = RiskState()

    def reduce_only(self, step: int) -> bool:
        return step < self.state.reduce_only_until

    def update_equity(self, step: int, equity: float) -> None:
        st = self.state
        if equity > st.peak_equity:
            st.peak_equity = equity
        if (st.peak_equity - equity > self.limits.max_drawdown
                and not self.reduce_only(step)):
            st.reduce_only_until = step + self.limits.cooldown
            st.kill_events += 1
            # re-arm relative to the current level so the switch does not
            # fire forever after a single loss episode
            st.peak_equity = equity
            if len(st.log) < 100:
                st.log.append(f"step {step}: drawdown limit hit -> reduce-only")

    def filter(self, view: MarketView, actions: list[Action], ref_price: float) -> list[Action]:
        lim = self.limits
        reduce_only = self.reduce_only(view.step)

        # Cancels first (they only ever reduce risk), then placements.
        cancels = [a for a in actions if isinstance(a, (CancelOrder, CancelAll))]
        places = [a for a in actions if isinstance(a, PlaceOrder)]

        resting = dict(view.my_open_orders)
        out: list[Action] = []
        if reduce_only:
            # G5 must not depend on the strategy cancelling its own orders: the
            # gate itself pulls every resting order that adds exposure, and
            # reducing-side orders beyond what flattens the position.
            pos0 = view.position
            budget = abs(pos0)
            reducing = Side.SELL if pos0 > 0 else Side.BUY if pos0 < 0 else None
            for o in sorted(resting.values(), key=lambda o: o.order_id):
                if o.side is reducing and o.remaining <= budget:
                    budget -= o.remaining
                    continue
                out.append(CancelOrder(o.order_id))
                resting.pop(o.order_id)
            cancels = [c for c in cancels
                       if not (isinstance(c, CancelOrder) and c.order_id not in resting)]
        for c in cancels:
            if len(out) >= lim.max_actions:
                break
            if isinstance(c, CancelAll):
                resting.clear()
                out.append(c)
            elif c.order_id in resting:
                resting.pop(c.order_id)
                out.append(c)
            else:
                self.state.rejected += 1

        open_bid = sum(o.remaining for o in resting.values() if o.side is Side.BUY)
        open_ask = sum(o.remaining for o in resting.values() if o.side is Side.SELL)
        own_asks = [o.price for o in resting.values() if o.side is Side.SELL]
        own_bids = [o.price for o in resting.values() if o.side is Side.BUY]
        pos = view.position

        for p in places:
            if len(out) >= lim.max_actions:
                self.state.rejected += 1
                continue
            # G3: syntactic / fat-finger checks
            if (not isinstance(p.price, int) or p.price <= 0 or not isinstance(p.qty, int)
                    or p.qty <= 0 or abs(p.price - ref_price) > lim.price_band):
                self.state.rejected += 1
                continue
            qty = min(p.qty, lim.max_order_qty)
            # G1 (+G5): worst-case inventory headroom on this side
            if p.side is Side.BUY:
                cap = lim.max_position
                if reduce_only:
                    cap = min(cap, 0)  # may only buy back a short, never go long
                headroom = cap - (pos + open_bid)
            else:
                floor = -lim.max_position
                if reduce_only:
                    floor = max(floor, 0)
                headroom = (pos - open_ask) - floor
            if headroom <= 0:
                self.state.rejected += 1
                continue
            if qty > headroom:
                qty = headroom
                self.state.clipped += 1
            # G2: never cross own orders
            if p.side is Side.BUY and own_asks and p.price >= min(own_asks):
                self.state.rejected += 1
                continue
            if p.side is Side.SELL and own_bids and p.price <= max(own_bids):
                self.state.rejected += 1
                continue
            out.append(PlaceOrder(p.side, p.price, qty, p.tif))
            if p.side is Side.BUY:
                open_bid += qty
                own_bids.append(p.price)
            else:
                open_ask += qty
                own_asks.append(p.price)
        return out
