"""Arena: several market makers trade head-to-head in one order book, live.

This is our own version of the tournament: every bot sees the same shared book,
competes for the same order flow, and can trade with the other bots. A live
leaderboard (``dashboard.serve`` + ``arena.html``) shows the race.

Two market sources:

``sim:<scenario>``
    The adversarial simulator (liquidity provider, noise, informed traders,
    sniper, ...). PnL is marked at the hidden true value, in tick-lots.

``binance`` / ``kraken`` / ``replay:<file>``
    A real exchange's public order book and trades, copied into our exchange
    every step:

    1. the "market" account cancels its old orders and re-posts the real book
       (top ``depth`` levels per side, sizes scaled by ``participation``);
    2. each bot, in a random order, sees the shared book and acts;
    3. every real trade since the last step arrives as an IOC order from the
       "real flow" account (same side and price limit, size scaled by
       ``participation``), so it fills whoever quotes the best price: a bot,
       or the copied real book.

    Bots that keep a resting order keep its time priority over the re-posted
    real book. Prices are snapped to the ``tick`` grid (bids down, asks up)
    and PnL is marked at the real mid, in quote currency. No order is ever
    sent to the real exchange.
"""

from __future__ import annotations

import random
import sys
import time
import urllib.error
from dataclasses import replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from yubimm.engine.exchange import Exchange
from yubimm.strategy import AdaptiveMarketMaker, AgentConfig, AvellanedaStoikovMarketMaker, NaiveMarketMaker
from yubimm.strategy.baselines import PennyJumper
from yubimm.strategy.risk import RiskLimits
from yubimm.types import CancelAll, PlaceOrder, Side, TimeInForce

BOTS = ("adaptive", "avellaneda", "naive", "penny", "naive_tight")
OURS = "adaptive"

# what each non-bot account is called on the leaderboard / trade feed
COUNTERPARTY = {
    "market": "real market", "real_flow": "real trader",
    "bg_lp": "other market maker", "bg_noise": "noise trader", "bg_informed": "informed trader",
    "bg_sniper": "sniper", "bg_momentum": "momentum trader", "bg_spoofer": "spoofer",
}


def make_bot(name: str, limits: RiskLimits, size: int = 5, absolute_loss: bool = False):
    """Every bot gets the same risk limits and quote size, so the match is fair."""
    if name == "adaptive":
        base = AgentConfig()
        cfg = replace(base, quote_size=size, scale_drawdown=not absolute_loss,
                      risk=replace(limits, max_order_qty=max(size, limits.max_order_qty)))
        return AdaptiveMarketMaker(name, cfg)
    if name == "avellaneda":
        return AvellanedaStoikovMarketMaker(name, size=size, limits=limits)
    if name == "naive":
        return NaiveMarketMaker(name, half_spread=2, size=size, limits=limits)
    if name == "naive_tight":
        return NaiveMarketMaker(name, half_spread=1, size=size, limits=limits)
    if name == "penny":
        return PennyJumper(name, size=size, limits=limits)
    raise ValueError(f"unknown bot {name!r}; choose from {', '.join(BOTS)}")


# ---------------------------------------------------------------------------
# market sources
# ---------------------------------------------------------------------------
class SimMarket:
    """The adversarial simulator, stepped one step at a time."""

    unit = "tick-lots"

    def __init__(self, scenario: str, bots: list, seed: int = 7, steps: int = 3000) -> None:
        from yubimm.sim import SCENARIOS, Simulation
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {scenario!r}; choose from {', '.join(SCENARIOS)}")
        self.sim = Simulation(SCENARIOS[scenario].with_steps(steps), bots, seed, strict=True)
        self.sim.start()
        self.ex: Exchange = self.sim.exchange
        self.label = f"simulator: {scenario} (seed {seed})"
        self.steps = steps
        self.mark: float | None = None

    @property
    def step_no(self) -> int:
        return self.sim.step_index

    def step(self) -> bool:
        if self.sim.step_index >= self.steps:
            return False
        s = self.sim.step()
        self.mark = float(self.sim.world.value(s))
        return True

    def mid(self) -> float | None:
        bb, ba = self.ex.book.best_bid(), self.ex.book.best_ask()
        return (bb + ba) / 2 if bb is not None and ba is not None else self.mark

    def equity(self, name: str) -> float:
        acc = self.ex.account(name)
        return float(acc.cash + acc.position * (self.mark or 0.0))

    def to_units(self, ticks: float) -> float:
        return ticks

    def lots_to_units(self, lots: int) -> float:
        return float(lots)

    def finish(self) -> None:
        self.sim.finish()  # strict: asserts cash and position conservation


class RealMarket:
    """A real exchange's live public book and trades, copied into our exchange."""

    MIRROR, FLOW = "market", "real_flow"

    def __init__(self, feed, bots: list, tick: str = "1", lot: str = "0.001",
                 participation: float = 0.05, depth: int = 10, steps: int = 0,
                 max_errors: int = 20, seed: int = 7, log=sys.stderr) -> None:
        self.feed = feed
        self.tick, self.lot = Decimal(str(tick)), Decimal(str(lot))
        self.part = Decimal(str(participation))
        self.depth, self.steps, self.max_errors, self.log = depth, steps, max_errors, log
        self.ex = Exchange(depth_levels=10)
        self.bots = list(bots)
        for name in (self.MIRROR, self.FLOW, *(b.name for b in self.bots)):
            self.ex.register(name)
        self.rng = random.Random(seed)
        self._carry = {Side.BUY: Decimal(0), Side.SELL: Decimal(0)}
        self.mark: Decimal | None = None
        self.feed_errors = 0
        self.label = f"{feed.name} {feed.symbol}, live public data, {float(self.part):.0%} participation"
        self.unit = "quote currency"

    @property
    def step_no(self) -> int:
        return self.ex.step

    def _grid(self, levels, side: Side) -> list[tuple[int, int]]:
        rnd = ROUND_FLOOR if side is Side.BUY else ROUND_CEILING
        agg: dict[int, Decimal] = {}
        for p, q in levels:
            if p > 0 and q > 0:
                t = int((p / self.tick).to_integral_value(rounding=rnd))
                agg[t] = agg.get(t, Decimal(0)) + q
        out = sorted(agg.items(), key=lambda x: -x[0] if side is Side.BUY else x[0])[: self.depth]
        return [(t, min(Exchange.MAX_ORDER_QTY, max(1, int(q * self.part / self.lot)))) for t, q in out]

    def step(self) -> bool:
        if self.steps and self.ex.step >= self.steps:
            return False
        errors = 0
        while True:
            try:
                raw_bids, raw_asks = self.feed.book()
                trades = self.feed.trades()
                break
            except EOFError:
                return False
            except (urllib.error.URLError, OSError, ValueError, KeyError, ConnectionError) as exc:
                errors += 1
                self.feed_errors += 1
                print(f"feed error ({errors}/{self.max_errors}): {exc!r}", file=self.log)
                if errors >= self.max_errors:
                    return False
                time.sleep(1.0)
        self.ex.step += 1
        bids, asks = self._grid(raw_bids, Side.BUY), self._grid(raw_asks, Side.SELL)
        if bids and asks:
            asks = [(p, q) for p, q in asks if p > bids[0][0]]  # snapping can make them touch

        # 1. the real book is re-posted (bots already resting keep time priority)
        mirror = [CancelAll()]
        mirror += [PlaceOrder(Side.BUY, p, q) for p, q in bids]
        mirror += [PlaceOrder(Side.SELL, p, q) for p, q in asks]
        self.ex.apply(self.MIRROR, mirror)

        # 2. every bot sees the shared book and acts, in a random order
        order = list(self.bots)
        self.rng.shuffle(order)
        for b in order:
            self.ex.apply(b.name, b.on_step(self.ex.view_for(b.name)))

        # 3. real trades arrive as IOC orders at their real price limit
        for p, q, side in trades:
            self._carry[side] += q * self.part
            lots = int(self._carry[side] / self.lot)
            if lots < 1:
                continue
            self._carry[side] -= lots * self.lot
            rnd = ROUND_CEILING if side is Side.BUY else ROUND_FLOOR
            limit = int((p / self.tick).to_integral_value(rounding=rnd))
            self.ex.apply(self.FLOW, [PlaceOrder(side, limit, min(lots, Exchange.MAX_ORDER_QTY), TimeInForce.IOC)])

        if raw_bids and raw_asks:
            self.mark = (max(p for p, _ in raw_bids) + min(p for p, _ in raw_asks)) / 2
        return True

    def mid(self) -> float | None:
        return float(self.mark) if self.mark is not None else None

    def equity(self, name: str) -> float:
        acc = self.ex.account(name)
        if self.mark is None:
            return 0.0
        return float((Decimal(acc.cash) * self.tick + Decimal(acc.position) * self.mark) * self.lot)

    def to_units(self, ticks: float) -> float:
        return float(Decimal(str(ticks)) * self.tick)

    def lots_to_units(self, lots: int) -> float:
        return float(Decimal(lots) * self.lot)

    def finish(self) -> None:
        accts = [self.ex.account(o) for o in self.ex.owners()]
        assert sum(a.position for a in accts) == 0, "position not conserved"
        assert sum(a.cash for a in accts) == 0, "cash not conserved"


# ---------------------------------------------------------------------------
# leaderboard state (read by the dashboard thread)
# ---------------------------------------------------------------------------
class ArenaBoard:
    def __init__(self, market, bots: list, meta: dict) -> None:
        import threading
        self.market, self.bots = market, bots
        self.names = [b.name for b in bots]
        self.meta = dict(meta, bots=self.names, ours=OURS, source=market.label,
                         started=time.time(), finished=False)
        self.points: list[dict] = []
        self.trades: list[dict] = []
        self.board: list[dict] = []
        self.events: list[dict] = []
        self.ladder: dict = {"bids": [], "asks": []}
        self.stats: dict = {}
        self._lock = threading.Lock()
        self._seen = 0
        self._leader: str | None = None
        self._flags: dict[tuple[str, str], object] = {}
        self._start_mid: float | None = None
        self._lead_changes = 0
        self._max_pos = meta.get("max_position_lots")
        self._stats = {n: {"fills": 0, "volume": 0, "maker": 0, "peak": 0.0, "dd": 0.0} for n in self.names}

    @staticmethod
    def _who(name: str) -> str:
        return COUNTERPARTY.get(name, name)

    def _flag(self, bot: str, key: str, value, on_change) -> None:
        """Emit an event when a per-bot flag changes (not on its first value)."""
        k = (bot, key)
        if k in self._flags and self._flags[k] != value:
            on_change(value)
        self._flags[k] = value

    def _ladder(self, levels: int = 8) -> dict:
        m, book = self.market, self.market.ex.book
        own: dict[tuple[Side, int], dict[str, int]] = {}
        for b in self.names:
            for o in book.open_orders(b):
                if o.active and o.remaining > 0:
                    d = own.setdefault((o.side, o.price), {})
                    d[b] = d.get(b, 0) + o.remaining
        out = {}
        for side, key in ((Side.BUY, "bids"), (Side.SELL, "asks")):
            rows = []
            for price, qty in book.depth(side, levels):
                bots = own.get((side, price), {})
                rows.append({"px": m.to_units(price), "qty": m.lots_to_units(qty),
                             "bots": {b: m.lots_to_units(q) for b, q in bots.items()},
                             "other": m.lots_to_units(qty - sum(bots.values()))})
            out[key] = rows
        return out

    def record(self) -> None:
        m, ex = self.market, self.market.ex
        now, step = time.time(), m.step_no
        new_trades = []
        for f in ex.fill_log[self._seen:]:
            involved = [n for n in (f.maker_owner, f.taker_owner) if n in self._stats]
            if not involved:
                continue
            for n in involved:
                st = self._stats[n]
                st["fills"] += 1
                st["volume"] += f.qty
                if n == f.maker_owner:
                    st["maker"] += f.qty
            buyer = f.taker_owner if f.aggressor_side is Side.BUY else f.maker_owner
            seller = f.maker_owner if f.aggressor_side is Side.BUY else f.taker_owner
            new_trades.append({
                "t": now, "step": step, "px": m.to_units(f.price), "qty": m.lots_to_units(f.qty),
                "buyer": self._who(buyer), "seller": self._who(seller),
                "bot_vs_bot": buyer in self._stats and seller in self._stats,
            })
        self._seen = len(ex.fill_log)

        total_vol = sum(s["volume"] for s in self._stats.values()) or 1
        rows = []
        for b in self.bots:
            n, st = b.name, self._stats[b.name]
            eq = m.equity(n)
            st["peak"] = max(st["peak"], eq)
            st["dd"] = max(st["dd"], st["peak"] - eq)
            gate = getattr(b, "gate", None)
            reduce_only = bool(gate and gate.reduce_only(ex.step))
            mine = [o for o in ex.book.open_orders(n)]
            bid = max((o.price for o in mine if o.side is Side.BUY), default=None)
            ask = min((o.price for o in mine if o.side is Side.SELL), default=None)
            rows.append({
                "bot": n, "pnl": eq, "pos": m.lots_to_units(ex.account(n).position),
                "fills": st["fills"], "volume": m.lots_to_units(st["volume"]),
                "share": st["volume"] / total_vol, "maker_pct": st["maker"] / st["volume"] if st["volume"] else None,
                "max_dd": st["dd"], "reduce_only": reduce_only,
                "kills": gate.state.kill_events if gate else 0,
                "bid": m.to_units(bid) if bid is not None else None,
                "ask": m.to_units(ask) if ask is not None else None,
            })
        ranked = sorted(rows, key=lambda r: -r["pnl"])
        for i, r in enumerate(ranked, 1):
            r["rank"] = i

        # race control: things a person watching would want called out
        ev = []
        def say(kind, text, bot=None):
            ev.append({"t": now, "step": step, "kind": kind, "text": text, "bot": bot})
        lead = ranked[0]["bot"] if ranked else None
        if self._leader is not None and lead != self._leader and len(self.points) > 5:
            self._lead_changes += 1
            say("lead", f"{lead} overtakes {self._leader} and is now in first place", lead)
        self._leader = lead
        for b, r in zip(self.bots, rows):
            n = b.name
            self._flag(n, "reduce", r["reduce_only"], lambda on, n=n: say(
                "risk", f"{n} lost as much as it is allowed to, so its safety stop kicked in: it now only makes trades that reduce its risk" if on
                else f"{n} is trading normally again", n))
            if self._max_pos:
                at = abs(m.ex.account(n).position) >= self._max_pos
                self._flag(n, "limit", at, lambda on, n=n, r=r: on and say(
                    "risk", f"{n} is holding the most it is allowed to ({r['pos']:+g}), so it stops adding more", n))
            dbg = getattr(b, "last_debug", None) or {}
            for side, k in (("bid", "mode_b"), ("ask", "mode_a")):
                if k in dbg:
                    self._flag(n, k, dbg[k], lambda mode, n=n, side=side: say(
                        "posture", f"{n} stops fighting for the best {'buy' if side == 'bid' else 'sell'} price: a rival keeps beating it by one step, and a price war would only lose money" if mode == "backoff"
                        else f"{n} competes for the best {'buy' if side == 'bid' else 'sell'} price again", n))
            if "shock" in dbg:
                self._flag(n, "shock", bool(dbg["shock"]), lambda on, n=n: say(
                    "market", f"{n} saw the price jump suddenly and moved its buy and sell prices further away to stay safe" if on
                    else f"{n} moved its prices back closer", n) if on else None)

        mid = m.mid()
        if self._start_mid is None and mid is not None:
            self._start_mid = mid
        bb, ba = ex.book.best_bid(), ex.book.best_ask()
        stats = {
            "mid": mid, "start_mid": self._start_mid,
            "best_bid": m.to_units(bb) if bb is not None else None,
            "best_ask": m.to_units(ba) if ba is not None else None,
            "spread": m.to_units(ba - bb) if bb is not None and ba is not None else None,
            "trades": len(ex.tape), "bot_fills": sum(st["fills"] for st in self._stats.values()),
            "lead_changes": self._lead_changes,
        }
        ladder = self._ladder()
        point = {"t": now, "step": step, "mid": m.mid(),
                 "pnl": [r["pnl"] for r in rows], "pos": [r["pos"] for r in rows]}
        with self._lock:
            self.points.append(point)
            self.trades.extend(new_trades)
            self.board = ranked
            self.events.extend(ev)
            self.stats, self.ladder = stats, ladder

    def close(self) -> None:
        with self._lock:
            self.meta["finished"] = True

    def snapshot(self, since_points: int = 0, since_trades: int = 0) -> dict:
        with self._lock:
            return {"meta": self.meta, "board": self.board, "stats": self.stats, "ladder": self.ladder,
                    "events": self.events[-40:],
                    "points": self.points[since_points:], "fills": self.trades[since_trades:],
                    "n_points": len(self.points), "n_fills": len(self.trades)}


def run_arena(market, board: ArenaBoard, interval: float = 1.0, log=sys.stderr,
              sleep=time.sleep, clock=time.monotonic) -> int:
    """Step the market in real time until it ends. Returns the number of steps."""
    n = 0
    next_t = clock()
    while True:
        now = clock()
        if now < next_t:
            sleep(next_t - now)
        next_t = max(next_t + interval, clock())
        if not market.step():
            break
        board.record()
        n += 1
        if board.board and (n % max(1, int(1 / max(interval, 1e-3))) == 0 or interval >= 1):
            lead = board.board[0]
            print(f"step {market.step_no:5d}  leader {lead['bot']:<12s} {lead['pnl']:+.2f}  " +
                  "  ".join(f"{r['bot']} {r['pnl']:+.2f}" for r in board.board[1:]), file=log, flush=True)
    market.finish()
    board.close()
    return n
