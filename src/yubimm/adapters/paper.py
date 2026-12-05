"""Live paper trading: the agent quotes against a REAL exchange's live order book.

    real exchange (public REST, no account, no key)
        -> order book + trade tape, polled every ``interval`` seconds
        -> PaperGateway: snaps prices to a tick grid, sizes to lots, simulates
           OUR fills against the real tape, keeps exact integer cash/position
        -> agent.on_step(MarketView)  (the same strategy + risk gate as everywhere)

No order is ever sent to the exchange: only public, read-only market data
endpoints are called. Our quotes are "virtual" and fill by these rules:

* a resting BUY at p fills when a real SELL-aggressor trade prints strictly
  BELOW p (it traded *through* us, so we would have been hit first), or when the
  real best ask drops to <= p (the market came to us). SELL is symmetric.
  Printing exactly AT our price does not fill us: we do not know our queue
  position, so we assume we were last in line (conservative).
* an IOC order fills immediately against the real displayed book, up to its size.

Known optimism, stated in the summary: our orders do not move the real market,
and a real trade's size is not shared with the real orders ahead of us.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Protocol

from yubimm.types import (
    Action, CancelAll, CancelOrder, Fill, MarketView, OpenOrderView, PlaceOrder, PublicTrade,
    Side, TimeInForce,
)

Level = tuple[Decimal, Decimal]                  # (price, size) in exchange units
RawTrade = tuple[Decimal, Decimal, Side]         # (price, size, aggressor side)


# ---------------------------------------------------------------------------
# Feeds: read-only public market data
# ---------------------------------------------------------------------------
class Feed(Protocol):
    name: str
    min_interval: float

    def book(self) -> tuple[list[Level], list[Level]]: ...
    def trades(self) -> list[RawTrade]: ...


def _get_json(url: str, timeout: float = 5.0):
    req = urllib.request.Request(url, headers={"User-Agent": "yubimm-paper/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https URLs)
        return json.loads(r.read())


class BinanceFeed:
    """Binance spot public REST (``/api/v3/depth`` and ``/api/v3/aggTrades``)."""

    name = "binance"
    min_interval = 0.5
    BASE = "https://api.binance.com/api/v3/"

    def __init__(self, symbol: str = "BTCUSDT", depth: int = 50) -> None:
        self.symbol = symbol.upper()
        self.depth = depth
        self._last_id: int | None = None

    def book(self):
        d = _get_json(self.BASE + "depth?" + urllib.parse.urlencode({"symbol": self.symbol, "limit": self.depth}))
        conv = lambda rows: [(Decimal(p), Decimal(q)) for p, q in rows]  # noqa: E731
        return conv(d["bids"]), conv(d["asks"])

    def trades(self):
        q = {"symbol": self.symbol, "limit": 1000}
        if self._last_id is not None:
            q["fromId"] = self._last_id + 1
        rows = _get_json(self.BASE + "aggTrades?" + urllib.parse.urlencode(q))
        first_call = self._last_id is None
        if rows:
            self._last_id = rows[-1]["a"]
        if first_call:  # history before we started is not "new"
            return []
        # "m": buyer is the maker  =>  the seller hit the bid  =>  aggressor SELL
        return [(Decimal(r["p"]), Decimal(r["q"]), Side.SELL if r["m"] else Side.BUY) for r in rows]


class KrakenFeed:
    """Kraken public REST (``/0/public/Depth`` and ``/0/public/Trades``)."""

    name = "kraken"
    min_interval = 2.0  # public endpoints allow about one call per second
    BASE = "https://api.kraken.com/0/public/"

    def __init__(self, symbol: str = "XBTUSD", depth: int = 50) -> None:
        self.symbol = symbol.upper()
        self.depth = depth
        self._since: str | None = None

    @staticmethod
    def _result(d):
        if d.get("error"):
            raise ConnectionError(f"kraken: {d['error']}")
        res = d["result"]
        return next(v for k, v in res.items() if k != "last"), res.get("last")

    def book(self):
        book, _ = self._result(_get_json(self.BASE + "Depth?" + urllib.parse.urlencode(
            {"pair": self.symbol, "count": self.depth})))
        conv = lambda rows: [(Decimal(r[0]), Decimal(r[1])) for r in rows]  # noqa: E731
        return conv(book["bids"]), conv(book["asks"])

    def trades(self):
        q = {"pair": self.symbol}
        if self._since is not None:
            q["since"] = self._since
        rows, last = self._result(_get_json(self.BASE + "Trades?" + urllib.parse.urlencode(q)))
        first_call = self._since is None
        self._since = str(last)
        if first_call:
            return []
        return [(Decimal(r[0]), Decimal(r[1]), Side.BUY if r[3] == "b" else Side.SELL) for r in rows]


class ReplayFeed:
    """Replays a session saved with ``paper --record`` (offline demos, no network).

    The recording holds the agent's view, so our own resting orders are removed
    from the book again before it is replayed. Raises EOFError at the end.
    """

    name = "replay"
    min_interval = 0.0

    def __init__(self, path: str, lot: str = "0.001") -> None:
        import pathlib
        self.symbol = pathlib.Path(path).name
        self.lot = Decimal(str(lot))
        with open(path, encoding="utf-8") as f:
            self._lines = [ln for ln in f if ln.strip()]
        self._i = -1
        self._m: dict = {}

    def book(self):
        self._i += 1
        if self._i >= len(self._lines):
            raise EOFError("end of recording")
        self._m = m = json.loads(self._lines[self._i])
        own: dict[tuple[str, str], int] = {}
        for o in m.get("open_orders", []):
            k = (o["side"], str(o["price"]))
            own[k] = own.get(k, 0) + int(o["remaining"])
        def side(rows, name):
            out = []
            for p, q in rows:
                q = int(q) - own.get((name, str(p)), 0)
                if q > 0:
                    out.append((Decimal(str(p)), q * self.lot))
            return out
        return side(m.get("bids", []), "BUY"), side(m.get("asks", []), "SELL")

    def trades(self):
        return [(Decimal(str(t["price"])), int(t["qty"]) * self.lot, Side(t["aggressor"]))
                for t in self._m.get("trades", [])]


FEEDS = {"binance": BinanceFeed, "kraken": KrakenFeed}


# ---------------------------------------------------------------------------
# Paper exchange
# ---------------------------------------------------------------------------
@dataclass
class _Paper:
    order_id: int
    side: Side
    price: int       # ticks
    remaining: int   # lots


@dataclass
class PaperStats:
    steps: int = 0
    fills: int = 0
    lots_bought: int = 0
    lots_sold: int = 0
    max_abs_pos: int = 0
    feed_errors: int = 0
    start_mid: Decimal | None = None
    last_mid: Decimal | None = None
    pnl_path: list[float] = field(default_factory=list)


class PaperGateway:
    """Gateway over a live public feed with simulated (paper) execution."""

    def __init__(self, feed: Feed, name: str = "adaptive", tick: str = "1", lot: str = "0.001",
                 interval: float = 1.0, steps: int = 0, max_errors: int = 20,
                 log=sys.stderr, record=None, clock=time.monotonic, sleep=time.sleep) -> None:
        self.feed = feed
        self.name = name
        self.tick = Decimal(str(tick))
        self.lot = Decimal(str(lot))
        self.interval = max(float(interval), feed.min_interval)
        self.max_steps = steps
        self.max_errors = max_errors
        self.log = log
        self.record = record
        self._clock, self._sleep = clock, sleep
        self._next_t: float | None = None
        self._step = 0
        self._oid = 0
        self._tid = 0
        self.orders: dict[int, _Paper] = {}
        self.position = 0          # lots
        self.cash = 0              # ticks * lots, exact
        self._pending_fills: list[Fill] = []
        self._bids: list[tuple[int, int]] = []
        self._asks: list[tuple[int, int]] = []
        self.stats = PaperStats()
        self.raw_top: tuple[Decimal | None, Decimal | None] = (None, None)  # real best bid/ask
        self.fill_log: list[Fill] = []           # every paper fill, for observers
        self.observers: list = []                # called as f(gateway) after each step
        self.finished = False

    # -- unit conversion ------------------------------------------------------
    def _ticks(self, price: Decimal, rounding) -> int:
        return int((price / self.tick).to_integral_value(rounding=rounding))

    def _lots(self, size: Decimal) -> int:
        return int((size / self.lot).to_integral_value(rounding=ROUND_FLOOR))

    def _grid(self, levels: list[Level], side: Side) -> list[tuple[int, int]]:
        """Snap real levels onto our tick grid (bids down, asks up: never better
        than the real price) and sum their sizes into lots."""
        rnd = ROUND_FLOOR if side is Side.BUY else ROUND_CEILING
        agg: dict[int, Decimal] = {}
        for p, q in levels:
            if p > 0 and q > 0:
                t = self._ticks(p, rnd)
                agg[t] = agg.get(t, Decimal(0)) + q
        out = [(t, max(1, self._lots(q))) for t, q in agg.items()]
        out.sort(key=lambda x: -x[0] if side is Side.BUY else x[0])
        return out

    # -- paper matching -------------------------------------------------------
    def _fill(self, o: _Paper, qty: int, price: int, maker: bool) -> None:
        qty = min(qty, o.remaining)
        if qty <= 0:
            return
        o.remaining -= qty
        self.position += o.side.sign * qty
        self.cash -= o.side.sign * qty * price
        self._tid += 1
        self.stats.fills += 1
        if o.side is Side.BUY:
            self.stats.lots_bought += qty
        else:
            self.stats.lots_sold += qty
        self.stats.max_abs_pos = max(self.stats.max_abs_pos, abs(self.position))
        fill = Fill(
            trade_id=self._tid, step=self._step, price=price, qty=qty,
            aggressor_side=o.side.opposite if maker else o.side,
            maker_owner=self.name if maker else "market", taker_owner="market" if maker else self.name,
            maker_order_id=o.order_id if maker else -1, taker_order_id=-1 if maker else o.order_id)
        self._pending_fills.append(fill)
        self.fill_log.append(fill)
        if o.remaining == 0:
            self.orders.pop(o.order_id, None)

    def _match_resting(self, trades: list[RawTrade], bids, asks) -> None:
        best_bid = bids[0][0] if bids else None
        best_ask = asks[0][0] if asks else None
        for o in sorted(self.orders.values(), key=lambda o: o.order_id):
            if o.side is Side.BUY:
                hit = sum((q for p, q, a in trades if a is Side.SELL and p < o.price * self.tick), Decimal(0))
                crossed = best_ask is not None and best_ask <= o.price
            else:
                hit = sum((q for p, q, a in trades if a is Side.BUY and p > o.price * self.tick), Decimal(0))
                crossed = best_bid is not None and best_bid >= o.price
            qty = o.remaining if crossed else self._lots(hit)
            self._fill(o, qty, o.price, maker=True)

    def _take(self, o: _Paper) -> None:
        """Marketable order: walk the real displayed book at its own prices."""
        levels = self._asks if o.side is Side.BUY else self._bids
        for p, q in levels:
            if o.remaining == 0 or (p > o.price if o.side is Side.BUY else p < o.price):
                break
            self._fill(o, min(q, o.remaining), p, maker=False)

    # -- Gateway protocol -----------------------------------------------------
    def recv(self) -> MarketView | None:
        view = self._recv()
        if view is None:
            self.finished = True
            for f in self.observers:
                f(self)
        return view

    def _recv(self) -> MarketView | None:
        if self.max_steps and self._step >= self.max_steps:
            return None
        errors = 0
        while True:
            now = self._clock()
            if self._next_t is not None and now < self._next_t:
                self._sleep(self._next_t - now)
            self._next_t = self._clock() + self.interval
            try:
                raw_bids, raw_asks = self.feed.book()
                trades = self.feed.trades()
                break
            except EOFError:
                return None
            except (urllib.error.URLError, OSError, ValueError, KeyError, ConnectionError) as exc:
                errors += 1
                self.stats.feed_errors += 1
                print(f"feed error ({errors}/{self.max_errors}): {exc!r}", file=self.log)
                if errors >= self.max_errors:
                    return None
        self._step += 1
        bids, asks = self._grid(raw_bids, Side.BUY), self._grid(raw_asks, Side.SELL)
        if bids and asks and bids[0][0] >= asks[0][0]:   # grid snapping can touch; keep it uncrossed
            asks = [(p, q) for p, q in asks if p > bids[0][0]]
        self._bids, self._asks = bids, asks
        self._match_resting(trades, bids, asks)

        # our resting paper orders are shown in the book, like on a real venue
        own: dict[tuple[Side, int], int] = {}
        for o in self.orders.values():
            own[(o.side, o.price)] = own.get((o.side, o.price), 0) + o.remaining
        def merged(levels, side):
            d = dict(levels)
            for (s, p), q in own.items():
                if s is side:
                    d[p] = d.get(p, 0) + q
            return sorted(d.items(), key=lambda x: -x[0] if side is Side.BUY else x[0])

        tape = [PublicTrade(self._step, self._ticks(p, ROUND_FLOOR if a is Side.SELL else ROUND_CEILING),
                            max(1, self._lots(q)), a) for p, q, a in trades]
        fills, self._pending_fills = self._pending_fills, []
        view = MarketView(
            step=self._step, bids=merged(bids, Side.BUY), asks=merged(asks, Side.SELL), tape=tape,
            my_fills=fills,
            my_open_orders={o.order_id: OpenOrderView(o.order_id, o.side, o.price, o.remaining)
                            for o in self.orders.values()},
            position=self.position, cash=self.cash, max_steps=self.max_steps)
        self.raw_top = (max(p for p, _ in raw_bids) if raw_bids else None,
                        min(p for p, _ in raw_asks) if raw_asks else None)
        if raw_bids and raw_asks:
            mid = (self.raw_top[0] + self.raw_top[1]) / 2
            self.stats.start_mid = self.stats.start_mid or mid
            self.stats.last_mid = mid
            self.stats.pnl_path.append(float(self.pnl(mid)))
        self.stats.steps = self._step
        if self.record is not None:
            from yubimm.adapters.jsonl import JsonlGateway
            self.record.write(JsonlGateway(self.name, str(self.tick)).encode_view(view) + "\n")
        return view

    def send(self, step: int, actions: list[Action]) -> None:
        for a in actions:
            if isinstance(a, CancelAll):
                self.orders.clear()
            elif isinstance(a, CancelOrder):
                self.orders.pop(a.order_id, None)
            elif isinstance(a, PlaceOrder) and a.qty > 0 and a.price > 0:
                self._oid += 1
                o = _Paper(self._oid, a.side, a.price, a.qty)
                opp = self._asks if a.side is Side.BUY else self._bids
                marketable = bool(opp) and (opp[0][0] <= a.price if a.side is Side.BUY else opp[0][0] >= a.price)
                if marketable:
                    self._take(o)
                if o.remaining and a.tif is TimeInForce.GTC:   # IOC remainder is discarded
                    self.orders[o.order_id] = o
        self._status()
        for f in self.observers:
            f(self)

    # -- reporting ------------------------------------------------------------
    def pnl(self, mid: Decimal) -> Decimal:
        """Mark-to-mid PnL in quote currency (e.g. USDT)."""
        return (Decimal(self.cash) * self.tick + Decimal(self.position) * mid) * self.lot

    def _status(self) -> None:
        s = self.stats
        if s.last_mid is None:
            return
        bid = max((o.price for o in self.orders.values() if o.side is Side.BUY), default=None)
        ask = min((o.price for o in self.orders.values() if o.side is Side.SELL), default=None)
        fmt = lambda t: f"{Decimal(t) * self.tick:.2f}" if t is not None else "   -   "  # noqa: E731
        print(f"[{time.strftime('%H:%M:%S')}] step {s.steps:5d}  mid {s.last_mid:.2f}  "
              f"my bid {fmt(bid)}  my ask {fmt(ask)}  pos {self.position * self.lot:+.4f}  "
              f"fills {s.fills:4d}  PnL {self.pnl(s.last_mid):+.2f}", file=self.log, flush=True)

    def summary(self) -> str:
        s = self.stats
        if s.last_mid is None:
            return "no market data received"
        moved = s.last_mid - (s.start_mid or s.last_mid)
        peak, dd = float("-inf"), 0.0
        for v in s.pnl_path:
            peak = max(peak, v)
            dd = max(dd, peak - v)
        return "\n".join([
            f"=== paper-trading summary ({self.feed.name} {getattr(self.feed, 'symbol', '')}) ===",
            f"steps            : {s.steps} (every {self.interval:g}s), feed errors: {s.feed_errors}",
            f"market moved     : {s.start_mid:.2f} -> {s.last_mid:.2f} ({moved:+.2f})",
            f"fills            : {s.fills}  (bought {s.lots_bought * self.lot}, sold {s.lots_sold * self.lot})",
            f"final position   : {self.position * self.lot:+} (max abs {s.max_abs_pos * self.lot})",
            f"PnL (mark-to-mid): {self.pnl(s.last_mid):+.2f}   max drawdown {dd:.2f}",
            "note: paper fills assume we are LAST in the queue at our price, but our orders",
            "      do not move the real market; real results would differ.",
        ])
