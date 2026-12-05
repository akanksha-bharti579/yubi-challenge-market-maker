"""Schema-tolerant SDK for an *unknown* tournament harness.

The tournament API is not published, so this module makes the fewest possible
assumptions about it:

    from yubimm.api import MarketMakerBot
    bot = MarketMakerBot(max_position=50)            # tick size auto-detected
    orders = bot.on_update(snapshot_dict)            # call once per market update
    # orders: [{"type": "place", "side": "BUY", "price": 100.04, "qty": 5, "quantity": 5,
    #           "tif": "GTC", "client_order_id": "ymm-17"}, {"type": "cancel", "order_id": 9}, ...]

``snapshot_dict`` may use any of the common shapes (see ``normalize``):
  * book as ``bids/asks``, ``buy_orders/sell_orders``, ``bid_levels/ask_levels``,
    ``buys/sells``, optionally nested under ``book``/``order_book``/``orderbook``/``depth``;
    levels as ``[[price, qty], ...]``, ``[{"price":..,"qty"|"quantity"|"size"|"volume"|"amount":..}]``
    or ``{price: qty}`` (negative sell quantities are accepted);
  * or top of book only: ``best_bid``/``bid`` + ``bid_size``/``bid_qty`` (same for ask);
  * public trades under ``trades``/``market_trades``/``tape`` with an aggressor
    field (``side``/``aggressor``/``taker_side``); without one, the aggressor is
    inferred with the Lee-Ready quote rule (above mid = buy, below = sell);
  * own fills under ``fills``/``own_trades``/``my_trades``/``executions``;
  * position under ``position``/``inventory``/``pos`` (a ``{symbol: n}`` dict works with ``symbol=``);
  * open orders under ``open_orders``/``orders``/``working_orders``. If the venue
    does not report them, the bot tracks its own orders (``orders_persist=True``)
    or assumes they expire every update (``orders_persist=False``).

Stateless harnesses (that rebuild the trader every call) can carry state as a
string: ``s = bot.dumps()`` ... ``bot = MarketMakerBot.loads(s)``.
"""

from __future__ import annotations

import base64
import io
import math
import pickle
import zlib
from dataclasses import replace
from decimal import Decimal
from typing import Any

from yubimm.strategy.agent import AdaptiveMarketMaker, AgentConfig
from yubimm.types import (
    Action, CancelAll, CancelOrder, Fill, MarketView, OpenOrderView, PlaceOrder, PublicTrade, Side,
)

_QTY_KEYS = ("qty", "quantity", "size", "volume", "amount", "q")
_BOOK_NEST = ("book", "order_book", "orderbook", "order_depths", "depth", "market", "lob")
_BID_KEYS = ("bids", "buy_orders", "bid_levels", "buys", "bid_book")
_ASK_KEYS = ("asks", "sell_orders", "ask_levels", "sells", "ask_book", "offers")


def _get(d: dict, keys, default=None):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _side(x: Any) -> Side | None:
    if x is None:
        return None
    s = str(x).strip().upper()
    if s in ("BUY", "B", "BID", "LONG", "1", "+1"):
        return Side.BUY
    if s in ("SELL", "S", "ASK", "OFFER", "SHORT", "-1"):
        return Side.SELL
    return None


def _levels(raw: Any) -> list[tuple[Decimal, int]]:
    out: list[tuple[Decimal, int]] = []
    if raw is None:
        return out
    if isinstance(raw, dict):
        items = list(raw.items())
    else:
        items = []
        for lv in raw:
            if isinstance(lv, dict):
                items.append((_get(lv, ("price", "px", "p")), _get(lv, _QTY_KEYS, 0)))
            else:
                items.append((lv[0], lv[1]))
    for p, q in items:
        if p is None:
            continue
        q = abs(int(float(q)))
        if q > 0:
            out.append((Decimal(str(p)), q))
    return out


class MarketMakerBot:
    def __init__(self, name: str = "yubimm", tick_size: str | float | None = None,
                 max_position: int = 50, quote_size: int = 5, symbol: str | None = None,
                 orders_persist: bool = True, tick_warmup: int = 20,
                 config: AgentConfig | None = None) -> None:
        cfg = config or AgentConfig()
        cfg = replace(cfg, quote_size=quote_size,
                      risk=replace(cfg.risk, max_position=max_position,
                                   max_order_qty=max(quote_size, cfg.risk.max_order_qty)))
        self.agent = AdaptiveMarketMaker(name, cfg)
        self.name = name
        self.symbol = symbol
        self.orders_persist = orders_persist
        self.tick: Decimal | None = Decimal(str(tick_size)) if tick_size else None
        self._tick_warmup = tick_warmup
        self._grid_gcd = 0  # gcd of all prices seen, in units of 1e-8, for tick detection
        self._seen = 0
        self._step = 0
        self._cash_ticks = 0
        self._position = 0
        self._own: dict[str, OpenOrderView] = {}   # self-tracked open orders (client ids)
        self._id_to_cid: dict[int, str] = {}       # internal int id <-> venue/client id
        self._cid_to_id: dict[str, int] = {}
        self._next_id = 1

    # --------------------------------------------------------- tick size --

    def _observe_prices(self, prices: list[Decimal]) -> None:
        """Tick = gcd of every price seen during warm-up. Conservative by
        construction: any gcd is a multiple of the true tick, so quotes are
        always on the venue's grid (at worst on a coarser sub-grid of it)."""
        for p in prices:
            self._grid_gcd = math.gcd(self._grid_gcd, int(p * (10 ** 8)))
        self._seen += 1
        if self._seen >= self._tick_warmup and self._grid_gcd > 0:
            self.tick = Decimal(self._grid_gcd) / Decimal(10 ** 8)

    def _ticks(self, p: Decimal) -> int:
        return int((p / self.tick).to_integral_value())

    def _px(self, ticks: int) -> float:
        return float(Decimal(ticks) * self.tick)

    # --------------------------------------------------------- normalise --

    def normalize(self, snap: dict) -> tuple[list, list, list, list, int | None, dict | None]:
        book = snap
        for k in _BOOK_NEST:
            if isinstance(snap.get(k), dict):
                book = snap[k]
                break
        if self.symbol is not None and isinstance(book.get(self.symbol), dict):
            book = book[self.symbol]
        bids = _levels(_get(book, _BID_KEYS))
        asks = _levels(_get(book, _ASK_KEYS))
        if not bids and _get(book, ("best_bid", "bid")) is not None:
            bids = _levels([[_get(book, ("best_bid", "bid")), _get(book, ("bid_size", "bid_qty", "bid_volume"), 1)]])
        if not asks and _get(book, ("best_ask", "ask", "offer")) is not None:
            asks = _levels([[_get(book, ("best_ask", "ask", "offer")), _get(book, ("ask_size", "ask_qty", "ask_volume"), 1)]])
        bids.sort(key=lambda x: -x[0])
        asks.sort(key=lambda x: x[0])

        trades = []
        for t in _get(snap, ("trades", "market_trades", "tape", "public_trades"), []) or []:
            side = _side(_get(t, ("aggressor", "side", "taker_side", "aggressor_side")))
            price = Decimal(str(_get(t, ("price", "px", "p"))))
            if side is None:
                # Aggressor not reported: Lee-Ready quote rule. A print above
                # the mid was buyer-initiated, below it seller-initiated; at the
                # mid it is ambiguous and is dropped from the flow signal.
                if bids and asks:
                    mid = (bids[0][0] + asks[0][0]) / 2
                    side = Side.BUY if price > mid else Side.SELL if price < mid else None
                if side is None:
                    continue
            trades.append((price, abs(int(float(_get(t, _QTY_KEYS, 0)))), side))

        fills = []
        for f in _get(snap, ("fills", "own_trades", "my_trades", "executions"), []) or []:
            side = _side(_get(f, ("side", "our_side")))
            if side is None:
                if str(f.get("buyer")) == self.name:
                    side = Side.BUY
                elif str(f.get("seller")) == self.name:
                    side = Side.SELL
            if side is None:
                continue
            liq = str(_get(f, ("liquidity", "role"), "MAKER")).upper()
            fills.append((Decimal(str(_get(f, ("price", "px", "p")))), abs(int(float(_get(f, _QTY_KEYS, 0)))),
                          side, liq != "TAKER", _get(f, ("order_id", "client_order_id", "id"))))

        pos = _get(snap, ("position", "inventory", "pos"))
        if isinstance(pos, dict):
            pos = pos.get(self.symbol, 0) if self.symbol else (next(iter(pos.values())) if pos else 0)
        oo = _get(snap, ("open_orders", "working_orders", "orders"))
        return bids, asks, trades, fills, (int(pos) if pos is not None else None), oo

    # ------------------------------------------------------------- update --

    def on_update(self, snap: dict) -> list[dict]:
        bids, asks, trades, fills, pos, oo = self.normalize(snap)
        if self.tick is None:
            self._observe_prices([p for p, _ in bids + asks] + [t[0] for t in trades])
            if self.tick is None:
                return []  # still learning the price grid: never quote off-grid
        step = int(_get(snap, ("step", "timestamp", "t", "time", "iteration"), self._step))
        self._step = step + 1

        my_fills: list[Fill] = []
        for i, (p, q, side, maker, oid) in enumerate(fills):
            tp = self._ticks(p)
            self._cash_ticks += -side.sign * tp * q
            self._position += side.sign * q
            cid = str(oid) if oid is not None else None
            if cid in self._own:
                o = self._own[cid]
                left = o.remaining - q
                if left > 0:
                    self._own[cid] = OpenOrderView(o.order_id, o.side, o.price, left)
                else:
                    self._own.pop(cid)
                    self._forget(cid)
            my_fills.append(Fill(-(i + 1), step, tp, q, side.opposite if maker else side,
                                 self.name if maker else "venue", "venue" if maker else self.name, -1, -1))
        if pos is not None:
            self._position = pos  # venue is the source of truth when it reports

        if oo is not None:
            self._own.clear()  # venue reports its orders: it is the source of truth
            open_orders = {}
            for o in oo:
                side = _side(_get(o, ("side",)))
                if side is None:
                    continue
                oid_raw = _get(o, ("order_id", "id", "client_order_id"))
                oid = self._intern(str(oid_raw))
                open_orders[oid] = OpenOrderView(oid, side, self._ticks(Decimal(str(_get(o, ("price", "px"))))),
                                                 abs(int(float(_get(o, ("remaining", "leaves_qty") + _QTY_KEYS, 0)))))
        elif self.orders_persist:
            open_orders = {self._intern(cid): v for cid, v in self._own.items()}
        else:
            open_orders = {}
            self._own.clear()

        view = MarketView(
            step=step,
            bids=[(self._ticks(p), q) for p, q in bids],
            asks=[(self._ticks(p), q) for p, q in asks],
            tape=[PublicTrade(step, self._ticks(p), q, s) for p, q, s in trades],
            my_fills=my_fills, my_open_orders=open_orders,
            position=self._position, cash=self._cash_ticks,
        )
        return self._encode(self.agent.on_step(view))

    def _intern(self, cid: str) -> int:
        k = self._cid_to_id.get(cid)
        if k is None:
            k = self._next_id
            self._next_id += 1
            self._id_to_cid[k] = cid
            self._cid_to_id[cid] = k
        return k

    def _forget(self, cid: str) -> None:
        k = self._cid_to_id.pop(cid, None)
        if k is not None:
            self._id_to_cid.pop(k, None)

    def _encode(self, actions: list[Action]) -> list[dict]:
        out: list[dict] = []
        for a in actions:
            if isinstance(a, PlaceOrder):
                k = self._next_id
                self._next_id += 1
                cid = f"ymm-{k}"
                if a.tif.value == "GTC":
                    self._id_to_cid[k] = cid
                    self._cid_to_id[cid] = k
                    self._own[cid] = OpenOrderView(k, a.side, a.price, a.qty)
                out.append({"type": "place", "side": a.side.value, "price": self._px(a.price),
                            "qty": a.qty, "quantity": a.qty, "tif": a.tif.value, "client_order_id": cid})
            elif isinstance(a, CancelOrder):
                cid = self._id_to_cid.get(a.order_id, str(a.order_id))
                self._own.pop(cid, None)
                self._forget(cid)
                out.append({"type": "cancel", "order_id": cid})
            elif isinstance(a, CancelAll):
                for cid in list(self._own):
                    self._forget(cid)
                self._own.clear()
                out.append({"type": "cancel_all"})
        return out

    # -------------------------------------------------------------- state --

    def dumps(self) -> str:
        return base64.b64encode(zlib.compress(pickle.dumps(self, protocol=4))).decode("ascii")

    @staticmethod
    def loads(s: str) -> "MarketMakerBot":
        # The state string round-trips through the harness, so it is treated as
        # untrusted: a restricted unpickler only instantiates this package's own
        # classes plus a few inert containers (no os, subprocess or eval-style
        # callables), so a crafted string cannot execute code the way plain pickle can.
        raw = zlib.decompress(base64.b64decode(s, validate=True))
        obj = _SafeUnpickler(io.BytesIO(raw)).load()
        if not isinstance(obj, MarketMakerBot):
            raise TypeError("state string does not contain a MarketMakerBot")
        return obj


class _SafeUnpickler(pickle.Unpickler):
    _ALLOWED = {
        "builtins": {"set", "frozenset", "list", "dict", "tuple", "int", "float", "str", "bool"},
        "collections": {"deque", "OrderedDict"},
        "decimal": {"Decimal"},
        "copyreg": {"__newobj__", "_reconstructor"},
    }

    def find_class(self, module: str, name: str):
        if module == "yubimm" or module.startswith("yubimm."):
            return super().find_class(module, name)
        if name in self._ALLOWED.get(module, ()):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"forbidden type in state: {module}.{name}")


def decide(snapshot: dict, state: str | None = None, **kwargs) -> tuple[list[dict], str]:
    """Stateless entry point: ``orders, state = decide(snapshot, state)``."""
    bot = MarketMakerBot.loads(state) if state else MarketMakerBot(**kwargs)
    orders = bot.on_update(snapshot)
    return orders, bot.dumps()
