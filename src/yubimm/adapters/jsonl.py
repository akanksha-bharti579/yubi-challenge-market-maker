"""Line-delimited JSON gateway (stdin -> agent -> stdout).

A language-neutral lock-step protocol any tournament harness can drive with a
subprocess pipe. Prices on the wire are decimals in currency units; they are
converted to integer ticks at the boundary (``tick_size``), so the agent's
arithmetic stays exact.

Input, one object per line:
  {"step": 12,
   "bids": [[100.05, 30], ...], "asks": [[100.09, 10], ...],      # best first
   "trades": [{"price": 100.07, "qty": 3, "aggressor": "BUY"}],    # public tape since last msg
   "fills":  [{"order_id": 7, "price": 100.05, "qty": 2, "side": "BUY", "liquidity": "MAKER"}],
   "open_orders": [{"order_id": 9, "side": "SELL", "price": 100.10, "remaining": 5}],
   "position": 4, "cash": -400.2}
Output, exactly one line per input line (even for a malformed one):
  {"step": 12, "actions": [{"type": "place", "side": "BUY", "price": 100.04, "qty": 5, "tif": "GTC"},
                           {"type": "cancel", "order_id": 9}, {"type": "cancel_all"}]}
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal
from typing import IO

from yubimm.types import (
    Action, CancelAll, CancelOrder, Fill, MarketView, OpenOrderView, PlaceOrder, PublicTrade,
    Side, TimeInForce,
)


class ProtocolError(ValueError):
    pass


class JsonlGateway:
    def __init__(self, name: str = "adaptive", tick_size: str | float = "0.01",
                 inp: IO[str] | None = None, out: IO[str] | None = None) -> None:
        self.name = name
        self.tick = Decimal(str(tick_size))
        self.inp = inp or sys.stdin
        self.out = out or sys.stdout
        self.errors = 0
        self._last_step = -1

    # -- conversions (Decimal avoids 0.1+0.2 style float artefacts) --------
    def to_ticks(self, price) -> int:
        q = Decimal(str(price)) / self.tick
        ticks = int(q.to_integral_value())
        if ticks <= 0:
            raise ProtocolError(f"non-positive price {price}")
        return ticks

    def from_ticks(self, ticks: int) -> float:
        return float(Decimal(ticks) * self.tick)

    def decode(self, line: str) -> MarketView:
        try:
            m = json.loads(line)
            step = int(m["step"])
            bids = [(self.to_ticks(p), int(q)) for p, q in m.get("bids", [])]
            asks = [(self.to_ticks(p), int(q)) for p, q in m.get("asks", [])]
            tape = [PublicTrade(step, self.to_ticks(t["price"]), int(t["qty"]), Side(t["aggressor"]))
                    for t in m.get("trades", [])]
            fills = []
            for i, f in enumerate(m.get("fills", [])):
                side = Side(f["side"])
                maker = f.get("liquidity", "MAKER") == "MAKER"
                fills.append(Fill(
                    trade_id=-(i + 1), step=step, price=self.to_ticks(f["price"]), qty=int(f["qty"]),
                    aggressor_side=side.opposite if maker else side,
                    maker_owner=self.name if maker else "venue",
                    taker_owner="venue" if maker else self.name,
                    maker_order_id=int(f.get("order_id", -1)) if maker else -1,
                    taker_order_id=-1 if maker else int(f.get("order_id", -1)),
                ))
            oo = {}
            for o in m.get("open_orders", []):
                oid = int(o["order_id"])
                oo[oid] = OpenOrderView(oid, Side(o["side"]), self.to_ticks(o["price"]), int(o["remaining"]))
            cash_ticks = int((Decimal(str(m.get("cash", 0))) / self.tick).to_integral_value())
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ProtocolError(str(exc)) from exc
        if any(q <= 0 for _, q in bids + asks):
            raise ProtocolError("non-positive book quantity")
        return MarketView(step=step, bids=bids, asks=asks, tape=tape, my_fills=fills,
                          my_open_orders=oo, position=int(m.get("position", 0)), cash=cash_ticks)

    def encode(self, step: int, actions: list[Action]) -> str:
        out = []
        for a in actions:
            if isinstance(a, PlaceOrder):
                out.append({"type": "place", "side": a.side.value, "price": self.from_ticks(a.price),
                            "qty": a.qty, "tif": a.tif.value})
            elif isinstance(a, CancelOrder):
                out.append({"type": "cancel", "order_id": a.order_id})
            elif isinstance(a, CancelAll):
                out.append({"type": "cancel_all"})
        return json.dumps({"step": step, "actions": out}, separators=(",", ":"))

    def encode_view(self, view: MarketView) -> str:
        """Inverse of ``decode``: used to record sessions / build test fixtures."""
        px = self.from_ticks
        return json.dumps({
            "step": view.step,
            "bids": [[px(p), q] for p, q in view.bids],
            "asks": [[px(p), q] for p, q in view.asks],
            "trades": [{"price": px(t.price), "qty": t.qty, "aggressor": t.aggressor_side.value} for t in view.tape],
            "fills": [{"order_id": f.maker_order_id if f.maker_owner == self.name else f.taker_order_id,
                       "price": px(f.price), "qty": f.qty, "side": f.side_for(self.name).value,
                       "liquidity": "MAKER" if f.maker_owner == self.name else "TAKER"}
                      for f in view.my_fills if f.side_for(self.name) is not None],
            "open_orders": [{"order_id": o.order_id, "side": o.side.value, "price": px(o.price),
                             "remaining": o.remaining} for o in view.my_open_orders.values()],
            "position": view.position,
            "cash": float(Decimal(view.cash) * self.tick),
        }, separators=(",", ":"))

    # -- Gateway protocol ----------------------------------------------------
    def recv(self) -> MarketView | None:
        for line in self.inp:
            line = line.strip()
            if not line:
                continue
            try:
                view = self.decode(line)
            except ProtocolError as exc:
                self.errors += 1
                print(f"protocol error: {exc}", file=sys.stderr)
                # keep lock-step: answer a bad line with "no actions"
                self.out.write(json.dumps({"step": self._last_step + 1, "actions": [],
                                           "error": "malformed input"}) + "\n")
                self.out.flush()
                continue
            self._last_step = view.step
            return view
        return None

    def send(self, step: int, actions: list[Action]) -> None:
        self.out.write(self.encode(step, actions) + "\n")
        self.out.flush()


__all__ = ["JsonlGateway", "ProtocolError", "TimeInForce"]
