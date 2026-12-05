"""Helpers shared by all market-making strategies."""

from __future__ import annotations

from typing import Protocol

from yubimm.types import Action, CancelOrder, MarketView, PlaceOrder, Side, TimeInForce


class Participant(Protocol):
    name: str

    def on_step(self, view: MarketView) -> list[Action]: ...


def external_book(view: MarketView) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """The visible book with our own resting size removed.

    Using our own quotes to estimate fair value is circular (we would chase our
    own prices), so every fair-value calculation works on the external book.
    """
    own: dict[tuple[Side, int], int] = {}
    for o in view.my_open_orders.values():
        own[(o.side, o.price)] = own.get((o.side, o.price), 0) + o.remaining
    bids = [(p, q - own.get((Side.BUY, p), 0)) for p, q in view.bids]
    asks = [(p, q - own.get((Side.SELL, p), 0)) for p, q in view.asks]
    return [x for x in bids if x[1] > 0], [x for x in asks if x[1] > 0]


def microprice(bids: list[tuple[int, int]], asks: list[tuple[int, int]],
               clip: float = 0.3) -> float | None:
    """Size-weighted mid, with the imbalance weight clipped to [0.5-clip, 0.5+clip].

    The clip is a spoofing defence: a fake wall on one side can move our fair
    value by at most ``clip`` of the spread, instead of all the way to the
    opposite touch.
    """
    if not bids or not asks:
        return None
    (bp, bq), (ap, aq) = bids[0], asks[0]
    w = bq / (bq + aq)
    w = max(0.5 - clip, min(0.5 + clip, w))
    return w * ap + (1.0 - w) * bp


def reconcile(view: MarketView, side: Side, price: int | None, qty: int) -> list[Action]:
    """Minimal action diff to have exactly one order at (price, ~qty) on ``side``.

    An existing order already at the desired price is kept, preserving its
    queue position (time priority is valuable: it is the difference between
    being filled by uninformed flow first or last).
    """
    mine = [o for o in view.my_open_orders.values() if o.side is side]
    actions: list[Action] = []
    if price is None or qty <= 0:
        return [CancelOrder(o.order_id) for o in mine]
    keep = None
    for o in mine:
        if keep is None and o.price == price and o.remaining * 2 >= qty:
            keep = o
        else:
            actions.append(CancelOrder(o.order_id))
    if keep is None:
        actions.append(PlaceOrder(side, price, qty, TimeInForce.GTC))
    return actions
