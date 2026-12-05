"""Core value types shared by the engine, the simulator and the agents.

Conventions
-----------
* price: ``int`` ticks (e.g. 1 tick = INR 0.01). Never a float on the exchange path.
* qty:   ``int`` lots, always > 0 for orders and fills.
* cash:  ``int`` tick-lots (price * qty), so PnL is exact integer arithmetic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> "Side":
        return Side.SELL if self is Side.BUY else Side.BUY


class TimeInForce(str, Enum):
    GTC = "GTC"  # rests on the book until filled or cancelled
    IOC = "IOC"  # immediate-or-cancel: any unfilled remainder is discarded


# ---------------------------------------------------------------- actions ---


@dataclass(frozen=True, slots=True)
class PlaceOrder:
    side: Side
    price: int
    qty: int
    tif: TimeInForce = TimeInForce.GTC


@dataclass(frozen=True, slots=True)
class CancelOrder:
    order_id: int


@dataclass(frozen=True, slots=True)
class CancelAll:
    pass


Action = PlaceOrder | CancelOrder | CancelAll


# ------------------------------------------------------------ engine data ---


@dataclass(slots=True)
class Order:
    order_id: int
    owner: str
    side: Side
    price: int
    qty: int
    remaining: int
    seq: int  # arrival sequence number: time priority within a price level
    tif: TimeInForce = TimeInForce.GTC
    active: bool = True


@dataclass(frozen=True, slots=True)
class Fill:
    trade_id: int
    step: int
    price: int
    qty: int
    aggressor_side: Side
    maker_owner: str
    taker_owner: str
    maker_order_id: int
    taker_order_id: int

    def side_for(self, owner: str) -> Side | None:
        """The side ``owner`` traded on in this fill (None if not a party)."""
        if owner == self.taker_owner:
            return self.aggressor_side
        if owner == self.maker_owner:
            return self.aggressor_side.opposite
        return None


@dataclass(frozen=True, slots=True)
class PublicTrade:
    """What the public tape shows: no counterparty identities."""

    step: int
    price: int
    qty: int
    aggressor_side: Side


@dataclass(frozen=True, slots=True)
class OpenOrderView:
    order_id: int
    side: Side
    price: int
    remaining: int


@dataclass(slots=True)
class MarketView:
    """Everything a participant is allowed to observe at the start of its turn."""

    step: int
    bids: list[tuple[int, int]]  # [(price, qty)] best first, aggregated across owners
    asks: list[tuple[int, int]]
    tape: list[PublicTrade]  # public trades since this participant's last turn
    my_fills: list[Fill]  # own fills since last turn
    my_open_orders: dict[int, OpenOrderView]
    position: int
    cash: int
    max_steps: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def best_bid(self) -> int | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> int | None:
        return self.asks[0][0] if self.asks else None
