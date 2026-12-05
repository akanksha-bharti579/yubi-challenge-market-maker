"""Exchange: order-id assignment, exact accounting, public tape, per-owner views.

Accounting is integer-exact: ``cash`` is in tick-lots, ``position`` in lots.
For every fill, buyer.position += q, buyer.cash -= p*q, and the mirror for the
seller, so sum(position) == 0 and sum(cash) == 0 across all accounts at all
times (conservation invariant, checked in tests/test_exchange.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from yubimm.engine.book import OrderBook
from yubimm.types import (
    Action, CancelAll, CancelOrder, Fill, MarketView, OpenOrderView, PlaceOrder,
    PublicTrade, Side,
)


@dataclass(slots=True)
class Account:
    position: int = 0
    cash: int = 0
    volume: int = 0
    n_fills: int = 0
    rejects: int = 0


@dataclass(slots=True)
class _OwnerState:
    account: Account = field(default_factory=Account)
    pending_fills: list[Fill] = field(default_factory=list)
    tape_cursor: int = 0


class Exchange:
    MAX_ORDER_QTY = 10_000

    def __init__(self, depth_levels: int = 5) -> None:
        self.book = OrderBook()
        self.depth_levels = depth_levels
        self.step = 0
        self.tape: list[PublicTrade] = []
        self.fill_log: list[Fill] = []
        self._owners: dict[str, _OwnerState] = {}
        self._next_order_id = 1

    # ------------------------------------------------------------- accounts --

    def register(self, owner: str) -> None:
        self._owners.setdefault(owner, _OwnerState())

    def account(self, owner: str) -> Account:
        return self._owners[owner].account

    def owners(self) -> list[str]:
        return list(self._owners)

    # ---------------------------------------------------------------- views --

    def view_for(self, owner: str, max_steps: int = 0) -> MarketView:
        st = self._owners[owner]
        tape = self.tape[st.tape_cursor:]
        st.tape_cursor = len(self.tape)
        fills, st.pending_fills = st.pending_fills, []
        open_orders = {
            o.order_id: OpenOrderView(o.order_id, o.side, o.price, o.remaining)
            for o in self.book.open_orders(owner)
        }
        return MarketView(
            step=self.step,
            bids=self.book.depth(Side.BUY, self.depth_levels),
            asks=self.book.depth(Side.SELL, self.depth_levels),
            tape=tape,
            my_fills=fills,
            my_open_orders=open_orders,
            position=st.account.position,
            cash=st.account.cash,
            max_steps=max_steps,
        )

    # -------------------------------------------------------------- actions --

    def apply(self, owner: str, actions: list[Action]) -> list[Fill]:
        """Apply a participant's actions atomically, in order. Invalid actions
        are rejected (counted) rather than raising, like a real venue would."""
        st = self._owners[owner]
        all_fills: list[Fill] = []
        for act in actions:
            if isinstance(act, CancelAll):
                self.book.cancel_owner(owner)
            elif isinstance(act, CancelOrder):
                order = self.book.orders.get(act.order_id)
                if order is None or order.owner != owner:
                    st.account.rejects += 1  # unknown / not yours / already done
                    continue
                self.book.cancel(act.order_id)
            elif isinstance(act, PlaceOrder):
                if (not isinstance(act.price, int) or isinstance(act.price, bool)
                        or not isinstance(act.qty, int) or act.qty <= 0
                        or act.qty > self.MAX_ORDER_QTY or act.price <= 0):
                    st.account.rejects += 1
                    continue
                oid = self._next_order_id
                self._next_order_id += 1
                fills, _ = self.book.submit(oid, owner, act.side, act.price, act.qty,
                                            act.tif, self.step)
                for f in fills:
                    self._settle(f)
                all_fills.extend(fills)
            else:
                st.account.rejects += 1
        return all_fills

    def _settle(self, f: Fill) -> None:
        notional = f.price * f.qty
        if f.aggressor_side is Side.BUY:
            buyer, seller = f.taker_owner, f.maker_owner
        else:
            buyer, seller = f.maker_owner, f.taker_owner
        b, s = self._owners[buyer].account, self._owners[seller].account
        b.position += f.qty
        b.cash -= notional
        s.position -= f.qty
        s.cash += notional
        for acc in (b, s):
            acc.volume += f.qty
            acc.n_fills += 1
        self._owners[f.maker_owner].pending_fills.append(f)
        self._owners[f.taker_owner].pending_fills.append(f)
        self.fill_log.append(f)
        self.tape.append(PublicTrade(f.step, f.price, f.qty, f.aggressor_side))
