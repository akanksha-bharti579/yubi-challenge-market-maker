"""Price-time priority limit order book with self-trade prevention.

Data structures
---------------
* One ``deque`` of orders per price level (FIFO => time priority, O(1) pop-left).
* One binary heap of level prices per side (max-heap for bids via negation) with
  *lazy deletion*: an emptied level is left in the heap and discarded the next
  time it surfaces. Best-price lookup is amortised O(1), insert O(log L).
* ``level_qty`` keeps aggregated visible size per *live* level (emptied levels
  are deleted), so depth snapshots are O(live levels) instead of O(orders).
* Cancels are O(1): the order is flagged inactive and skipped when it reaches
  the front of its queue (no O(queue) ``deque.remove``).

Invariants (enforced by tests/test_book.py)
-------------------------------------------
1. The book is never crossed after an operation completes (best_bid < best_ask).
2. Fill price is always the *resting* order's price (maker price).
3. Sum of fills on an order never exceeds its original quantity (no double fill).
4. Quantity is conserved: original = filled + remaining-resting + cancelled.
5. An owner never trades with itself (self-trade prevention: cancel resting).
"""

from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Iterator

from yubimm.types import Fill, Order, Side, TimeInForce


class OrderBook:
    def __init__(self) -> None:
        self._levels: dict[Side, dict[int, deque[Order]]] = {Side.BUY: {}, Side.SELL: {}}
        self._level_qty: dict[Side, dict[int, int]] = {Side.BUY: {}, Side.SELL: {}}
        self._heaps: dict[Side, list[int]] = {Side.BUY: [], Side.SELL: []}
        self.orders: dict[int, Order] = {}
        self._by_owner: dict[str, set[int]] = {}
        self._next_trade_id = 1
        self._seq = 0

    # ------------------------------------------------------------- queries --

    def best(self, side: Side) -> int | None:
        heap = self._heaps[side]
        levels = self._level_qty[side]
        while heap:
            price = -heap[0] if side is Side.BUY else heap[0]
            if price in levels:  # live levels always have qty > 0
                return price
            heapq.heappop(heap)  # stale entry of an emptied level
        return None

    def best_bid(self) -> int | None:
        return self.best(Side.BUY)

    def best_ask(self) -> int | None:
        return self.best(Side.SELL)

    def depth(self, side: Side, n_levels: int) -> list[tuple[int, int]]:
        """Top ``n_levels`` as [(price, aggregated qty)], best first."""
        lq = self._level_qty[side]
        prices = (heapq.nlargest if side is Side.BUY else heapq.nsmallest)(n_levels, lq)
        return [(p, lq[p]) for p in prices]

    def open_orders(self, owner: str) -> Iterator[Order]:
        for oid in self._by_owner.get(owner, ()):
            yield self.orders[oid]

    # ----------------------------------------------------------- mutations --

    def submit(self, order_id: int, owner: str, side: Side, price: int, qty: int,
               tif: TimeInForce, step: int) -> tuple[list[Fill], Order]:
        """Match an incoming order, then rest any remainder if GTC.

        Returns the fills generated and the order object (remaining may be 0).
        """
        if qty <= 0:
            raise ValueError("qty must be positive")
        if not isinstance(price, int):
            raise TypeError("price must be integer ticks")
        self._seq += 1
        order = Order(order_id, owner, side, price, qty, qty, self._seq, tif)
        fills = self._match(order, step)
        if order.remaining > 0 and tif is TimeInForce.GTC:
            self._rest(order)
        else:
            order.active = False
        return fills, order

    def cancel(self, order_id: int) -> bool:
        order = self.orders.get(order_id)
        if order is None or not order.active:
            return False
        self._deactivate(order)
        return True

    def cancel_owner(self, owner: str) -> int:
        ids = list(self._by_owner.get(owner, ()))
        for oid in ids:
            self.cancel(oid)
        return len(ids)

    # ------------------------------------------------------------ internals --

    def _rest(self, order: Order) -> None:
        side, price = order.side, order.price
        level = self._levels[side].get(price)
        if level is None:
            level = deque()
            self._levels[side][price] = level
            self._level_qty[side][price] = 0
            heapq.heappush(self._heaps[side], -price if side is Side.BUY else price)
        level.append(order)
        self._level_qty[side][price] += order.remaining
        self.orders[order.order_id] = order
        self._by_owner.setdefault(order.owner, set()).add(order.order_id)

    def _reduce_level(self, side: Side, price: int, qty: int) -> None:
        """Remove ``qty`` from a level's aggregate; drop the level when empty so
        ``depth``/``best`` only ever see live levels (dicts stay O(live levels))."""
        lq = self._level_qty[side]
        lq[price] -= qty
        if lq[price] == 0:
            del lq[price]
            del self._levels[side][price]

    def _deactivate(self, order: Order) -> None:
        """Cancel a resting order in O(1): it is flagged inactive and left in its
        level's deque (lazy deletion); matching discards it when it reaches the
        front. Aggregates are updated immediately, so snapshots are exact."""
        order.active = False
        self._reduce_level(order.side, order.price, order.remaining)
        self._by_owner.get(order.owner, set()).discard(order.order_id)
        self.orders.pop(order.order_id, None)

    def _crosses(self, incoming: Order, resting_price: int) -> bool:
        if incoming.side is Side.BUY:
            return incoming.price >= resting_price
        return incoming.price <= resting_price

    def _match(self, incoming: Order, step: int) -> list[Fill]:
        fills: list[Fill] = []
        contra = incoming.side.opposite
        while incoming.remaining > 0:
            best = self.best(contra)
            if best is None or not self._crosses(incoming, best):
                break
            level = self._levels[contra][best]
            resting = level[0]
            if not resting.active:  # lazily-cancelled order: discard
                level.popleft()
                continue
            if resting.owner == incoming.owner:
                # Self-trade prevention, "cancel resting" policy: the stale
                # resting order is removed and matching continues.
                level.popleft()
                self._deactivate(resting)
                continue
            qty = min(incoming.remaining, resting.remaining)
            incoming.remaining -= qty
            resting.remaining -= qty
            if resting.remaining == 0:
                level.popleft()
                resting.active = False
                self._by_owner.get(resting.owner, set()).discard(resting.order_id)
                self.orders.pop(resting.order_id, None)
            self._reduce_level(contra, best, qty)
            fills.append(Fill(
                trade_id=self._next_trade_id, step=step, price=resting.price, qty=qty,
                aggressor_side=incoming.side, maker_owner=resting.owner,
                taker_owner=incoming.owner, maker_order_id=resting.order_id,
                taker_order_id=incoming.order_id,
            ))
            self._next_trade_id += 1
        return fills
