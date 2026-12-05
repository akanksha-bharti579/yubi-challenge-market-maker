"""Matching-engine correctness: priority rules, STP, and fuzzed structural invariants."""

from collections import defaultdict

from hypothesis import given, settings
from hypothesis import strategies as st

from yubimm.engine.book import OrderBook
from yubimm.types import Side, TimeInForce

GTC, IOC = TimeInForce.GTC, TimeInForce.IOC


def test_price_time_priority_and_maker_price():
    b = OrderBook()
    b.submit(1, "a", Side.BUY, 100, 5, GTC, 0)
    b.submit(2, "b", Side.BUY, 100, 5, GTC, 0)   # same price, later
    b.submit(3, "c", Side.BUY, 101, 5, GTC, 0)   # better price
    fills, _ = b.submit(4, "x", Side.SELL, 99, 12, IOC, 0)
    assert [(f.maker_order_id, f.qty, f.price) for f in fills] == [(3, 5, 101), (1, 5, 100), (2, 2, 100)]
    assert b.depth(Side.BUY, 5) == [(100, 3)]


def test_partial_fill_rests_remainder_ioc_discards():
    b = OrderBook()
    b.submit(1, "a", Side.SELL, 105, 4, GTC, 0)
    fills, o = b.submit(2, "b", Side.BUY, 105, 10, GTC, 0)
    assert sum(f.qty for f in fills) == 4 and o.remaining == 6 and o.active
    assert b.best_bid() == 105 and b.best_ask() is None
    fills, o = b.submit(3, "c", Side.SELL, 105, 10, IOC, 0)
    assert sum(f.qty for f in fills) == 6 and o.remaining == 4 and not o.active
    assert b.best_bid() is None and b.best_ask() is None  # IOC remainder never rests


def test_cancel_is_idempotent_and_cancelled_never_fills():
    b = OrderBook()
    b.submit(1, "a", Side.SELL, 100, 5, GTC, 0)
    b.submit(2, "b", Side.SELL, 100, 5, GTC, 0)
    assert b.cancel(1) is True
    assert b.cancel(1) is False
    fills, _ = b.submit(3, "c", Side.BUY, 100, 10, IOC, 0)
    assert [f.maker_order_id for f in fills] == [2]


def test_self_trade_prevention_cancels_resting():
    b = OrderBook()
    b.submit(1, "mm", Side.BUY, 100, 5, GTC, 0)
    b.submit(2, "other", Side.BUY, 99, 5, GTC, 0)
    fills, _ = b.submit(3, "mm", Side.SELL, 99, 5, IOC, 0)
    assert all(f.maker_owner != f.taker_owner for f in fills)
    assert [f.maker_order_id for f in fills] == [2]   # own bid skipped & cancelled
    assert 1 not in b.orders


ops = st.lists(st.tuples(
    st.sampled_from(["place", "place", "place", "cancel"]),
    st.sampled_from(["a", "b", "c"]),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.integers(95, 105),
    st.integers(1, 20),
    st.sampled_from([GTC, GTC, IOC]),
    st.integers(0, 10_000),
), min_size=1, max_size=150)


@settings(max_examples=300, deadline=None)
@given(ops)
def test_fuzzed_book_invariants(seq):
    b = OrderBook()
    placed: dict[int, int] = {}
    prices: dict[int, int] = {}
    filled: dict[int, int] = defaultdict(int)
    cancelled: set[int] = set()
    trade_ids: set[int] = set()
    oid = 0
    for kind, owner, side, price, qty, tif, pick in seq:
        if kind == "cancel":
            live = list(b.orders)
            if live:
                victim = live[pick % len(live)]
                if b.cancel(victim):
                    cancelled.add(victim)
            continue
        oid += 1
        placed[oid], prices[oid] = qty, price
        fills, _ = b.submit(oid, owner, side, price, qty, tif, 0)
        for f in fills:
            assert f.trade_id not in trade_ids          # unique trades
            trade_ids.add(f.trade_id)
            assert f.maker_owner != f.taker_owner       # I5: no self-trade
            assert f.price == prices[f.maker_order_id]  # I2: maker's price
            # taker never pays through its own limit
            assert (f.price <= price) if side is Side.BUY else (f.price >= price)
            filled[f.maker_order_id] += f.qty
            filled[f.taker_order_id] += f.qty
        # I1: never crossed
        bb, ba = b.best_bid(), b.best_ask()
        assert bb is None or ba is None or bb < ba
        # aggregates equal the sum of live orders, level by level
        agg = defaultdict(int)
        for o in b.orders.values():
            assert o.active and o.remaining > 0
            agg[(o.side, o.price)] += o.remaining
        for s in (Side.BUY, Side.SELL):
            assert dict(b.depth(s, 100)) == {p: q for (sd, p), q in agg.items() if sd is s}
    # I3/I4: no order filled beyond its size; resting size == qty - filled
    for o_id, qty in placed.items():
        assert filled[o_id] <= qty
        if o_id in b.orders:
            assert b.orders[o_id].remaining == qty - filled[o_id]
