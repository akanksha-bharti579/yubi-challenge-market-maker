"""Exchange accounting: exact integer conservation and reconstruction from the fill log."""

from collections import defaultdict

from hypothesis import given, settings
from hypothesis import strategies as st

from yubimm.engine.exchange import Exchange
from yubimm.types import CancelAll, CancelOrder, PlaceOrder, Side, TimeInForce

OWNERS = ["a", "b", "c", "d"]


def _fresh():
    ex = Exchange()
    for o in OWNERS:
        ex.register(o)
    return ex


actions = st.lists(st.tuples(
    st.sampled_from(OWNERS),
    st.sampled_from(["place", "place", "place", "cancel", "cancel_all"]),
    st.sampled_from([Side.BUY, Side.SELL]),
    st.integers(90, 110), st.integers(1, 15),
    st.sampled_from([TimeInForce.GTC, TimeInForce.IOC]), st.integers(0, 999),
), max_size=200)


@settings(max_examples=200, deadline=None)
@given(actions)
def test_conservation_and_reconstruction(seq):
    ex = _fresh()
    for step, (owner, kind, side, price, qty, tif, pick) in enumerate(seq):
        ex.step = step
        if kind == "place":
            ex.apply(owner, [PlaceOrder(side, price, qty, tif)])
        elif kind == "cancel":
            ids = list(ex.book.orders)
            ex.apply(owner, [CancelOrder(ids[pick % len(ids)])] if ids else [])
        else:
            ex.apply(owner, [CancelAll()])
        assert sum(ex.account(o).position for o in OWNERS) == 0
        assert sum(ex.account(o).cash for o in OWNERS) == 0
    pos, cash = defaultdict(int), defaultdict(int)
    for f in ex.fill_log:
        buyer = f.taker_owner if f.aggressor_side is Side.BUY else f.maker_owner
        seller = f.maker_owner if f.aggressor_side is Side.BUY else f.taker_owner
        pos[buyer] += f.qty
        pos[seller] -= f.qty
        cash[buyer] -= f.price * f.qty
        cash[seller] += f.price * f.qty
    for o in OWNERS:
        assert ex.account(o).position == pos[o]
        assert ex.account(o).cash == cash[o]
        assert isinstance(ex.account(o).cash, int)  # exact, never float


def test_malformed_actions_rejected_not_raised():
    ex = _fresh()
    ex.apply("a", [PlaceOrder(Side.BUY, 100, 5)])
    own = next(iter(ex.book.orders))
    bad = [
        PlaceOrder(Side.BUY, 100, 0),          # zero qty
        PlaceOrder(Side.BUY, -5, 1),           # negative price
        PlaceOrder(Side.BUY, 100.5, 1),        # non-integer price
        PlaceOrder(Side.BUY, 100, 10**9),      # fat finger qty
        CancelOrder(own),                      # not b's order
        CancelOrder(123456),                   # unknown
    ]
    ex.apply("b", bad)
    assert ex.account("b").rejects == len(bad)
    assert own in ex.book.orders               # a's order untouched


def test_views_are_private_and_incremental():
    ex = _fresh()
    ex.apply("a", [PlaceOrder(Side.SELL, 101, 5)])
    ex.apply("b", [PlaceOrder(Side.BUY, 101, 2, TimeInForce.IOC)])
    va = ex.view_for("a")
    vc = ex.view_for("c")
    assert len(va.my_fills) == 1 and vc.my_fills == []        # fills are private
    assert len(vc.tape) == 1 and not hasattr(vc.tape[0], "maker_owner")  # tape anonymous
    assert ex.view_for("a").my_fills == [] and ex.view_for("c").tape == []  # consumed
