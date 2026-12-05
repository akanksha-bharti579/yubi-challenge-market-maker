"""Risk gate guarantees G1-G5 hold for ANY proposed action list (fuzzed)."""

from hypothesis import given, settings
from hypothesis import strategies as st

from yubimm.strategy.risk import RiskGate, RiskLimits
from yubimm.types import CancelAll, CancelOrder, MarketView, OpenOrderView, PlaceOrder, Side, TimeInForce

LIM = RiskLimits(max_position=50, max_order_qty=20, price_band=60, max_actions=8,
                 max_drawdown=1000, cooldown=100)


def _view(pos, orders, step=10):
    return MarketView(step=step, bids=[], asks=[], tape=[], my_fills=[],
                      my_open_orders={o.order_id: o for o in orders}, position=pos, cash=0)


open_orders = st.lists(st.tuples(st.sampled_from([Side.BUY, Side.SELL]), st.integers(-20, 20),
                                  st.integers(1, 15)), max_size=4)
proposals = st.lists(st.one_of(
    st.builds(PlaceOrder, st.sampled_from([Side.BUY, Side.SELL]), st.integers(9_900, 10_100),
              st.integers(-5, 40), st.sampled_from([TimeInForce.GTC, TimeInForce.IOC])),
    st.builds(CancelOrder, st.integers(1, 6)),
    st.just(CancelAll()),
), max_size=14)


def _worst_case_after(view, out):
    resting = dict(view.my_open_orders)
    bids = asks = 0
    for a in out:
        if isinstance(a, CancelAll):
            resting.clear()
        elif isinstance(a, CancelOrder):
            resting.pop(a.order_id, None)
    for o in resting.values():
        if o.side is Side.BUY:
            bids += o.remaining
        else:
            asks += o.remaining
    for a in out:
        if isinstance(a, PlaceOrder):
            if a.side is Side.BUY:
                bids += a.qty
            else:
                asks += a.qty
    return view.position + bids, view.position - asks


def _mk_orders(pos, spec):
    """Open orders that are themselves within limits (the gate's precondition)."""
    orders, bids, asks = [], 0, 0
    for i, (side, off, qty) in enumerate(spec, start=1):
        if side is Side.BUY and pos + bids + qty <= LIM.max_position:
            bids += qty
            orders.append(OpenOrderView(i, side, 10_000 - 5 - abs(off), qty))
        elif side is Side.SELL and pos - asks - qty >= -LIM.max_position:
            asks += qty
            orders.append(OpenOrderView(i, side, 10_000 + 5 + abs(off), qty))
    return orders


@settings(max_examples=500, deadline=None)
@given(st.integers(-50, 50), open_orders, proposals, st.booleans())
def test_gate_guarantees(pos, spec, props, reduce_only):
    gate = RiskGate(LIM)
    if reduce_only:
        gate.state.reduce_only_until = 10**9
    view = _view(pos, _mk_orders(pos, spec))
    out = gate.filter(view, props, ref_price=10_000.0)
    long_wc, short_wc = _worst_case_after(view, out)
    # G1: worst-case inventory within limits
    assert long_wc <= LIM.max_position and short_wc >= -LIM.max_position
    # G4: rate limit, cancels first
    assert len(out) <= LIM.max_actions
    kinds = [isinstance(a, PlaceOrder) for a in out]
    assert kinds == sorted(kinds)
    places = [a for a in out if isinstance(a, PlaceOrder)]
    for a in places:
        # G3: sane size and price band
        assert 1 <= a.qty <= LIM.max_order_qty and abs(a.price - 10_000) <= LIM.price_band
        # G5: reduce-only never adds exposure in the direction of the position
        if reduce_only:
            assert (a.side is Side.BUY and pos < 0) or (a.side is Side.SELL and pos > 0)
    if reduce_only:
        assert long_wc <= max(pos, 0) and short_wc >= min(pos, 0)
    # G2: new orders never cross own orders
    cancelled = {a.order_id for a in out if isinstance(a, CancelOrder)}
    if any(isinstance(a, CancelAll) for a in out):
        cancelled = set(view.my_open_orders)
    rest = [o for o in view.my_open_orders.values() if o.order_id not in cancelled]
    rest_bids = [o.price for o in rest if o.side is Side.BUY]
    rest_asks = [o.price for o in rest if o.side is Side.SELL]
    for i, a in enumerate(places):
        earlier = places[:i]
        if a.side is Side.BUY:
            opp = rest_asks + [p.price for p in earlier if p.side is Side.SELL]
            assert all(a.price < x for x in opp)
        else:
            opp = rest_bids + [p.price for p in earlier if p.side is Side.BUY]
            assert all(a.price > x for x in opp)


def test_drawdown_triggers_reduce_only_then_rearms():
    gate = RiskGate(LIM)
    gate.update_equity(0, 500.0)
    gate.update_equity(1, -600.0)          # 1100 below peak > 1000
    assert gate.reduce_only(2) and gate.state.kill_events == 1
    assert not gate.reduce_only(1 + LIM.cooldown)
    gate.update_equity(200, -650.0)        # small further loss: re-armed, no new kill
    assert gate.state.kill_events == 1


def test_fat_finger_and_garbage_rejected():
    gate = RiskGate(LIM)
    out = gate.filter(_view(0, []), [PlaceOrder(Side.BUY, 10_500, 5), PlaceOrder(Side.BUY, 9_990, 0),
                                     PlaceOrder(Side.SELL, 10_010, 5)], ref_price=10_000.0)
    assert out == [PlaceOrder(Side.SELL, 10_010, 5)]
    assert gate.state.rejected == 2
