"""JSONL gateway (tournament bridge) and statistics helpers."""

import io
import json

import pytest

from yubimm.adapters import JsonlGateway, run_agent
from yubimm.metrics import paired_test, t_crit_95, t_two_sided_p
from yubimm.strategy import AdaptiveMarketMaker
from yubimm.types import CancelOrder, PlaceOrder, Side, TimeInForce


def _msg(step, **kw):
    m = {"step": step, "bids": [[99.95, 10]], "asks": [[100.05, 10]], "trades": [],
         "fills": [], "open_orders": [], "position": 0, "cash": 0}
    m.update(kw)
    return json.dumps(m)


def test_decimal_tick_conversion_is_exact():
    gw = JsonlGateway(tick_size="0.01")
    assert gw.to_ticks(0.1 + 0.2) == 30            # 0.30000000000000004 -> 30 ticks
    assert gw.to_ticks("100.05") == 10_005
    assert gw.from_ticks(10_005) == 100.05


def test_decode_fills_attribute_maker_and_taker_correctly():
    gw = JsonlGateway(name="me")
    v = gw.decode(_msg(3, fills=[{"order_id": 7, "price": 100.0, "qty": 2, "side": "BUY", "liquidity": "MAKER"},
                                 {"order_id": 8, "price": 100.1, "qty": 1, "side": "SELL", "liquidity": "TAKER"}],
                       position=1, cash=-99.9))
    assert [f.side_for("me") for f in v.my_fills] == [Side.BUY, Side.SELL]
    assert v.my_fills[0].maker_owner == "me" and v.my_fills[1].taker_owner == "me"
    assert v.cash == -9990


def test_encode_roundtrip():
    gw = JsonlGateway()
    line = gw.encode(4, [PlaceOrder(Side.SELL, 10_007, 3, TimeInForce.IOC), CancelOrder(5)])
    assert json.loads(line) == {"step": 4, "actions": [
        {"type": "place", "side": "SELL", "price": 100.07, "qty": 3, "tif": "IOC"},
        {"type": "cancel", "order_id": 5}]}


def test_session_lockstep_survives_malformed_input():
    lines = [_msg(0), "this is not json", _msg(1, bids=[[-1, 5]]), _msg(2), "", _msg(3)]
    inp, out = io.StringIO("\n".join(lines) + "\n"), io.StringIO()
    gw = JsonlGateway(name="adaptive", inp=inp, out=out)
    n = run_agent(AdaptiveMarketMaker(), gw)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert n == 3 and gw.errors == 2
    assert len(replies) == 5                         # one reply per non-empty input line
    assert all("actions" in r for r in replies)
    placed = [a for r in replies for a in r["actions"] if a["type"] == "place"]
    assert placed and all(99.0 < a["price"] < 101.0 for a in placed)
    # wire prices are exact multiples of the tick (no float artefacts like 100.07000000001)
    assert all(len(str(a["price"]).split(".")[-1]) <= 2 for a in placed)


def test_t_distribution_against_tables():
    assert t_two_sided_p(2.0, 10) == pytest.approx(0.0734, abs=5e-4)
    assert t_two_sided_p(0.0, 5) == pytest.approx(1.0)
    assert t_crit_95(10) == pytest.approx(2.228, abs=1e-3)
    assert t_crit_95(1000) == pytest.approx(1.962, abs=2e-3)


def test_paired_test_detects_shift():
    a = [10 + (i % 3) for i in range(20)]
    b = [x - 1 for x in a]
    r = paired_test(a, b)
    assert r["mean_diff"] == pytest.approx(1.0) and r["win_rate"] == 1.0 and r["p"] == 0.0
    r2 = paired_test([1, 2, 3, 4], [2, 1, 4, 3])
    assert r2["p"] > 0.5
