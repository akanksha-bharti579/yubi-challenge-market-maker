"""The schema-tolerant SDK trades correctly whatever shape the venue's messages take.

Each test drives ``MarketMakerBot`` through the real simulator, rendering the
exchange state into a *different* message schema and routing the bot's dict
orders back into the exchange. That makes each one an end-to-end test against a
plausible tournament API.
"""

import base64
import os
import pickle
import zlib
from decimal import Decimal

import pytest

from yubimm.api import MarketMakerBot, decide
from yubimm.sim import SCENARIOS, Simulation
from yubimm.types import CancelAll, CancelOrder, PlaceOrder, Side, TimeInForce

TICK = Decimal("0.01")


def px(t: int) -> float:
    return float(Decimal(t) * TICK)


def schema_lists(view, name, cid_of):
    return {"step": view.step,
            "bids": [[px(p), q] for p, q in view.bids], "asks": [[px(p), q] for p, q in view.asks],
            "trades": [{"price": px(t.price), "qty": t.qty, "aggressor": t.aggressor_side.value} for t in view.tape],
            "fills": [{"order_id": cid_of.get(f.maker_order_id if f.maker_owner == name else f.taker_order_id),
                       "price": px(f.price), "qty": f.qty, "side": f.side_for(name).value} for f in view.my_fills],
            "position": view.position}


def schema_dict_depth(view, name, cid_of):
    # {symbol: {buy_orders: {price: qty}, sell_orders: {price: -qty}}}, buyer/seller own trades
    return {"timestamp": view.step,
            "order_depths": {"BOND": {"buy_orders": {px(p): q for p, q in view.bids},
                                      "sell_orders": {px(p): -q for p, q in view.asks}}},
            "own_trades": [{"price": px(f.price), "quantity": f.qty,
                            "buyer": name if f.side_for(name) is Side.BUY else "X",
                            "seller": name if f.side_for(name) is Side.SELL else "X",
                            "order_id": cid_of.get(f.maker_order_id if f.maker_owner == name else f.taker_order_id)}
                           for f in view.my_fills],
            "position": {"BOND": view.position}}


def schema_top_only(view, name, cid_of):
    s = schema_lists(view, name, cid_of)
    out = {"t": s["step"], "position": s["position"], "fills": s["fills"],
           # public trades without aggressor -> Lee-Ready inference inside the SDK
           "market_trades": [{"price": t["price"], "size": t["qty"]} for t in s["trades"]]}
    if view.bids:
        out.update(best_bid=px(view.bids[0][0]), bid_size=view.bids[0][1])
    if view.asks:
        out.update(best_ask=px(view.asks[0][0]), ask_size=view.asks[0][1])
    return out


class SdkParticipant:
    """Bridges exchange <-> SDK through a given message schema."""

    def __init__(self, render, name="yubimm", **kw):
        self.name, self.render = name, render
        self.bot = MarketMakerBot(name=name, **kw)
        self.cid_of: dict[int, str] = {}   # exchange order id -> client id
        self.oid_of: dict[str, int] = {}
        self.exchange = None
        self.placed_prices: list[float] = []

    def on_step(self, view):
        orders = self.bot.on_update(self.render(view, self.name, self.cid_of))
        acts = []
        for o in orders:
            if o["type"] == "place":
                self.placed_prices.append(o["price"])
                ticks = int(Decimal(str(o["price"])) / TICK)
                acts.append((PlaceOrder(Side(o["side"]), ticks, o["qty"], TimeInForce(o["tif"])), o["client_order_id"]))
            elif o["type"] == "cancel" and o["order_id"] in self.oid_of:
                acts.append((CancelOrder(self.oid_of[o["order_id"]]), None))
            elif o["type"] == "cancel_all":
                acts.append((CancelAll(), None))
        # apply one by one so each client id can be bound to its exchange id
        for act, cid in acts:
            if cid is not None:
                oid = self.exchange._next_order_id
                self.cid_of[oid], self.oid_of[cid] = cid, oid
            self.exchange.apply(self.name, [act])
        return []


def _run(render, scenario="calm", steps=1500, seed=5, **kw):
    p = SdkParticipant(render, **kw)
    sim = Simulation(SCENARIOS[scenario].with_steps(steps), [p], seed)
    p.exchange = sim.exchange
    res = sim.run()
    return p, res.traces[p.name]


@pytest.mark.parametrize("render", [schema_lists, schema_dict_depth, schema_top_only])
def test_sdk_trades_safely_and_profitably_under_any_schema(render):
    p, tr = _run(render, symbol="BOND", max_position=30)
    assert p.bot.tick == Decimal("0.01")                         # auto-detected
    assert max(abs(x) for x in tr.position) <= 30                # limit honoured
    assert all(Decimal(str(x)) % Decimal("0.01") == 0 for x in p.placed_prices)  # on-grid
    assert len(tr.fills) > 50 and tr.equity[-1] > 0              # it actually makes markets


def test_tick_detection_finds_coarser_grid():
    bot = MarketMakerBot(tick_warmup=3)
    for i in range(3):
        bot.on_update({"bids": [[100.00 - 0.05 * i, 5]], "asks": [[100.25 + 0.05 * i, 5]]})
    assert bot.tick == Decimal("0.05")


def test_no_quotes_before_tick_known():
    bot = MarketMakerBot(tick_warmup=5)
    assert bot.on_update({"bids": [[99.9, 5]], "asks": [[100.1, 5]]}) == []


def test_state_roundtrip_is_bit_identical():
    p, _ = _run(schema_lists, steps=300)
    snap = {"step": 300, "bids": [[99.95, 10]], "asks": [[100.05, 10]], "position": 0}
    clone = MarketMakerBot.loads(p.bot.dumps())
    assert clone.on_update(dict(snap)) == p.bot.on_update(dict(snap))


def test_stateless_decide_entrypoint():
    state, placed = None, []
    for i in range(30):
        orders, state = decide({"step": i, "bids": [[99.95, 10]], "asks": [[100.05, 10]]}, state, tick_size="0.01")
        placed += [o for o in orders if o["type"] == "place"]
    # quotes go out once and are then *kept* (state carried through the string):
    # a bot that forgot its orders between calls would re-place every step
    assert {o["side"] for o in placed} == {"BUY", "SELL"} and len(placed) <= 4


def test_tampered_state_is_rejected():
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    payload = base64.b64encode(zlib.compress(pickle.dumps(Evil()))).decode()
    with pytest.raises(pickle.UnpicklingError):
        MarketMakerBot.loads(payload)
