"""Paper-trading gateway, driven by a scripted offline feed (no network)."""

import io
from decimal import Decimal as D

from yubimm.adapters import run_agent
from yubimm.adapters.paper import PaperGateway
from yubimm.strategy import AdaptiveMarketMaker
from yubimm.types import CancelAll, PlaceOrder, Side, TimeInForce


class ScriptFeed:
    name, symbol, min_interval = "script", "TEST", 0.0

    def __init__(self, frames, fail_first=0):
        self.frames = list(frames)   # [(bids, asks, trades)] in exchange units
        self.i = -1
        self.fail = fail_first

    def book(self):
        if self.fail:
            self.fail -= 1
            raise ConnectionError("down")
        self.i = min(self.i + 1, len(self.frames) - 1)
        return self.frames[self.i][0], self.frames[self.i][1]

    def trades(self):
        return self.frames[self.i][2]


def lv(*pairs):
    return [(D(str(p)), D(str(q))) for p, q in pairs]


BOOK = (lv((99.5, 1), (99, 2)), lv((101.2, 1), (102, 2)))


def gw_for(frames, **kw):
    return PaperGateway(ScriptFeed(frames, kw.pop("fail_first", 0)), tick="1", lot="0.1",
                        interval=0, log=io.StringIO(),
                        sleep=lambda s: None, **kw)


def test_book_is_snapped_conservatively_to_grid_and_lots():
    v = gw_for([(*BOOK, [])]).recv()
    assert v.bids == [(99, 30)]               # 99.5 floors to 99 and merges with 99
    assert v.asks == [(102, 30)]              # 101.2 ceils to 102 and merges with 102
    assert v.best_bid < v.best_ask


def test_resting_order_fills_only_when_traded_through():
    frames = [(*BOOK, []),
              (*BOOK, [(D("100"), D("5"), Side.SELL)]),      # prints AT our bid: no fill
              (*BOOK, [(D("99.9"), D("0.25"), Side.SELL)]),   # through us: 0.25 -> 2 lots
              (*BOOK, [(D("99.9"), D("0.3"), Side.BUY)])]     # buyer aggressor: irrelevant
    gw = gw_for(frames)
    gw.recv()
    gw.send(1, [PlaceOrder(Side.BUY, 100, 5)])
    assert gw.recv().my_fills == []
    v = gw.recv()
    assert [(f.price, f.qty, f.side_for("adaptive")) for f in v.my_fills] == [(100, 2, Side.BUY)]
    assert v.position == 2 and v.cash == -200 and v.my_open_orders[1].remaining == 3
    assert gw.recv().my_fills == []


def test_market_moving_through_order_fills_it_at_our_price():
    gw = gw_for([(*BOOK, []), (lv((97, 1)), lv((98.4, 1)), [])])   # ask falls to 99 <= our 100
    gw.recv()
    gw.send(1, [PlaceOrder(Side.BUY, 100, 4)])
    v = gw.recv()
    assert v.position == 4 and v.cash == -400 and not v.my_open_orders


def test_ioc_takes_real_book_and_discards_rest():
    gw = gw_for([(*BOOK, [])])
    gw.recv()
    gw.send(1, [PlaceOrder(Side.BUY, 102, 50, TimeInForce.IOC)])
    assert gw.position == 30 and gw.cash == -30 * 102 and not gw.orders


def test_cancel_and_own_orders_shown_in_book():
    gw = gw_for([(*BOOK, [])] * 3)
    gw.recv()
    gw.send(1, [PlaceOrder(Side.SELL, 101, 5)])
    v = gw.recv()
    assert (101, 5) in v.asks and 1 in v.my_open_orders
    gw.send(2, [CancelAll()])
    assert gw.recv().my_open_orders == {}


def test_survives_feed_outage_and_gives_up_after_limit():
    gw = gw_for([(*BOOK, [])], fail_first=3, max_errors=5)
    assert gw.recv() is not None and gw.stats.feed_errors == 3
    dead = gw_for([(*BOOK, [])], fail_first=10, max_errors=5)
    assert dead.recv() is None


def test_agent_session_accounting_is_exact():
    """Full agent loop on a random walk: cash/position always match the fills."""
    import random
    rng = random.Random(7)
    mid, frames = 1000.0, []
    for _ in range(300):
        mid += rng.gauss(0, 1.5)
        trades = [(D(f"{mid + rng.uniform(-4, 4):.1f}"), D("0.3"), rng.choice([Side.BUY, Side.SELL]))
                  for _ in range(rng.randint(0, 4))]
        frames.append((lv((mid - 0.6, 2), (mid - 3, 5)), lv((mid + 0.6, 2), (mid + 3, 5)), trades))
    gw = gw_for(frames, steps=300)
    seen = []
    orig = gw.recv
    def spy():
        v = orig()
        if v is not None:
            seen.extend(v.my_fills)
        return v
    gw.recv = spy
    assert run_agent(AdaptiveMarketMaker("adaptive"), gw) == 300
    seen.extend(gw._pending_fills)
    pos = sum(f.qty * f.side_for("adaptive").sign for f in seen)
    cash = -sum(f.qty * f.price * f.side_for("adaptive").sign for f in seen)
    assert seen and (pos, cash) == (gw.position, gw.cash)
    assert gw.stats.max_abs_pos <= 50


def test_replay_feed_reproduces_recorded_session(tmp_path):
    """--record then --replay: same market, own orders stripped from the book."""
    import random
    from yubimm.adapters.paper import ReplayFeed
    rng = random.Random(3)
    mid, frames = 1000.0, []
    for _ in range(60):
        mid += rng.gauss(0, 1.5)
        frames.append((lv((mid - 0.6, 2), (mid - 3, 5)), lv((mid + 0.6, 2), (mid + 3, 5)),
                       [(D(f"{mid + rng.uniform(-4, 4):.1f}"), D("0.3"), rng.choice([Side.BUY, Side.SELL]))]))
    path = tmp_path / "rec.jsonl"
    with open(path, "w", encoding="utf-8") as rec:
        live = gw_for(frames, steps=60, record=rec)
        run_agent(AdaptiveMarketMaker("adaptive"), live)
    replay = PaperGateway(ReplayFeed(str(path), lot="0.1"), tick="1", lot="0.1", interval=0,
                          log=io.StringIO(), sleep=lambda s: None)
    n = run_agent(AdaptiveMarketMaker("adaptive"), replay)
    assert n == 60 and replay.finished                     # ends cleanly at EOF
    assert replay.stats.fills > 0 and replay.stats.max_abs_pos <= 50


def test_dashboard_serves_page_and_incremental_state():
    import json
    import urllib.error
    import urllib.request
    from yubimm.dashboard import Dashboard
    frames = [(*BOOK, [(D("99.9"), D("0.5"), Side.SELL)])] * 6
    gw = gw_for(frames, steps=6)
    agent = AdaptiveMarketMaker("adaptive")
    dash = Dashboard({"exchange": "script", "symbol": "TEST", "base": "X", "max_position": 5.0,
                      "max_loss": 25.0}, port=0)
    gw.observers.append(lambda g: dash.record(g, agent))
    url = dash.start()
    try:
        assert url.startswith("http://127.0.0.1:")
        run_agent(agent, gw)
        get = lambda path: urllib.request.urlopen(url + path, timeout=5)  # noqa: E731
        assert b"live paper trading" in get("").read()
        full = json.loads(get("state").read())
        assert full["n_points"] == 6 and full["meta"]["finished"] is True
        assert len(full["fills"]) == len(gw.fill_log) and full["status"]["fills"] == gw.stats.fills
        p = full["points"][-1]
        assert {"mid", "mb", "ma", "pos", "pnl"} <= p.keys() and p["pos"] == float(gw.position * gw.lot)
        part = json.loads(get("state?p=4&f=0").read())
        assert [q["step"] for q in part["points"]] == [5, 6]
        for bad in ("state?p=x", "nope"):
            try:
                get(bad)
                raise AssertionError("expected HTTP error")
            except urllib.error.HTTPError as e:
                assert e.code in (400, 404)
    finally:
        dash.close()
