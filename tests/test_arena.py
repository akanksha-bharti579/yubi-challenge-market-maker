"""Arena: bots trading head-to-head in one book, on simulated or (scripted) real data."""

import io
import json
import urllib.error
import urllib.request
from decimal import Decimal as D
from pathlib import Path

import pytest

from yubimm.arena import BOTS, ArenaBoard, RealMarket, SimMarket, make_bot, run_arena
from yubimm.strategy.risk import RiskLimits
from yubimm.types import Side


class ScriptFeed:
    name, symbol, min_interval = "script", "TEST", 0.0

    def __init__(self, frames):
        self.frames, self.i = frames, -1

    def book(self):
        self.i += 1
        if self.i >= len(self.frames):
            raise EOFError
        return self.frames[self.i][0], self.frames[self.i][1]

    def trades(self):
        return self.frames[self.i][2]


def lv(*pairs):
    return [(D(str(p)), D(str(q))) for p, q in pairs]


def walk(n, seed=5):
    import random
    rng = random.Random(seed)
    mid, frames = 1000.0, []
    for _ in range(n):
        mid += rng.gauss(0, 1.2)
        trades = [(D(f"{mid + rng.uniform(-3, 3):.1f}"), D("0.8"), rng.choice([Side.BUY, Side.SELL]))
                  for _ in range(rng.randint(0, 5))]
        frames.append((lv((mid - 0.5, 1), (mid - 2, 3), (mid - 4, 5)),
                       lv((mid + 0.5, 1), (mid + 2, 3), (mid + 4, 5)), trades))
    return frames


def real_arena(names, frames, participation=0.5):
    limits = RiskLimits(max_position=50, max_drawdown=25 / (1 * 0.01))
    bots = [make_bot(n, limits, absolute_loss=True) for n in names]
    m = RealMarket(ScriptFeed(frames), bots, tick="1", lot="0.01", participation=participation)
    return m, bots, ArenaBoard(m, bots, {"mode": "real", "max_position": 0.5})


def test_sim_arena_full_field_conserves_and_ranks():
    bots = [make_bot(n, RiskLimits()) for n in BOTS]
    m = SimMarket("toxic", bots, seed=3, steps=400)
    board = ArenaBoard(m, bots, {"mode": "sim"})
    assert run_arena(m, board, interval=0, log=io.StringIO()) == 400   # finish() checks conservation
    ranks = [r["rank"] for r in board.board]
    pnls = [r["pnl"] for r in board.board]
    assert ranks == [1, 2, 3, 4, 5] and pnls == sorted(pnls, reverse=True)
    assert all(abs(r["pos"]) <= 50 for r in board.board)
    assert sum(r["share"] for r in board.board) == pytest.approx(1.0)
    assert board.trades and all(t["buyer"] in BOTS or t["seller"] in BOTS for t in board.trades)
    assert board.meta["finished"] and len(board.points) == 400


def test_sim_arena_matches_offline_tournament_engine():
    """The live arena drives the same Simulation as the evaluation, so a match
    replays the tournament result exactly."""
    from yubimm.sim import SCENARIOS, Simulation
    names = ["adaptive", "penny"]
    m = SimMarket("calm", [make_bot(n, RiskLimits()) for n in names], seed=11, steps=300)
    run_arena(m, ArenaBoard(m, m.sim.agents, {"mode": "sim"}), interval=0, log=io.StringIO())
    ref = Simulation(SCENARIOS["calm"].with_steps(300), [make_bot(n, RiskLimits()) for n in names], 11).run()
    for n in names:
        assert m.equity(n) == ref.traces[n].equity[-1]


def test_real_arena_flow_goes_to_best_price_and_money_is_conserved():
    m, bots, board = real_arena(BOTS, walk(150))
    assert run_arena(m, board, interval=0, log=io.StringIO()) == 150   # ends at feed EOF
    accts = [m.ex.account(o) for o in m.ex.owners()]
    assert sum(a.position for a in accts) == 0 and sum(a.cash for a in accts) == 0
    assert sum(r["fills"] for r in board.board) > 0
    for t in board.trades:          # every trade has a bot on at least one side
        assert t["buyer"] in BOTS or t["seller"] in BOTS


def test_real_flow_fills_a_better_bot_quote_before_the_real_book():
    from yubimm.types import PlaceOrder

    class Fixed:
        name = "fixed"

        def on_step(self, view):
            return [] if view.my_open_orders else [PlaceOrder(Side.SELL, 1001, 3)]

    frames = [(lv((999.5, 1)), lv((1001.5, 10)), []),          # real ask snaps to 1002
              (lv((999.5, 1)), lv((1001.5, 10)), [(D("1002"), D("2"), Side.BUY)])]
    m = RealMarket(ScriptFeed(frames), [Fixed()], tick="1", lot="0.1", participation=1)
    m.step()
    m.step()
    acc = m.ex.account("fixed")
    assert acc.position == -3 and acc.cash == 3 * 1001   # the 20-lot buy hit our 1001 ask first


def test_head_to_head_and_bad_bot_names():
    m, bots, board = real_arena(["adaptive", "penny"], walk(60))
    run_arena(m, board, interval=0, log=io.StringIO())
    assert [r["bot"] for r in board.board] != [] and len(board.board) == 2
    with pytest.raises(ValueError):
        make_bot("nobody", RiskLimits())
    from yubimm.cli import main
    assert main(["arena", "--bots", "adaptive", "--no-dashboard"]) == 2
    assert main(["arena", "--bots", "adaptive,ghost", "--no-dashboard"]) == 2


def test_arena_dashboard_serves_page_and_state():
    from yubimm.dashboard import serve
    m, bots, board = real_arena(["adaptive", "naive"], walk(30))
    server, url = serve(Path(__file__).parents[1] / "src" / "yubimm" / "arena.html", board.snapshot, port=0)
    try:
        run_arena(m, board, interval=0, log=io.StringIO())
        get = lambda p: urllib.request.urlopen(url + p, timeout=5)  # noqa: E731
        assert b"Market-making arena" in get("").read()
        st = json.loads(get("state").read())
        assert st["meta"]["bots"] == ["adaptive", "naive"] and st["meta"]["finished"]
        assert st["n_points"] == 30 and len(st["points"][-1]["pnl"]) == 2
        part = json.loads(get("state?p=28&f=0").read())
        assert [p["step"] for p in part["points"]] == [29, 30]
        with pytest.raises(urllib.error.HTTPError):
            get("state?p=bad")
    finally:
        server.shutdown()
        server.server_close()


def test_board_reports_book_ladder_stats_and_race_events():
    bots = [make_bot(n, RiskLimits()) for n in BOTS]
    m = SimMarket("jumps", bots, seed=7, steps=600)
    board = ArenaBoard(m, bots, {"mode": "sim", "max_position": 50.0, "max_position_lots": 50})
    run_arena(m, board, interval=0, log=io.StringIO())
    snap = board.snapshot(600, 0)
    asks, bids = snap["ladder"]["asks"], snap["ladder"]["bids"]
    assert asks and bids and asks[0]["px"] > bids[0]["px"]
    assert [r["px"] for r in asks] == sorted(r["px"] for r in asks)            # best first
    assert [r["px"] for r in bids] == sorted((r["px"] for r in bids), reverse=True)
    for r in asks + bids:                                                       # bot share + rest = level
        assert sum(r["bots"].values()) + r["other"] == pytest.approx(r["qty"]) and r["other"] >= 0
    st = snap["stats"]
    assert st["spread"] == st["best_ask"] - st["best_bid"] and st["bot_fills"] <= 2 * st["trades"]
    leads = [e for e in board.events if e["kind"] == "lead"]
    assert len(leads) == st["lead_changes"] and all(e["bot"] in BOTS for e in board.events)
    assert len(snap["events"]) <= 40
