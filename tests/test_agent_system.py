"""System-level invariants and adversarial behaviour of the full agent in the simulator.

These run the *real* agent end to end. The fuzz test samples random market
parameter combinations (out-of-sample by construction) to show the invariants
are structural, not properties of a few tuned scenarios.
"""

import dataclasses as dc
import statistics as st

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as hs

from yubimm.sim import SCENARIOS, Scenario, Simulation
from yubimm.strategy import AdaptiveMarketMaker, AgentConfig, NaiveMarketMaker
from yubimm.types import MarketView, OpenOrderView, PlaceOrder, PublicTrade, Side

Q = AgentConfig().risk.max_position


def _check_run(sc: Scenario, seed: int):
    agent = AdaptiveMarketMaker()
    sim = Simulation(sc, [agent], seed, strict=True)  # strict: raises on crossed book / conservation
    res = sim.run()
    tr = res.traces[agent.name]
    assert max(abs(p) for p in tr.position) <= Q
    assert all(f.maker_owner != f.taker_owner for f in sim.exchange.fill_log)
    assert all(isinstance(f.price, int) for f in tr.fills)
    assert tr.rejects == 0  # the gate never lets the exchange see an invalid order
    return res


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_invariants_every_scenario(name):
    _check_run(SCENARIOS[name].with_steps(1200), seed=11)


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    sigma=hs.floats(0.2, 3.0), jump_rate=hs.sampled_from([0.0, 0.01, 0.05]),
    jump_size=hs.floats(5, 60), informed_rate=hs.floats(0.0, 0.9),
    lookahead=hs.integers(0, 30), noise_rate=hs.floats(0.1, 3.0),
    sniper=hs.booleans(), spoofer=hs.booleans(), momentum=hs.floats(0, 0.8),
    lp_half=hs.integers(1, 10), crash=hs.booleans(), seed=hs.integers(0, 10**6),
)
def test_invariants_random_markets(sigma, jump_rate, jump_size, informed_rate, lookahead,
                                   noise_rate, sniper, spoofer, momentum, lp_half, crash, seed):
    sc = Scenario("fuzz", "random", steps=500, sigma=sigma, jump_rate=jump_rate,
                  jump_size=jump_size, informed_rate=informed_rate, informed_lookahead=lookahead,
                  noise_rate=noise_rate, sniper=sniper, spoofer=spoofer, momentum_rate=momentum,
                  lp_half_spread=lp_half, flash_crash_at=200 if crash else -1)
    _check_run(sc, seed)


def test_deterministic_replay():
    sc = SCENARIOS["jumps"].with_steps(800)
    a = Simulation(sc, [AdaptiveMarketMaker()], 5).run().traces["adaptive"]
    b = Simulation(sc, [AdaptiveMarketMaker()], 5).run().traces["adaptive"]
    assert a.equity == b.equity and a.position == b.position


@pytest.mark.parametrize("name", ["toxic", "jumps", "trend", "flash_crash"])
def test_beats_naive_under_adversarial_flow(name):
    """Out-of-sample regression guard: across 4 unseen seeds the adaptive agent
    must out-earn a naive symmetric quoter facing the same paths."""
    sc = SCENARIOS[name].with_steps(2000)
    ours, naive = [], []
    for seed in range(2000, 2004):
        ours.append(Simulation(sc, [AdaptiveMarketMaker()], seed).run().traces["adaptive"].equity[-1])
        naive.append(Simulation(sc, [NaiveMarketMaker()], seed).run().traces["naive"].equity[-1])
    assert st.mean(ours) > st.mean(naive)


def test_flash_crash_limits_hold_and_inventory_is_bounded():
    sc = SCENARIOS["flash_crash"].with_steps(2200)
    res = _check_run(sc, seed=21)
    tr = res.traces["adaptive"]
    crash = slice(sc.flash_crash_at, sc.flash_crash_at + 4 * sc.flash_crash_len)
    assert max(abs(p) for p in tr.position[crash]) <= Q


def test_toxic_flow_widens_quotes():
    calm = AdaptiveMarketMaker()
    Simulation(SCENARIOS["calm"].with_steps(1500), [calm], 3).run()
    toxic = AdaptiveMarketMaker()
    Simulation(SCENARIOS["toxic"].with_steps(1500), [toxic], 3).run()
    spread = lambda a: a.last_debug["ask"] - a.last_debug["bid"]  # noqa: E731
    assert toxic.markouts.toxicity(1, 1) + toxic.markouts.toxicity(-1, 1) > \
        calm.markouts.toxicity(1, 1) + calm.markouts.toxicity(-1, 1)
    assert spread(toxic) >= spread(calm)


# ---------------------------------------------------------- edge cases ---

def _view(bids, asks, pos=0, orders=(), tape=()):
    return MarketView(step=50, bids=bids, asks=asks, tape=list(tape), my_fills=[],
                      my_open_orders={o.order_id: o for o in orders}, position=pos, cash=0)


def test_empty_book_no_crash_no_orders():
    assert AdaptiveMarketMaker().on_step(_view([], [])) == []


def test_one_sided_book_uses_last_trade_not_stale_fair():
    a = AdaptiveMarketMaker()
    a.on_step(_view([(9_995, 10)], [(10_005, 10)]))           # fair ~ 10_000
    acts = a.on_step(_view([(9_995, 10)], [], tape=[PublicTrade(50, 10_040, 10, Side.BUY)]))
    assert a.fair >= 10_040 - 1                                # moved to the sweep price
    asks = [x.price for x in acts if isinstance(x, PlaceOrder) and x.side is Side.SELL]
    assert all(p > 10_000 for p in asks)                       # never re-offers at the stale price


def test_quotes_never_cross_external_touch():
    a = AdaptiveMarketMaker()
    for _ in range(30):
        acts = a.on_step(_view([(10_000, 5)], [(10_001, 5)]))  # 1-tick market
    for x in acts:
        if isinstance(x, PlaceOrder) and x.tif.value == "GTC":
            assert (x.price <= 10_000) if x.side is Side.BUY else (x.price >= 10_001)


def test_own_orders_excluded_from_fair_value():
    a = AdaptiveMarketMaker()
    mine = [OpenOrderView(1, Side.BUY, 10_009, 5)]  # our own bid inside the spread
    a.on_step(_view([(10_009, 5), (9_990, 10)], [(10_010, 10)], orders=mine))
    assert a.fair == pytest.approx((9_990 + 10_010) / 2)


def test_max_long_inventory_only_quotes_offer():
    a = AdaptiveMarketMaker()
    acts = a.on_step(_view([(9_995, 10)], [(10_005, 10)], pos=Q))
    places = [x for x in acts if isinstance(x, PlaceOrder)]
    assert places and all(x.side is Side.SELL for x in places)


def test_custom_config_is_respected():
    cfg = dc.replace(AgentConfig(), quote_size=2)
    a = AdaptiveMarketMaker(config=cfg)
    acts = a.on_step(_view([(9_995, 10)], [(10_005, 10)]))
    assert all(x.qty <= 2 for x in acts if isinstance(x, PlaceOrder))


# ------------------------------------------------- generalisation & rivals ---

@pytest.mark.parametrize("k", [0.5, 4, 10])
def test_generalises_to_unknown_price_scale(k):
    """Same market in different price units (e.g. a 10x finer tick). The agent
    self-calibrates from the first observed spread; a static model does not."""
    from yubimm.strategy import AvellanedaStoikovMarketMaker
    sc = SCENARIOS["calm"].scaled(k).with_steps(2000)
    ours = Simulation(sc, [AdaptiveMarketMaker()], 4001).run().traces["adaptive"]
    static = Simulation(sc, [AvellanedaStoikovMarketMaker()], 4001).run().traces["avellaneda"]
    assert ours.equity[-1] > 0
    assert ours.equity[-1] > static.equity[-1]
    assert max(abs(p) for p in ours.position) <= Q


def test_rivalry_detector_switches_posture():
    from yubimm.strategy.baselines import PennyJumper
    alone = AdaptiveMarketMaker()
    Simulation(SCENARIOS["calm"].with_steps(800), [alone], 9).run()
    vs = AdaptiveMarketMaker()
    Simulation(SCENARIOS["calm"].with_steps(800), [vs, PennyJumper()], 9).run()
    thr = AgentConfig().rivalry_threshold
    assert max(e.value for e in alone.rivalry.values()) < thr   # slow LP: keep competing
    assert min(e.value for e in vs.rivalry.values()) > thr      # penny-jumper: back off
