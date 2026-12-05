"""Evaluation harness: isolated per-strategy backtests, head-to-head tournament,
and engine micro-benchmarks. Runs fan out over a process pool.

Isolated mode: each strategy trades *alone* against the same background
participants on the *same* seeded path, so differences are attributable to the
strategy (paired comparison). Tournament mode: all strategies share one book
and compete for the same flow (the format of the Yubi bonus track).
"""

from __future__ import annotations

import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable

from yubimm.engine.book import OrderBook
from yubimm.metrics import mean_ci, paired_test, summarize
from yubimm.sim.market import Simulation
from yubimm.sim.scenarios import SCENARIOS
from yubimm.strategy import AdaptiveMarketMaker, AvellanedaStoikovMarketMaker, NaiveMarketMaker
from yubimm.strategy.baselines import PennyJumper
from yubimm.types import Side, TimeInForce

STRATEGIES: dict[str, Callable[[], object]] = {
    "adaptive": lambda: AdaptiveMarketMaker("adaptive"),
    "avellaneda": lambda: AvellanedaStoikovMarketMaker("avellaneda"),
    "naive": lambda: NaiveMarketMaker("naive", half_spread=2),
}

TOURNAMENT_FIELD: dict[str, Callable[[], object]] = {
    **STRATEGIES,
    "naive_tight": lambda: NaiveMarketMaker("naive_tight", half_spread=1),
    # the strongest simple rival we know of: always one tick better than the touch
    "penny": lambda: PennyJumper("penny"),
}

GENERALISATION_SCALES = (0.5, 3.0, 10.0)
GENERALISATION_SCENARIOS = ("calm", "toxic", "jumps")

EVAL_SEED_BASE = 1000  # held-out seeds: tuning only ever used seeds 0-2
CURVE_POINTS = 120


def _downsample(xs: list[float], k: int = CURVE_POINTS) -> list[float]:
    if len(xs) <= k:
        return list(xs)
    step = len(xs) / k
    return [xs[int(i * step)] for i in range(k)] + [xs[-1]]


def _run_one(args: tuple) -> dict:
    scenario_name, names, seed, steps, field_name, keep_curve = args[:6]
    scale = args[6] if len(args) > 6 else 1.0
    registry = TOURNAMENT_FIELD if field_name == "tournament" else STRATEGIES
    sc = SCENARIOS[scenario_name].with_steps(steps)
    if scale != 1.0:
        sc = sc.scaled(scale)
    agents = [registry[n]() for n in names]
    res = Simulation(sc, agents, seed).run()
    out = {"scenario": scenario_name, "seed": seed, "crossed": res.crossed_book_events,
           "agents": {}}
    for n, tr in res.traces.items():
        summ = summarize(tr, res.fundamental)
        if keep_curve:
            summ["curve"] = _downsample(tr.equity)
            summ["pos_curve"] = _downsample([float(p) for p in tr.position])
        out["agents"][n] = summ
    if keep_curve:
        out["fundamental"] = _downsample(res.fundamental)
    return out


def _pool_map(jobs: list[tuple], workers: int | None) -> list[dict]:
    workers = workers or max(1, min(len(jobs), os.cpu_count() or 1))
    if workers == 1:
        return [_run_one(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_run_one, jobs, chunksize=1))


def evaluate(scenarios: list[str], n_seeds: int, steps: int, workers: int | None = None) -> dict:
    seeds = [EVAL_SEED_BASE + i for i in range(n_seeds)]
    jobs = []
    for sc in scenarios:
        for seed in seeds:
            for strat in STRATEGIES:
                jobs.append((sc, (strat,), seed, steps, "isolated", seed == seeds[0]))
    raw = _pool_map(jobs, workers)

    per: dict[str, dict[str, list[dict]]] = {sc: {s: [] for s in STRATEGIES} for sc in scenarios}
    curves: dict[str, dict] = {}
    invariant_breaches = 0
    for r in raw:
        invariant_breaches += r["crossed"]
        (name, summ), = r["agents"].items()
        summ["_seed"] = r["seed"]
        if "curve" in summ:
            curves.setdefault(r["scenario"], {"fundamental": r.get("fundamental")})[name] = {
                "equity": summ.pop("curve"), "position": summ.pop("pos_curve")}
        per[r["scenario"]][name].append(summ)
    for sc in per:  # order by seed so paired tests compare identical market paths
        for s in per[sc]:
            per[sc][s].sort(key=lambda d: d["_seed"])

    table: dict = {}
    for sc in scenarios:
        table[sc] = {}
        for s in STRATEGIES:
            rows = per[sc][s]
            table[sc][s] = {k: mean_ci([r[k] for r in rows]) for k in (
                "pnl", "sharpe", "max_drawdown", "mean_abs_pos", "max_abs_pos", "fills",
                "edge_at_fill", "markout_10", "adverse_selection_50", "latency_p50_us",
                "latency_p99_us", "kill_events")}
            table[sc][s]["max_abs_pos_worst"] = max(r["max_abs_pos"] for r in rows)
        for base in ("avellaneda", "naive"):
            table[sc][f"adaptive_vs_{base}"] = {
                "pnl": paired_test([r["pnl"] for r in per[sc]["adaptive"]], [r["pnl"] for r in per[sc][base]]),
                "sharpe": paired_test([r["sharpe"] for r in per[sc]["adaptive"]], [r["sharpe"] for r in per[sc][base]]),
            }
    # pooled over all scenario x seed pairs
    pooled = {}
    for base in ("avellaneda", "naive"):
        a = [r["pnl"] for sc in scenarios for r in per[sc]["adaptive"]]
        b = [r["pnl"] for sc in scenarios for r in per[sc][base]]
        sa = [r["sharpe"] for sc in scenarios for r in per[sc]["adaptive"]]
        sb = [r["sharpe"] for sc in scenarios for r in per[sc][base]]
        pooled[base] = {"pnl": paired_test(a, b), "sharpe": paired_test(sa, sb)}
    return {"seeds": seeds, "steps": steps, "table": table, "pooled": pooled,
            "curves": curves, "crossed_book_events": invariant_breaches}


def tournament(scenarios: list[str], n_seeds: int, steps: int, workers: int | None = None) -> dict:
    seeds = [EVAL_SEED_BASE + 500 + i for i in range(n_seeds)]
    names = tuple(TOURNAMENT_FIELD)
    jobs = [(sc, names, seed, steps, "tournament", False) for sc in scenarios for seed in seeds]
    raw = _pool_map(jobs, workers)
    agg: dict[str, dict[str, list[float]]] = {n: {"pnl": [], "sharpe": [], "rank": [], "max_abs_pos": []} for n in names}
    per_scenario: dict[str, dict[str, list[float]]] = {}
    for r in raw:
        ranked = sorted(r["agents"].items(), key=lambda kv: -kv[1]["pnl"])
        for rank, (n, s) in enumerate(ranked, start=1):
            agg[n]["pnl"].append(s["pnl"])
            agg[n]["sharpe"].append(s["sharpe"])
            agg[n]["rank"].append(rank)
            agg[n]["max_abs_pos"].append(s["max_abs_pos"])
            per_scenario.setdefault(r["scenario"], {}).setdefault(n, []).append(s["pnl"])
    board = []
    for n, d in agg.items():
        board.append({
            "agent": n,
            "pnl": mean_ci(d["pnl"]),
            "sharpe": mean_ci(d["sharpe"]),
            "avg_rank": sum(d["rank"]) / len(d["rank"]),
            "wins": sum(1 for x in d["rank"] if x == 1),
            "matches": len(d["rank"]),
            "max_abs_pos": max(d["max_abs_pos"]),
        })
    board.sort(key=lambda b: -b["pnl"]["mean"])
    by_sc = {sc: {n: sum(v) / len(v) for n, v in d.items()} for sc, d in per_scenario.items()}
    return {"seeds": seeds, "steps": steps, "leaderboard": board, "by_scenario": by_sc}


def generalisation(n_seeds: int, steps: int, workers: int | None = None) -> dict:
    """Same scenarios re-expressed in different price units (tick size / price
    level x0.5 .. x10). PnL is divided by the scale so rows are comparable."""
    seeds = [EVAL_SEED_BASE + 700 + i for i in range(n_seeds)]
    jobs = [(sc, (strat,), seed, steps, "isolated", False, k)
            for k in GENERALISATION_SCALES for sc in GENERALISATION_SCENARIOS
            for seed in seeds for strat in STRATEGIES]
    raw = _pool_map(jobs, workers)
    acc: dict[float, dict[str, list[float]]] = {}
    for job, r in zip(jobs, raw):
        k = job[6]
        (name, summ), = r["agents"].items()
        acc.setdefault(k, {}).setdefault(name, []).append(summ["pnl"] / k)
    table = {f"x{k:g}": {n: {"pnl": mean_ci(v)} for n, v in d.items()} for k, d in acc.items()}
    return {"seeds": seeds, "steps": steps, "scenarios": list(GENERALISATION_SCENARIOS), "table": table}


def benchmark_engine(n_orders: int = 200_000, seed: int = 7) -> dict:
    """Matching-engine throughput on a random order stream (60% passive limits,
    25% marketable IOC, 15% cancels)."""
    rng = random.Random(seed)
    book = OrderBook()
    live: list[int] = []
    t0 = time.perf_counter()
    n_fills = 0
    for oid in range(1, n_orders + 1):
        u = rng.random()
        if u < 0.15 and live:
            book.cancel(live.pop(rng.randrange(len(live))))
            continue
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        if u < 0.40:
            price = 10_000 + (8 if side is Side.BUY else -8)
            fills, _ = book.submit(oid, f"o{oid % 50}", side, price, rng.randint(1, 10), TimeInForce.IOC, 0)
        else:
            off = rng.randint(1, 10)
            price = 10_000 - off if side is Side.BUY else 10_000 + off
            fills, o = book.submit(oid, f"o{oid % 50}", side, price, rng.randint(1, 10), TimeInForce.GTC, 0)
            if o.active:
                live.append(oid)
        n_fills += len(fills)
    dt = time.perf_counter() - t0
    return {"orders": n_orders, "seconds": dt, "orders_per_sec": n_orders / dt,
            "us_per_order": dt / n_orders * 1e6, "fills": n_fills}
