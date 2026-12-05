"""Command line entry point.

    python -m yubimm run         # full pipeline: evaluate + tournament + benchmark + reports
    python -m yubimm run --quick # smaller grid (CI / smoke)
    python -m yubimm live        # trade over the JSONL stdin/stdout protocol
    python -m yubimm record      # write a sample JSONL session (examples/session.jsonl)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

from yubimm.sim.scenarios import SCENARIOS


def _cmd_run(args: argparse.Namespace) -> int:
    from yubimm.backtest import benchmark_engine, evaluate, generalisation, tournament
    from yubimm.report import write_all
    from yubimm.strategy import AgentConfig

    scen = args.scenarios.split(",") if args.scenarios else list(SCENARIOS)
    unknown = [s for s in scen if s not in SCENARIOS]
    if unknown:
        print(f"unknown scenario(s): {unknown}; choose from {list(SCENARIOS)}", file=sys.stderr)
        return 2
    seeds, steps = (3, 1500) if args.quick else (args.seeds, args.steps)
    workers = args.workers or (os.cpu_count() or 1)
    t0 = time.perf_counter()
    print(f"[1/4] isolated backtests: {len(scen)} scenarios x {seeds} held-out seeds x 3 strategies, {steps} steps ...", flush=True)
    ev = evaluate(scen, seeds, steps, workers)
    print(f"[2/4] tournament: shared book, {len(scen)} scenarios x {max(2, seeds // 2)} seeds ...", flush=True)
    tn = tournament(scen, max(2, seeds // 2), steps, workers)
    print("[3/4] generalisation: unseen price scales x0.5 / x3 / x10 ...", flush=True)
    gen = generalisation(2 if args.quick else 3, 1000 if args.quick else 2000, workers)
    print("[4/4] matching-engine benchmark ...", flush=True)
    bench = benchmark_engine(50_000 if args.quick else 200_000)
    runtime = time.perf_counter() - t0
    worst = max(int(d["adaptive"]["max_abs_pos_worst"]) for d in ev["table"].values())
    limit = AgentConfig().risk.max_position
    res = {"evaluation": ev, "tournament": tn, "generalisation": gen, "benchmark": bench,
           "meta": {"runtime_s": runtime, "workers": workers, "adaptive_worst_pos": worst,
                    "position_limit": limit}}
    paths = write_all(res, args.out)

    pooled = ev["pooled"]
    print("\n=== summary ===")
    for base in ("avellaneda", "naive"):
        t = pooled[base]["pnl"]
        print(f"adaptive - {base:<10}: {t['mean_diff']:+10.0f} PnL/episode  t={t['t']:+.2f}  p={t['p']:.2g}  win={t['win_rate']:.0%}")
    print("tournament    : " + "  ".join(f"{i}.{b['agent']}({b['pnl']['mean']:.0f})" for i, b in enumerate(tn["leaderboard"], 1)))
    print("generalisation: " + "  ".join(
        f"{k}: adaptive {d['adaptive']['pnl']['mean']:.0f} / AS {d['avellaneda']['pnl']['mean']:.0f}" for k, d in gen["table"].items()))
    print(f"invariants    : crossed-book events={ev['crossed_book_events']}  worst |pos|={worst} (limit {limit})")
    print(f"engine        : {bench['orders_per_sec']:,.0f} orders/s")
    print(f"runtime       : {runtime:.1f}s on {workers} worker(s)")
    for k, p in paths.items():
        print(f"report[{k}]   : {p}")
    ok = ev["crossed_book_events"] == 0 and worst <= limit
    return 0 if ok else 1


def _cmd_live(args: argparse.Namespace) -> int:
    import dataclasses as dc
    import socket

    from yubimm.adapters import JsonlGateway, run_agent
    from yubimm.strategy import AdaptiveMarketMaker, AgentConfig

    base = AgentConfig()
    cfg = dc.replace(base, quote_size=args.quote_size,
                     risk=dc.replace(base.risk, max_position=args.max_position,
                                     max_order_qty=max(args.quote_size, base.risk.max_order_qty)))
    agent = AdaptiveMarketMaker(args.name, cfg)
    sock = None
    if args.connect:
        host, _, port = args.connect.rpartition(":")
        sock = socket.create_connection((host or "127.0.0.1", int(port)), timeout=args.timeout)
        sock.settimeout(None)
        f = sock.makefile("rw", encoding="utf-8", newline="\n")
        gw = JsonlGateway(name=args.name, tick_size=args.tick_size, inp=f, out=f)
    else:
        gw = JsonlGateway(name=args.name, tick_size=args.tick_size)
    try:
        n = run_agent(agent, gw)
    finally:
        if sock is not None:
            sock.close()
    print(f"session ended after {n} steps, {gw.errors} malformed message(s)", file=sys.stderr)
    return 0


def _base_asset(symbol: str) -> str:
    """BTCUSDT -> BTC, XBTUSD -> BTC, live_btcusdt.jsonl -> BTC (display only)."""
    s = symbol.split(".")[0].split("_")[-1].upper()
    for quote in ("USDT", "USDC", "USD", "EUR", "GBP", "INR"):
        if s.endswith(quote) and len(s) > len(quote):
            b = s[: -len(quote)]
            return "BTC" if b in ("XBT", "XXBT") else b
    return "units"


def _cmd_paper(args: argparse.Namespace) -> int:
    """Paper-trade the agent on a real exchange's live public order book."""
    import dataclasses as dc
    import time
    from decimal import Decimal

    from yubimm.adapters import run_agent
    from yubimm.adapters.paper import FEEDS, PaperGateway, ReplayFeed
    from yubimm.strategy import AdaptiveMarketMaker, AgentConfig

    base = AgentConfig()
    loss_ticklots = float(Decimal(str(args.max_loss)) / (Decimal(args.tick) * Decimal(args.lot)))
    cfg = dc.replace(base, quote_size=args.quote_size, scale_drawdown=False,
                     risk=dc.replace(base.risk, max_position=args.max_position, max_drawdown=loss_ticklots,
                                     max_order_qty=max(args.quote_size, base.risk.max_order_qty)))
    if args.replay:
        feed = ReplayFeed(args.replay, lot=args.lot)
        steps = args.steps
    else:
        feed = FEEDS[args.exchange](args.symbol) if args.symbol else FEEDS[args.exchange]()
        steps = args.steps or int(args.minutes * 60 / max(args.interval, feed.min_interval))
    rec = open(args.record, "w", encoding="utf-8", newline="\n") if args.record else None
    gw = PaperGateway(feed, tick=args.tick, lot=args.lot, interval=args.interval, steps=steps, record=rec)
    agent = AdaptiveMarketMaker("adaptive", cfg)

    dash = None
    if args.dashboard:
        from yubimm.dashboard import Dashboard
        lot = Decimal(args.lot)
        dash = Dashboard({"exchange": feed.name, "symbol": feed.symbol, "base": _base_asset(feed.symbol),
                          "max_position": float(args.max_position * lot), "max_loss": args.max_loss},
                         port=args.port)
        gw.observers.append(lambda g: dash.record(g, agent))
        url = dash.start()
        print(f"dashboard: {url}", file=sys.stderr)
        if not args.no_browser:
            import webbrowser
            webbrowser.open(url)

    length = f"{steps} steps" if steps else "the whole recording"
    print(f"paper trading on {feed.name} {feed.symbol} for {length} "
          f"(every {gw.interval:g}s); no real orders are sent. Ctrl+C to stop.", file=sys.stderr)
    try:
        run_agent(agent, gw)
    except KeyboardInterrupt:
        print("\nstopped by user", file=sys.stderr)
        gw.finished = True
        if dash:
            dash.record(gw, agent)
    finally:
        if rec:
            rec.close()
    print(gw.summary())
    if dash and not args.no_wait:
        print(f"session over; dashboard still open at {url} (Ctrl+C to quit)", file=sys.stderr)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    if dash:
        dash.close()
    return 0


def _cmd_arena(args: argparse.Namespace) -> int:
    """Several bots trade head-to-head in one book, with a live leaderboard."""
    import time
    from decimal import Decimal
    from pathlib import Path

    from yubimm.adapters.paper import FEEDS, ReplayFeed
    from yubimm.arena import BOTS, ArenaBoard, RealMarket, SimMarket, make_bot, run_arena
    from yubimm.strategy.risk import RiskLimits

    names = [b.strip() for b in args.bots.split(",") if b.strip()]
    if len(names) < 2 or len(set(names)) != len(names) or any(n not in BOTS for n in names):
        print(f"--bots needs 2 or more different names from: {', '.join(BOTS)}", file=sys.stderr)
        return 2
    src = args.market
    if src.startswith("sim:"):
        bots = [make_bot(n, RiskLimits(max_position=args.max_position), size=args.quote_size) for n in names]
        market = SimMarket(src[4:], bots, seed=args.seed, steps=args.steps or 3000)
        interval = 1.0 / args.speed if args.speed > 0 else 0.0
        meta = {"mode": "sim", "max_position": float(args.max_position), "max_position_lots": args.max_position,
                "steps": args.steps or 3000}
    else:
        loss = float(Decimal(str(args.max_loss)) / (Decimal(args.tick) * Decimal(args.lot)))
        limits = RiskLimits(max_position=args.max_position, max_drawdown=loss)
        bots = [make_bot(n, limits, size=args.quote_size, absolute_loss=True) for n in names]
        if src.startswith("replay:"):
            feed = ReplayFeed(src[7:], lot=args.lot)
            steps, interval = args.steps, args.interval
        elif src in FEEDS:
            feed = FEEDS[src](args.symbol) if args.symbol else FEEDS[src]()
            interval = max(args.interval, feed.min_interval)
            steps = args.steps or int(args.minutes * 60 / interval)
        else:
            print("--market must be binance, kraken, replay:<file> or sim:<scenario>", file=sys.stderr)
            return 2
        market = RealMarket(feed, bots, tick=args.tick, lot=args.lot, participation=args.participation,
                            steps=steps, seed=args.seed)
        meta = {"mode": "real", "max_position": float(args.max_position * Decimal(args.lot)),
                "max_position_lots": args.max_position, "symbol": getattr(feed, "symbol", ""),
                "exchange": feed.name}

    board = ArenaBoard(market, bots, meta)
    server = url = None
    if not args.no_dashboard:
        from yubimm.dashboard import serve
        server, url = serve(Path(__file__).with_name("arena.html"), board.snapshot, port=args.port)
        print(f"arena dashboard: {url}", file=sys.stderr)
        if not args.no_browser:
            import webbrowser
            webbrowser.open(url)
    print(f"arena: {', '.join(names)} on {market.label}. Ctrl+C to stop.", file=sys.stderr)
    try:
        run_arena(market, board, interval=interval)
    except KeyboardInterrupt:
        print("\nstopped by user", file=sys.stderr)
        board.close()
    print("final leaderboard:")
    for r in board.board:
        print(f"  {r['rank']}. {r['bot']:<12s} PnL {r['pnl']:+12.2f}   position {r['pos']:+.3f}   "
              f"fills {r['fills']:5d}   max drawdown {r['max_dd']:.2f}")
    if server is not None:
        if not args.no_wait:
            print(f"dashboard still open at {url} (Ctrl+C to quit)", file=sys.stderr)
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
        server.shutdown()
        server.server_close()
    return 0


def _cmd_record(args: argparse.Namespace) -> int:
    """Record the adaptive agent's view of a simulated session in the JSONL wire
    format: a realistic fixture for exercising ``live`` / a tournament harness."""
    from pathlib import Path

    from yubimm.adapters import JsonlGateway
    from yubimm.sim import SCENARIOS, Simulation
    from yubimm.strategy import AdaptiveMarketMaker

    gw = JsonlGateway(name="adaptive")
    agent = AdaptiveMarketMaker("adaptive")
    lines: list[str] = []
    orig = agent.on_step

    def recording(view):
        lines.append(gw.encode_view(view))
        return orig(view)

    agent.on_step = recording  # type: ignore[method-assign]
    Simulation(SCENARIOS[args.scenario].with_steps(args.steps), [agent], args.seed).run()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(lines)} messages to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="yubimm", description="Adversarial market-making agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="evaluate, run the tournament, benchmark, write reports")
    r.add_argument("--seeds", type=int, default=8)
    r.add_argument("--steps", type=int, default=3000)
    r.add_argument("--scenarios", default="", help="comma-separated subset")
    r.add_argument("--workers", type=int, default=0)
    r.add_argument("--out", default="results")
    r.add_argument("--quick", action="store_true")
    r.set_defaults(fn=_cmd_run)
    lv = sub.add_parser("live", help="trade over JSONL on stdin/stdout")
    lv.add_argument("--name", default="adaptive")
    lv.add_argument("--tick-size", default="0.01")
    lv.add_argument("--connect", default="", help="host:port of a TCP JSONL server (default: stdin/stdout)")
    lv.add_argument("--timeout", type=float, default=10.0, help="TCP connect timeout, seconds")
    lv.add_argument("--max-position", type=int, default=50, help="set to the venue's position limit")
    lv.add_argument("--quote-size", type=int, default=5)
    lv.set_defaults(fn=_cmd_live)
    pp = sub.add_parser("paper", help="paper-trade on a real exchange's live order book (no real orders)")
    pp.add_argument("--exchange", default="binance", choices=["binance", "kraken"])
    pp.add_argument("--symbol", default="", help="default BTCUSDT (binance) / XBTUSD (kraken)")
    pp.add_argument("--tick", default="1", help="our price grid in quote currency (default 1.0)")
    pp.add_argument("--lot", default="0.001", help="size of one lot in base currency (default 0.001)")
    pp.add_argument("--interval", type=float, default=1.0, help="seconds between market snapshots")
    pp.add_argument("--minutes", type=float, default=5.0)
    pp.add_argument("--steps", type=int, default=0, help="overrides --minutes")
    pp.add_argument("--max-position", type=int, default=50, help="in lots")
    pp.add_argument("--quote-size", type=int, default=5, help="in lots")
    pp.add_argument("--max-loss", type=float, default=25.0,
                    help="drawdown (quote currency) that trips the reduce-only kill switch")
    pp.add_argument("--record", default="", help="also save the session as JSONL for later replay")
    pp.add_argument("--replay", default="", help="replay a --record file instead of a live feed (offline demo)")
    pp.add_argument("--dashboard", action="store_true", help="open a live dashboard in the browser")
    pp.add_argument("--port", type=int, default=8765, help="dashboard port (127.0.0.1 only)")
    pp.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    pp.add_argument("--no-wait", action="store_true", help="exit when the session ends (no dashboard hold)")
    pp.set_defaults(fn=_cmd_paper)
    ar = sub.add_parser("arena", help="several bots trade head-to-head in one book, with a live leaderboard")
    ar.add_argument("--market", default="binance",
                    help="binance | kraken | replay:<file> | sim:<scenario> (default binance)")
    ar.add_argument("--bots", default="adaptive,avellaneda,naive,penny,naive_tight",
                    help="comma-separated; two names make a head-to-head final")
    ar.add_argument("--minutes", type=float, default=10.0, help="live markets only")
    ar.add_argument("--steps", type=int, default=0, help="overrides --minutes; sim default 3000")
    ar.add_argument("--speed", type=float, default=10.0, help="sim steps per second (0 = as fast as possible)")
    ar.add_argument("--interval", type=float, default=1.0, help="seconds between live snapshots")
    ar.add_argument("--participation", type=float, default=0.05,
                    help="share of the real book and real trades copied into the arena")
    ar.add_argument("--symbol", default="")
    ar.add_argument("--tick", default="1")
    ar.add_argument("--lot", default="0.001")
    ar.add_argument("--seed", type=int, default=7)
    ar.add_argument("--max-position", type=int, default=50, help="in lots, same for every bot")
    ar.add_argument("--quote-size", type=int, default=5, help="in lots, same for every bot")
    ar.add_argument("--max-loss", type=float, default=25.0, help="live markets: kill-switch drawdown in quote currency")
    ar.add_argument("--port", type=int, default=8766)
    ar.add_argument("--no-dashboard", action="store_true")
    ar.add_argument("--no-browser", action="store_true")
    ar.add_argument("--no-wait", action="store_true", help="exit when the match ends")
    ar.set_defaults(fn=_cmd_arena)
    rc = sub.add_parser("record", help="record a simulated session as JSONL wire messages")
    rc.add_argument("--scenario", default="jumps", choices=list(SCENARIOS))
    rc.add_argument("--steps", type=int, default=300)
    rc.add_argument("--seed", type=int, default=42)
    rc.add_argument("--out", default="examples/session.jsonl")
    rc.set_defaults(fn=_cmd_record)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
