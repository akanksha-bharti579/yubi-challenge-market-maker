"""Render results as JSON, Markdown and a self-contained HTML dashboard
(inline SVG, no JavaScript, no external assets: opens offline anywhere)."""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

from yubimm.sim.scenarios import SCENARIOS

COLORS = {"adaptive": "#2563eb", "avellaneda": "#d97706", "naive": "#9ca3af",
          "naive_tight": "#a855f7", "penny": "#059669"}


def _f(x: float, nd: int = 0) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:,.{nd}f}"


def _p(p: float) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


# ------------------------------------------------------------- markdown ---


def to_markdown(res: dict) -> str:
    ev, tn, bench, meta = res["evaluation"], res["tournament"], res["benchmark"], res["meta"]
    L = ["# Yubi Market-Making Agent: Evaluation Report", "",
         f"Held-out seeds {ev['seeds'][0]}..{ev['seeds'][-1]} ({len(ev['seeds'])}/scenario), "
         f"{ev['steps']} steps/episode, runtime {meta['runtime_s']:.1f}s on {meta['workers']} worker(s). "
         "PnL in tick-lots, marked at the hidden true value.", ""]
    L += ["## Invariants", "",
          f"* Crossed-book events: **{ev['crossed_book_events']}**",
          f"* Worst |position| of adaptive agent over all runs: **{meta['adaptive_worst_pos']}** (limit {meta['position_limit']})",
          "* Cash and position conservation asserted every episode (strict mode).", ""]
    L += ["## Isolated backtests (mean +- 95% CI)", "",
          "| scenario | strategy | PnL | Sharpe | max DD | mean abs pos | adverse sel./lot | p50/p99 us |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for sc, d in ev["table"].items():
        for s in ("adaptive", "avellaneda", "naive"):
            r = d[s]
            L.append(f"| {sc} | {s} | {_f(r['pnl']['mean'])} +- {_f(r['pnl']['ci95'])} | "
                     f"{_f(r['sharpe']['mean'], 2)} | {_f(r['max_drawdown']['mean'])} | "
                     f"{_f(r['mean_abs_pos']['mean'], 1)} | {_f(r['adverse_selection_50']['mean'], 2)} | "
                     f"{_f(r['latency_p50_us']['mean'], 0)}/{_f(r['latency_p99_us']['mean'], 0)} |")
    L += ["", "## Paired tests: adaptive minus baseline (same seeds => same market path)", "",
          "| scenario | vs | mean dPnL | t | p | win rate |", "|---|---|---:|---:|---:|---:|"]
    for sc, d in ev["table"].items():
        for base in ("avellaneda", "naive"):
            t = d[f"adaptive_vs_{base}"]["pnl"]
            L.append(f"| {sc} | {base} | {_f(t['mean_diff'])} | {_f(t['t'], 2)} | {_p(t['p'])} | {t['win_rate']:.0%} |")
    for base, t in ev["pooled"].items():
        L.append(f"| **pooled** | {base} | {_f(t['pnl']['mean_diff'])} | {_f(t['pnl']['t'], 2)} | {_p(t['pnl']['p'])} | {t['pnl']['win_rate']:.0%} |")
    L += ["", "## Tournament (all agents in one book)", "",
          "| rank | agent | mean PnL | Sharpe | avg rank | wins | max abs pos |", "|---:|---|---:|---:|---:|---:|---:|"]
    for i, b in enumerate(tn["leaderboard"], 1):
        L.append(f"| {i} | {b['agent']} | {_f(b['pnl']['mean'])} +- {_f(b['pnl']['ci95'])} | {_f(b['sharpe']['mean'], 2)} | "
                 f"{b['avg_rank']:.2f} | {b['wins']}/{b['matches']} | {b['max_abs_pos']} |")
    gen = res.get("generalisation")
    if gen:
        L += ["", "## Generalisation to unseen price scales", "",
              f"Scenarios {', '.join(gen['scenarios'])} re-expressed with every price parameter x k "
              f"(seeds {gen['seeds'][0]}..{gen['seeds'][-1]}, {gen['steps']} steps). PnL / k = comparable units.", "",
              "| scale | adaptive | avellaneda | naive |", "|---|---:|---:|---:|"]
        for k, d in gen["table"].items():
            L.append(f"| {k} | " + " | ".join(f"{_f(d[n]['pnl']['mean'])} +- {_f(d[n]['pnl']['ci95'])}" for n in ("adaptive", "avellaneda", "naive")) + " |")
    L += ["", "## Engine benchmark", "",
          f"* {bench['orders']:,} random orders in {bench['seconds']:.2f}s -> "
          f"**{bench['orders_per_sec']:,.0f} orders/s** ({bench['us_per_order']:.2f} us/order, pure Python)", ""]
    return "\n".join(L)


# ----------------------------------------------------------------- html ---


def _svg_lines(series: dict[str, list[float]], w: int = 340, h: int = 150, zero: bool = True) -> str:
    vals = [v for s in series.values() for v in s]
    if not vals:
        return ""
    lo, hi = min(vals + ([0.0] if zero else [])), max(vals + ([0.0] if zero else []))
    if hi - lo < 1e-9:
        hi = lo + 1
    pad = 6

    def pt(i: int, n: int, v: float) -> str:
        x = pad + (w - 2 * pad) * i / max(1, n - 1)
        y = pad + (h - 2 * pad) * (1 - (v - lo) / (hi - lo))
        return f"{x:.1f},{y:.1f}"

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img">']
    if zero and lo < 0 < hi:
        y0 = pad + (h - 2 * pad) * (1 - (0 - lo) / (hi - lo))
        parts.append(f'<line x1="{pad}" x2="{w - pad}" y1="{y0:.1f}" y2="{y0:.1f}" class="zero"/>')
    for name, s in series.items():
        pts = " ".join(pt(i, len(s), v) for i, v in enumerate(s))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{COLORS.get(name, "#111")}" '
                     f'stroke-width="{2.2 if name == "adaptive" else 1.4}"/>')
    parts.append(f'<text x="{w - pad}" y="14" class="ax" text-anchor="end">{_f(hi)}</text>')
    parts.append(f'<text x="{w - pad}" y="{h - 8}" class="ax" text-anchor="end">{_f(lo)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _legend(names) -> str:
    return "".join(f'<span class="lg"><i style="background:{COLORS.get(n, "#111")}"></i>{html.escape(n)}</span>' for n in names)


def to_html(res: dict) -> str:
    ev, tn, bench, meta = res["evaluation"], res["tournament"], res["benchmark"], res["meta"]
    pooled = ev["pooled"]["avellaneda"]["pnl"]
    pooled_n = ev["pooled"]["naive"]["pnl"]
    leader = tn["leaderboard"][0]["agent"] if tn["leaderboard"] else "n/a"
    ours = next((i for i, b in enumerate(tn["leaderboard"], 1) if b["agent"] == "adaptive"), None)
    kpis = [
        ("Edge vs Avellaneda-Stoikov", f"{_f(pooled['mean_diff'])}", f"PnL per episode, p={_p(pooled['p'])}, wins {pooled['win_rate']:.0%}"),
        ("Edge vs naive MM", f"{_f(pooled_n['mean_diff'])}", f"PnL per episode, p={_p(pooled_n['p'])}, wins {pooled_n['win_rate']:.0%}"),
        ("Tournament", f"#{ours}" if ours else "n/a", f"of {len(tn['leaderboard'])} agents (leader: {leader})"),
        ("Invariant breaches", f"{ev['crossed_book_events']}", f"worst |pos| {meta['adaptive_worst_pos']} / limit {meta['position_limit']}"),
        ("Engine throughput", f"{bench['orders_per_sec'] / 1e3:,.0f}k/s", f"{bench['us_per_order']:.1f} us per order, pure Python"),
    ]
    k_html = "".join(f'<div class="kpi"><div class="kl">{html.escape(a)}</div><div class="kv">{b}</div><div class="ks">{html.escape(c)}</div></div>' for a, b, c in kpis)

    cards = []
    for sc, cv in ev["curves"].items():
        eq = {n: cv[n]["equity"] for n in ("naive", "avellaneda", "adaptive") if n in cv}
        pos = {n: cv[n]["position"] for n in ("naive", "avellaneda", "adaptive") if n in cv}
        d = ev["table"][sc]
        t = d["adaptive_vs_avellaneda"]["pnl"]
        desc = SCENARIOS[sc].description if sc in SCENARIOS else ""
        rows = "".join(
            f"<tr><td><i class='dot' style='background:{COLORS[s]}'></i>{s}</td><td>{_f(d[s]['pnl']['mean'])}</td>"
            f"<td>&plusmn;{_f(d[s]['pnl']['ci95'])}</td><td>{_f(d[s]['sharpe']['mean'], 2)}</td>"
            f"<td>{_f(d[s]['mean_abs_pos']['mean'], 1)}</td></tr>" for s in ("adaptive", "avellaneda", "naive"))
        cards.append(
            f'<section class="card"><h3>{html.escape(sc)}</h3><p class="desc">{html.escape(desc)}</p>'
            f'<div class="lbl">Equity, seed {ev["seeds"][0]}</div>{_svg_lines(eq)}'
            f'<div class="lbl">Inventory</div>{_svg_lines(pos, h=80)}'
            f'<table><thead><tr><th></th><th>PnL</th><th>95% CI</th><th>Sharpe</th><th>|pos|</th></tr></thead><tbody>{rows}</tbody></table>'
            f'<p class="sig">vs Avellaneda: {_f(t["mean_diff"])} per episode, p={_p(t["p"])}</p></section>')

    mx = max((abs(b["pnl"]["mean"]) for b in tn["leaderboard"]), default=1) or 1
    bars = "".join(
        f'<div class="bar"><span class="bn">{i}. {html.escape(b["agent"])}</span>'
        f'<span class="bt"><span class="bf" style="width:{max(0, b["pnl"]["mean"]) / mx * 100:.1f}%;background:{COLORS.get(b["agent"], "#111")}"></span></span>'
        f'<span class="bv">{_f(b["pnl"]["mean"])}</span><span class="bx">rank {b["avg_rank"]:.2f} &middot; {b["wins"]}/{b["matches"]} wins</span></div>'
        for i, b in enumerate(tn["leaderboard"], 1))

    gen = res.get("generalisation")
    gen_html = ""
    if gen:
        rows = "".join(
            f"<tr><td>{html.escape(k)}</td>" + "".join(
                f"<td>{_f(d[n]['pnl']['mean'])}</td>" for n in ("adaptive", "avellaneda", "naive")) + "</tr>"
            for k, d in gen["table"].items())
        gen_html = (f'<h2>Generalisation to unseen price scales</h2><div class="board">'
                    f'<p class="desc">Same markets with every price parameter multiplied by k (an unknown venue&rsquo;s tick size / price level). '
                    f'PnL divided by k. Static-parameter models break; the agent self-calibrates from the first observed spread.</p>'
                    f'<table><thead><tr><th>scale</th><th>adaptive</th><th>avellaneda</th><th>naive</th></tr></thead><tbody>{rows}</tbody></table></div>')

    css = """
    :root{--fg:#0f172a;--mut:#64748b;--bd:#e2e8f0;--bg:#f8fafc}
    *{box-sizing:border-box}body{margin:0;font:14px/1.45 ui-sans-serif,system-ui,-apple-system,Segoe UI,sans-serif;color:var(--fg);background:var(--bg)}
    header{padding:28px 32px 8px}h1{margin:0;font-size:22px}header p{margin:4px 0 0;color:var(--mut)}
    main{padding:8px 32px 40px}h2{font-size:15px;margin:28px 0 10px;text-transform:uppercase;letter-spacing:.06em;color:var(--mut)}
    .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px}
    .kpi{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:14px}
    .kl{color:var(--mut);font-size:12px}.kv{font-size:24px;font-weight:650;margin:2px 0;font-variant-numeric:tabular-nums}.ks{color:var(--mut);font-size:12px}
    .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:14px}
    .card{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:14px}
    .card h3{margin:0;font-size:15px}.desc{margin:2px 0 8px;color:var(--mut);font-size:12px;min-height:32px}
    .lbl{font-size:11px;color:var(--mut);margin-top:6px}
    table{width:100%;border-collapse:collapse;margin-top:8px;font-variant-numeric:tabular-nums;font-size:12.5px}
    th,td{padding:3px 4px;text-align:right;border-bottom:1px solid var(--bd)}th:first-child,td:first-child{text-align:left}
    th{color:var(--mut);font-weight:500}.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:6px}
    .sig{margin:8px 0 0;font-size:12px;color:var(--mut)}
    svg .zero{stroke:#cbd5e1;stroke-dasharray:3 3}svg .ax{font-size:10px;fill:#94a3b8}
    .legend{margin:6px 0 12px}.lg{margin-right:14px;font-size:12px;color:var(--mut)}.lg i{display:inline-block;width:14px;height:3px;margin-right:6px;vertical-align:middle}
    .board{background:#fff;border:1px solid var(--bd);border-radius:10px;padding:14px}
    .bar{display:grid;grid-template-columns:150px 1fr 90px 170px;gap:10px;align-items:center;padding:5px 0}
    .bt{background:#f1f5f9;border-radius:4px;height:14px;overflow:hidden}.bf{display:block;height:100%}
    .bv{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}.bx{color:var(--mut);font-size:12px}
    """
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Yubi Market-Making Agent: Evaluation</title><style>{css}</style></head><body>
<header><h1>Adversarial Market-Making Agent: Evaluation</h1>
<p>Held-out seeds {ev['seeds'][0]}&ndash;{ev['seeds'][-1]} &middot; {ev['steps']} steps/episode &middot; {len(ev['table'])} adversarial scenarios &middot; PnL in tick-lots marked at the hidden true value &middot; generated in {meta['runtime_s']:.1f}s</p></header>
<main><div class="kpis">{k_html}</div>
<h2>Head-to-head tournament (shared order book)</h2><div class="board">{bars}</div>
{gen_html}
<h2>Isolated backtests by scenario</h2><div class="legend">{_legend(['adaptive', 'avellaneda', 'naive'])}</div>
<div class="grid">{''.join(cards)}</div></main></body></html>"""


def write_all(res: dict, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / "results.json", "md": out / "REPORT.md", "html": out / "report.html"}
    slim = json.loads(json.dumps(res, default=float))
    slim["evaluation"].pop("curves", None)
    paths["json"].write_text(json.dumps(slim, indent=2), encoding="utf-8")
    paths["md"].write_text(to_markdown(res), encoding="utf-8")
    paths["html"].write_text(to_html(res), encoding="utf-8")
    return paths
