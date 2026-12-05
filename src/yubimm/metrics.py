"""Performance metrics and statistics (stdlib only).

Sharpe here is the *episode* information ratio of per-step PnL increments,
mean/std * sqrt(n_steps): it is scale-free and comparable across scenarios,
and deliberately not annualised (the simulator's step has no calendar meaning).
"""

from __future__ import annotations

import math
import statistics as st

from yubimm.sim.market import AgentTrace


def _pct(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    i = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[i]


def summarize(trace: AgentTrace, fundamental: list[float]) -> dict:
    eq = trace.equity
    incs = [eq[0]] + [eq[i] - eq[i - 1] for i in range(1, len(eq))]
    sd = st.pstdev(incs) if len(incs) > 1 else 0.0
    sharpe = (st.fmean(incs) / sd * math.sqrt(len(incs))) if sd > 0 else 0.0
    peak, mdd = 0.0, 0.0
    for e in eq:
        peak = max(peak, e)
        mdd = max(mdd, peak - e)
    n = len(fundamental)
    cap, mk = 0.0, {1: 0.0, 10: 0.0, 50: 0.0}
    lots = 0
    for f in trace.fills:
        side = f.side_for(trace.name)
        if side is None:
            continue
        s = side.sign
        lots += f.qty
        cap += s * (fundamental[f.step] - f.price) * f.qty
        for h in mk:
            mk[h] += s * (fundamental[min(f.step + h, n - 1)] - f.price) * f.qty
    per_lot = (lambda x: x / lots) if lots else (lambda x: 0.0)
    lat = sorted(trace.latency_ns)
    return {
        "pnl": eq[-1] if eq else 0.0,
        "sharpe": sharpe,
        "max_drawdown": mdd,
        "mean_abs_pos": st.fmean(abs(p) for p in trace.position) if trace.position else 0.0,
        "max_abs_pos": max((abs(p) for p in trace.position), default=0),
        "fills": len(trace.fills),
        "volume": lots,
        "edge_at_fill": per_lot(cap),           # spread captured vs true value, per lot
        "markout_1": per_lot(mk[1]),
        "markout_10": per_lot(mk[10]),
        "markout_50": per_lot(mk[50]),
        "adverse_selection_50": per_lot(cap - mk[50]),  # edge lost to post-fill drift
        "latency_p50_us": _pct(lat, 0.50) / 1e3,
        "latency_p99_us": _pct(lat, 0.99) / 1e3,
        "latency_max_us": (lat[-1] / 1e3) if lat else float("nan"),
        "rejects": trace.rejects,
        "kill_events": trace.kill_events,
    }


# ------------------------------------------------------------ statistics ---


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularised incomplete beta (Numerical Recipes)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e300
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, dof: int) -> float:
    """Exact two-sided p-value of Student's t via the incomplete beta function."""
    if dof <= 0 or math.isnan(t):
        return float("nan")
    return _betai(0.5 * dof, 0.5, dof / (dof + t * t))


def t_crit_95(dof: int) -> float:
    """Two-sided 95% critical value by bisection on the exact p-value."""
    lo, hi = 0.0, 50.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if t_two_sided_p(mid, dof) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def mean_ci(xs: list[float]) -> dict:
    n = len(xs)
    m = st.fmean(xs) if xs else float("nan")
    if n < 2:
        return {"mean": m, "std": 0.0, "ci95": 0.0, "n": n}
    s = st.stdev(xs)
    return {"mean": m, "std": s, "ci95": t_crit_95(n - 1) * s / math.sqrt(n), "n": n}


def paired_test(a: list[float], b: list[float]) -> dict:
    """Paired t-test of a - b (same seeds => same market path for both)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n < 2:
        return {"mean_diff": d[0] if d else float("nan"), "t": float("nan"), "p": float("nan"), "n": n, "win_rate": float("nan")}
    m, s = st.fmean(d), st.stdev(d)
    t = m / (s / math.sqrt(n)) if s > 0 else (math.inf if m > 0 else -math.inf if m < 0 else 0.0)
    p = t_two_sided_p(t, n - 1) if math.isfinite(t) else 0.0
    return {"mean_diff": m, "t": t, "p": p, "n": n, "win_rate": sum(x > 0 for x in d) / n}
