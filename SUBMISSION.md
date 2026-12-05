**Submission Header:** Problem 3: Adversarial Market-Making Agent
**Candidate Name:** Akanksha Bharti
**Institution & Roll Identifier:** Vellore Institute of Technology, Vellore | 23BCE0257
**GitHub Repository Link:** https://github.com/akanksha-bharti579/yubi-challenge-market-maker
**Target Commit Hash:** b6b4fe9b15c35ed543dbe31704926d0f099bbf1c

## 1. Problem Definition
A market maker earns the spread from uninformed flow and loses it to informed traders, stale-quote snipers, trends and rival bots. The tournament's API, tick size and opponents are unknown. Aim: the best risk-adjusted PnL within hard risk limits.

## 2. Solution Approach with usecase
`make run` runs the invariant suite, backtests 7 adversarial scenarios on held-out seeds, plays a 5-bot shared-book tournament, tests unseen price scales and writes `results/report.html`.

Live, it connects via a schema-tolerant SDK (`MarketMakerBot.on_update(dict)`) or JSON lines over stdio or TCP. `yubimm paper` paper-trades a real exchange's live book.

Backtests use a simulator because scoring adverse selection needs the true price.

## 3. User Interface Design
An offline HTML report, a live paper-trading dashboard, and `yubimm arena`: bots trade head-to-head in one book on live Binance or simulated data, with a live leaderboard.

## 4. System Architecture & Technical Approach
* Quotes use the GLFT closed form (Guéant 2017): `δ = c₁ + Δσc₂/2 ± qσc₂`, with fills arriving at rate `A·e^{−κδ}`.
* σ is `1.4826·median|Δₖf|/√k`, which ignores jumps and book noise. A and κ come from a log-linear fit of our fill rates, shrunk toward priors. Toxicity, the post-fill drift `s·(f_{t+h}−f_t)` per side, widens that side's spread.
* A move over 6× the one-step RMS widens quotes (shock guard).
* An EWMA tracks how often rivals out-quote us within one step. Against slow liquidity the agent improves the touch down to an edge floor; against fast undercutters it backs off and pulls a toxic side.
* Priors rescale to the first observed spread, so any tick size works.
* Engine: FIFO deques, lazy heaps, O(1) cancels, integer-exact accounting.

## 5. Invariants, Concurrency & Edge Conditions
A risk gate sits between strategy and exchange:
* G1, worst-case inventory: `pos + Σbids ≤ Q` and `pos − Σasks ≥ −Q`, so the limit holds even if every order fills.
* G2, no self-crossing (plus exchange STP).
* G3, price band and size limits.
* G4, a per-step action limit (cancels first).
* G5, a drawdown kill switch: reduce-only, cancelling orders that add exposure.

Exchange-wide, the book never crosses, nothing over-fills, cash and positions sum to zero. Concurrency: one deterministic trading thread; dashboards read locked snapshots and never block it. The 84 tests include hypothesis fuzzing, 25 random markets, 3 message schemas, a malicious state string, empty and one-sided books, sweeps, crashes, spoofing and deterministic replay.

## 6. Empirical Benchmarks & Performance Metrics
Setup: 3000-step episodes, 8 held-out seeds per scenario (tuned on seeds 0, 1, 2), PnL in tick-lots at the hidden true value, Python 3.12.

| scenario | adaptive | Avellaneda | naive |
|---|---:|---:|---:|
| calm | 21,104 | 17,481 | 14,344 |
| toxic | 17,687 | 14,462 | 7,004 |
| jumps | 5,536 | −383 | −2,034 |
| flash_crash | 18,365 | 13,066 | 7,610 |

Pooled, the agent beats Avellaneda by 4,292 per episode (t=23.4, wins 100%, p<0.001 in all 7 scenarios) and naive by 9,443. It ranks 1st of 5 in the tournament, penny-jumper included (14 of 28 wins). At unseen price scales ×3 and ×10 it makes 9.6k and 7.1k; Avellaneda loses 2.8k and 7.2k. The engine runs about 150k to 200k orders/s; decisions take about 100 µs (p50).

Ablation (dev seeds, 7-scenario total): learned A/κ +18.6k; opponent-aware posture +10.8k; mid instead of microprice +3.2k (imbalance is noise/spoofing); toxicity widening +2.3k; shock guard about neutral (+0.5k in jumps), kept as tail insurance.

One-on-one, a pure penny-jumper out-earns the agent, which declines the price war: every variant that fought lost more.

## 7. Trade-Off Analysis & Scalability Limits
Pure Python suits simulation, not a real venue. At 10× load the single-threaded loop is the bottleneck; I would port the book and gate to Rust behind the same `Gateway`, with one process per instrument and a shared risk aggregator.

## 8. AI Assistance Audit Log
Tool: Claude Code (Claude Opus 5.5). Each flaw was caught by telemetry or a test.
1. Fair value blended toward trade VWAP inflated σ 2–3×. Fix: median σ, no blend.
2. Toxicity included the captured spread, so it never fired. Fix: score post-fill drift only.
3. After jumps, toxicity spiralled (11 fills/500 steps). Fix: winsorise and time-decay markouts.
4. Fair value stayed stale after a sweep, so the agent was sniped again. Fix: use the last trade.
5. A hypothesis counterexample showed resting orders surviving the kill switch. Fix: the gate cancels them.
6. GLFT ignored rivals; behind a penny-jumper the agent got only toxic sweeps. Fix: a rivalry detector.
