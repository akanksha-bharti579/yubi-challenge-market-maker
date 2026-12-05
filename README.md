# Adversarial market-making agent (Yubi challenge, problem 3)

A market-making agent that quotes both sides of an order book and tries to lose as
little as possible to informed traders, latency snipers and trends. The repo also
contains the matching engine and adversarial simulator it is tested on, the
statistics used to compare it with two baseline market makers, and an invariant
test suite.

The agent uses only the Python standard library. The tests need two pinned
packages, pytest and hypothesis.

## In plain words

A market maker is a trader who always offers to buy a little below the current price
and to sell a little above it. When one person sells to it and another buys from it,
it keeps the difference. The danger is trading with someone who knows better: a
trader who already knows the price is about to jump buys from you just before it
does, and you lose. That is what "adverse selection" and "toxic order flow" mean in
the problem title.

This project is a bot that does that job and protects itself:

* It offers a buy price and a sell price around its own estimate of the fair price.
* After every trade it checks whether the price then moved against it. If one side
  keeps losing, it moves that price further away.
* When the price jumps suddenly, it moves both prices away until things calm down.
* If a rival keeps beating its price by one step, it stops fighting instead of
  starting a price war that only loses money.
* It keeps what it holds small, and a safety stop blocks new risk once it has lost a
  set amount.

To show that this works, the project includes a simulated market full of tricky
traders (ones who know where the price is going, fast snipers, trend followers, fake
orders), a way to run the bot on live Bitcoin prices with pretend money, and an arena
where several bots compete in the same market with a live scoreboard in the browser:

```bash
python -m yubimm arena          # 5 bots, live Bitcoin prices, opens the scoreboard
```

## Running it

```bash
make run
```

This builds the Docker image, runs the 84 tests and then the full evaluation. It
writes `results/REPORT.md`, `results/report.html` (an offline report page) and
`results/results.json`. A full run takes about 110 s on one core and about 45 s on 8.

Without `make`:

```bash
docker build -t yubi-mm:1.0.0 . && docker run --rm -v "$PWD/results:/app/results" yubi-mm:1.0.0
```

Without Docker (Python 3.12 or 3.13, both tested):

```bash
python -m venv .venv && .venv/bin/pip install --no-deps -r requirements-test.txt
PYTHONPATH=src python -m pytest -q          # invariant suite
PYTHONPATH=src python -m yubimm run         # evaluation + tournament + reports
PYTHONPATH=src python -m yubimm run --quick # about 10 s smoke run
```

In Windows PowerShell, set the path with `$env:PYTHONPATH="src"` first.

## Architecture

```
                 +------------------------- MarketView (book, tape, own fills/orders) -------------------------+
                 |                                                                                             v
+----------------+----------+      +---------------------------------------------------------------------------+
|Venue                      |      |AdaptiveMarketMaker.on_step   (pure: view + O(1) state -> actions)         |
| sim:  Exchange + OrderBook|      | 0 calibrate    rescale priors to the venue's spread (any tick size)       |
| live: Gateway (JSONL, TCP,|      | 1 fair value   external mid (own quotes removed), last trade after sweep  |
|       SDK or paper feed)  |      | 2 estimators   robust sigma | flow imbalance | markout toxicity | A,kappa |
+----------------+----------+      | 3 shock guard  |df| > 6*step_rms -> wider/smaller quotes for 6 steps      |
                 ^                 | 4 GLFT         half-spread + inventory skew (closed form)                 |
                 |                 | 5 quotes       toxicity-widened, post-only clamp, opportunistic IOC take  |
                 |                 | 5b rivals      out-quote slow liquidity, back off from fast undercutters  |
                 |                 |                (detector: how often we are overtaken at the touch)        |
                 |                 | 6 RiskGate     G1 worst-case inventory, G2 no self-cross, G3 fat-finger,  |
                 |                 |                G4 rate limit, G5 drawdown kill switch (reduce-only)       |
                 +- actions -------+---------------------------------------------------------------------------+
```

The strategy proposes orders and `RiskGate.filter` decides which of them go out. The
gate enforces the hard limits whatever the strategy asks for, and the property tests
fuzz it with arbitrary action lists.

Prices are integer ticks and sizes are integer lots, so cash is an exact integer.
`Decimal` appears only where prices enter or leave the program.

The agent sees a `MarketView` and returns a list of actions. Connecting it to a new
venue means writing one `Gateway`; the strategy code stays the same.

```
src/yubimm/
  types.py              value types: Side, Order, Fill, MarketView, actions
  engine/book.py        price-time priority LOB, heap+deque levels, O(1) lazy cancel, STP
  engine/exchange.py    order ids, exact accounting, anonymous public tape, private fills
  strategy/agent.py     AdaptiveMarketMaker (the submission)
  strategy/glft.py      Gueant-Lehalle-Fernandez-Tapia closed-form quotes
  strategy/estimators.py robust vol, flow imbalance, markout toxicity, fill-intensity fit
  strategy/risk.py      RiskGate (G1-G5)
  strategy/baselines.py naive and static Avellaneda-Stoikov benchmarks
  sim/                  hidden fundamental, adversaries, 7 scenarios, event loop
  adapters/             Gateway protocol + JSONL gateway (stdin/stdout or TCP)
                        + paper.py: live public feed (Binance/Kraken) with paper fills
  dashboard.py/.html    live browser dashboard for paper sessions (stdlib HTTP, localhost)
  arena.py/.html        several bots in one book on real or simulated data, live leaderboard
  api.py                schema-tolerant SDK for an unknown venue (tick auto-detect, state save/load)
  backtest.py metrics.py report.py cli.py
tests/                  unit, property-based (hypothesis), system and adversarial tests
```

## Scenarios

| scenario | what attacks the market maker |
|---|---|
| calm | baseline: mostly uninformed flow |
| volatile | Markov volatility regimes (0.8 to 2.5 ticks per step) |
| toxic | informed traders who know the price 20 steps ahead |
| jumps | Poisson jumps plus a latency-advantaged sniper that picks off stale quotes |
| trend | persistent drift and momentum traders, so inventory piles up on one side |
| spoof | fake walls that drag the microprice, then trades the other way |
| flash_crash | a 120-tick crash in 40 steps with informed selling, then a partial rebound |

The agent never sees the true value. The informed traders, the sniper and the final
mark-to-market do, so PnL is measured against the true value.

## Results

Held-out seeds 1000 to 1007. Parameters were tuned on seeds 0 to 2 only.

| | value |
|---|---|
| adaptive vs static Avellaneda-Stoikov | +4,292 PnL/episode, paired t=23.4, p<1e-29, wins 100%; significant in all 7 scenarios |
| adaptive vs naive symmetric MM | +9,443 PnL/episode, t=13.6, p<1e-18, wins 96% |
| shared-book tournament (5 agents incl. a penny-jumper, 28 matches) | rank 1 (avg rank 1.64, 14 wins) |
| unseen price scales (x0.5, x3, x10) | profitable at every scale; the static models lose money at x3 and x10 |
| invariant breaches | 0 crossed books, worst position 45 (limit 50) |
| matching engine | about 150k to 200k orders/s in pure Python |
| agent decision latency | p50 about 100 us, p99 about 1 ms |

The full tables are in `results/REPORT.md`.

One weakness: one-on-one against a pure penny-jumper (a bot that always quotes one
tick better than the best price), the penny-jumper makes more in this simulator,
because it gets all the small uninformed orders. The agent detects it and stops
competing for the touch. Every variant tested that fought the price war lost more,
the agent included. With several bots in the market the penny-jumpers undercut each
other and the agent ranks first.

## Tournament integration (bonus track)

The tournament API was not published, so there are three ways to connect the agent,
and none of them changes the strategy.

### Python SDK

For a harness that calls your code with a market snapshot:

```python
from yubimm.api import MarketMakerBot
bot = MarketMakerBot(max_position=50)     # set to the venue's limit; tick size auto-detected
orders = bot.on_update(snapshot)          # call on every market update
```

It accepts the common snapshot shapes:
* books as `[[price, qty]]`, `[{"price","size"}]` or `{price: qty}`, under `bids/asks`, `buy_orders/sell_orders` and similar keys, optionally nested per symbol;
* top-of-book fields only;
* trades with or without an aggressor side (Lee-Ready inference when it is missing);
* venues that do or do not report open orders.

It returns plain dicts (`type/side/price/qty/quantity/tif/client_order_id`). A harness
that keeps nothing between calls can use `orders, state = yubimm.api.decide(snapshot, state)`.
The state string is loaded with a restricted unpickler, so a tampered string cannot
run code.

### JSON lines over stdin/stdout or TCP

The message format is documented in `src/yubimm/adapters/jsonl.py`.

```bash
PYTHONPATH=src python -m yubimm live < examples/session.jsonl      # stdin/stdout
PYTHONPATH=src python -m yubimm live --connect 127.0.0.1:9000 \
    --max-position 50 --quote-size 5                               # TCP
```

### Your own gateway

For any other transport, implement `recv()` (returns a `MarketView`) and
`send(actions)` from `adapters/base.py`.

A malformed message gets an empty action list back and the agent keeps going, so it
stays in lock-step with the venue. If the venue publishes a position limit, pass it
with `--max-position` or `max_position=`.

## Live market data (paper trading)

`yubimm paper` runs the agent against a real exchange's live order book, using the
public market-data endpoints of Binance or Kraken. These need no account or API key.
No order is sent to the exchange: the agent's quotes are virtual and fill against the
real trades.

```bash
PYTHONPATH=src python -m yubimm paper --dashboard           # Binance BTCUSDT, 5 min, live dashboard
PYTHONPATH=src python -m yubimm paper --exchange kraken --minutes 10 --max-loss 25
PYTHONPATH=src python -m yubimm paper --record live.jsonl   # also save it for replay
PYTHONPATH=src python -m yubimm paper --replay examples/live_btcusdt.jsonl --dashboard  # offline demo
```

The terminal shows one status line per step and a summary at the end with fills,
final position, PnL marked to mid and max drawdown.

`--dashboard` opens `http://127.0.0.1:8765/`, served by the standard library on
localhost. It refreshes every second. The top row shows PnL, position against its
limit, fill count, quoted spread, volatility, the risk state (normal, shock guard or
reduce-only) and whether each side is competing with rivals or backing off. Below are
charts of the real mid with the agent's quotes and fills, position against its limit,
and PnL against the kill-switch level, then a table of recent fills. Hover over a
chart, or focus it and use the arrow keys, to read the values at a step.
`examples/live_btcusdt.jsonl` is a real 3-minute Binance session, so the dashboard also
works offline with `--replay`.

A resting order fills only when a real trade prints through its price or the real book
moves across it. A trade exactly at our price does not fill us, because our place in
the queue is unknown and we assume we are last. The simulation is optimistic in one
respect: our orders never move the real market.

In a 3-minute sample run on BTCUSDT the agent made 143 fills and stayed inside its
position limit. It lost $7.8 on about $30k traded while the price rose 0.65% and the
agent was mostly short, which is how a market maker usually loses in a trend. The
agent was not tuned on live data.

## Arena: our own live tournament

Yubi's tournament harness is not available before the event, so `yubimm arena` runs
one locally. Several bots trade in the same order book, compete for the same order
flow and can trade with each other, while a live leaderboard runs in the browser.

```bash
PYTHONPATH=src python -m yubimm arena                                        # 5 bots on live Binance BTCUSDT, 10 min
PYTHONPATH=src python -m yubimm arena --market sim:flash_crash               # 5 bots in the simulator
PYTHONPATH=src python -m yubimm arena --bots adaptive,penny                  # head-to-head final
PYTHONPATH=src python -m yubimm arena --market replay:examples/live_btcusdt.jsonl   # recorded real data, offline
```

The default field is our agent, static Avellaneda-Stoikov, naive (2 ticks wide),
naive_tight (1 tick wide) and a penny-jumper. Every bot gets the same position limit,
quote size and loss limit.

On a real market, every step copies the exchange's order book into the shared book
(sizes scaled by `--participation`, default 5%), lets each bot act in a random order,
and then sends each real trade into the book as an order at its real price. That order
fills whoever quotes the best price, a bot or the real book. A bot that leaves an
order resting keeps its time priority over the re-posted real book. On `sim:` markets
the arena steps the same simulator as the evaluation, so a match there gives exactly
the result the offline tournament would.

The page at `http://127.0.0.1:8766/` starts with a short explanation in plain words,
then shows the scoreboard (profit, gap to the leader, what each bot holds, trades and
whether its safety stop has kicked in), the shared order book with each bot's offers in
its colour, a profit race chart, the market price, a log of what just happened, and
every trade with its buyer and seller. When the match ends it names the winner.

In a 75-second run on live BTCUSDT our agent led the five-bot field at break-even
while the other four were down $1.30 to $3.35; the price fell about $100 in that time.
That is one short run, not a statistical result. The held-out numbers above are the
evidence.

## Tests

`PYTHONPATH=src python -m pytest -q` runs 84 tests in about 15 s.

* Order book: price-time priority, fills at the maker's price, IOC, cancel and self-trade prevention. A fuzz test of 300 random operation streams checks that the book never crosses, equal resting orders aggregate, nothing is over-filled and trade ids are unique.
* Exchange: a fuzz test checks that cash and positions sum to zero and that every account can be rebuilt from the fill log. Malformed orders are rejected instead of raising.
* Risk gate: 500 arbitrary action lists checked against G1 to G5.
* GLFT: matches a separately written copy of the formula, and moves the right way as inputs change.
* Estimators: each recovers a known σ, κ or A, ignores jumps, separates toxic from benign flow, and decays when flow stops.
* System: the invariants hold in every scenario and in 25 randomly generated markets, replays are deterministic, and the adaptive agent beats the naive one on unseen seeds under toxic, jump, trend and crash flow.
* SDK: trading through the simulator under 3 message schemas, tick auto-detection, an exact state round-trip, and rejection of a malicious state string.
* Generalisation and rivals: profitable at price scales x0.5, x4 and x10 where a static model is not; the rivalry detector backs off against a penny-jumper and keeps competing against slow liquidity.
* Paper trading and dashboard: fills only when trades print through our price, IOC orders against the real book, exact accounting over a full session, recovery from feed outages, record and replay, and the dashboard's HTTP endpoints.
* Arena: rankings and conservation of cash and positions in a 5-bot match, the arena giving exactly the offline tournament result, real trades filling the best quote before the real book, head-to-head mode, bad bot names, and the leaderboard endpoints.
* Adapter and statistics: exact decimal-to-tick conversion, lock-step behaviour on malformed input, and the t-distribution checked against tables.
