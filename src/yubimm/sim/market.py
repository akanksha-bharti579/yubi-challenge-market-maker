"""Discrete-time event loop.

Each step:
  1. The hidden fundamental V_t is revealed to privileged background traders.
  2. All participants act in a *random* order (fresh shuffle per step), each
     seeing the book as left by the previous actor. On jump steps the sniper
     jumps the queue with probability ``sniper_priority`` (latency advantage).
  3. After everyone acts, market-wide invariants are checked and each tracked
     agent's equity is marked at the true fundamental V_t.

Marking at V (not at the book mid) means an agent cannot "win" by pushing the
closing mid with its own quotes: PnL = spread captured - adverse selection -
inventory loss, measured against the truth.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from yubimm.engine.exchange import Exchange
from yubimm.sim.background import (
    InformedTrader, LiquidityProvider, MomentumTraders, NoiseTraders, Sniper, Spoofer,
)
from yubimm.sim.scenarios import Scenario
from yubimm.sim.world import World
from yubimm.strategy.common import Participant
from yubimm.types import Fill


class InvariantViolation(AssertionError):
    pass


@dataclass
class AgentTrace:
    name: str
    equity: list[float] = field(default_factory=list)
    position: list[int] = field(default_factory=list)
    latency_ns: list[int] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    final_cash: int = 0
    final_position: int = 0
    rejects: int = 0
    kill_events: int = 0


@dataclass
class SimResult:
    scenario: str
    seed: int
    steps: int
    fundamental: list[float]
    traces: dict[str, AgentTrace]
    n_trades: int
    crossed_book_events: int


class Simulation:
    def __init__(self, scenario: Scenario, agents: list[Participant], seed: int,
                 strict: bool = True) -> None:
        names = [a.name for a in agents]
        if len(set(names)) != len(names):
            raise ValueError("agent names must be unique")
        self.scenario, self.seed, self.strict = scenario, seed, strict
        self.world = World(scenario, seed)
        self.exchange = Exchange()
        self.agents = list(agents)
        self.background: list[Participant] = [
            LiquidityProvider(self.world), NoiseTraders(self.world), InformedTrader(self.world),
        ]
        self.sniper: Participant | None = None
        if scenario.sniper:
            self.sniper = Sniper(self.world)
            self.background.append(self.sniper)
        if scenario.momentum_rate > 0:
            self.background.append(MomentumTraders(self.world))
        if scenario.spoofer:
            self.background.append(Spoofer(self.world))
        for p in self.background + self.agents:
            self.exchange.register(p.name)

    def run(self) -> SimResult:
        self.start()
        while self.step_index < self.scenario.steps:
            self.step()
        return self.finish()

    # The loop is split into start/step/finish so the arena can run it live,
    # one step at a time. run() calls them in order, so results are unchanged.
    def start(self) -> None:
        self.step_index = 0
        self._tracked = {a.name for a in self.agents}
        self._traces = {a.name: AgentTrace(a.name) for a in self.agents}
        self._everyone = self.background + self.agents
        self._crossed = 0

    def step(self) -> int:
        sc, ex, rng = self.scenario, self.exchange, self.world.rng
        traces, tracked = self._traces, self._tracked
        step = self.step_index
        ex.step = step
        order = list(self._everyone)
        rng.shuffle(order)
        if (self.sniper is not None and step in self.world.jump_steps
                and rng.random() < sc.sniper_priority):
            order.remove(self.sniper)
            order.insert(0, self.sniper)
        for p in order:
            view = ex.view_for(p.name, max_steps=sc.steps)
            if p.name in tracked:
                t0 = time.perf_counter_ns()
                actions = p.on_step(view)
                traces[p.name].latency_ns.append(time.perf_counter_ns() - t0)
            else:
                actions = p.on_step(view)
            ex.apply(p.name, actions)

        bb, ba = ex.book.best_bid(), ex.book.best_ask()
        if bb is not None and ba is not None and bb >= ba:
            self._crossed += 1
            if self.strict:
                raise InvariantViolation(f"crossed book at step {step}: {bb} >= {ba}")
        v = self.world.value(step)
        for name, tr in traces.items():
            acc = ex.account(name)
            tr.equity.append(acc.cash + acc.position * v)
            tr.position.append(acc.position)
        self.step_index += 1
        return step

    def finish(self) -> SimResult:
        sc, ex, traces = self.scenario, self.exchange, self._traces
        if self.strict:
            if sum(ex.account(o).position for o in ex.owners()) != 0:
                raise InvariantViolation("position not conserved")
            if sum(ex.account(o).cash for o in ex.owners()) != 0:
                raise InvariantViolation("cash not conserved")

        for f in ex.fill_log:
            for party in (f.maker_owner, f.taker_owner):
                if party in traces:
                    traces[party].fills.append(f)
        for name, tr in traces.items():
            acc = ex.account(name)
            tr.final_cash, tr.final_position, tr.rejects = acc.cash, acc.position, acc.rejects
            gate = getattr(next(a for a in self.agents if a.name == name), "gate", None)
            if gate is not None:
                tr.kill_events = gate.state.kill_events
        return SimResult(sc.name, self.seed, sc.steps, self.world.path[:sc.steps], traces,
                         len(ex.fill_log), self._crossed)
