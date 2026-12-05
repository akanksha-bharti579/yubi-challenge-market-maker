"""The hidden fundamental value process. Market makers never see it; informed
traders, snipers and the final mark-to-market do.

    V_{t+1} = V_t + mu_t + sigma_t * eps_t + J_t        eps ~ N(0,1)

* sigma_t switches between two levels as a Markov chain (vol regimes)
* mu_t switches between {-drift, 0, +drift} (trend regimes)
* J_t: compound Poisson jumps, |J| ~ Exp(jump_size), random sign
* optional deterministic flash crash: -size spread over len steps, then a
  50% rebound over 4*len steps.

The whole path is pre-generated from the seed so that lookahead traders can
peek at V_{t+k} and so that every strategy sees the *identical* path.
"""

from __future__ import annotations

import random

from yubimm.sim.scenarios import Scenario


class World:
    def __init__(self, scenario: Scenario, seed: int) -> None:
        self.scenario = scenario
        self.rng = random.Random(seed)
        path_rng = random.Random(seed * 7919 + 17)
        self.path: list[float] = []
        self.jump_steps: set[int] = set()
        self._generate(path_rng)

    def _generate(self, rng: random.Random) -> None:
        sc = self.scenario
        v = sc.start_price
        high_vol = False
        trend = 0
        horizon = sc.steps + 64  # room for lookahead traders
        crash_end = sc.flash_crash_at + sc.flash_crash_len
        rebound_end = crash_end + 4 * sc.flash_crash_len
        for t in range(horizon):
            self.path.append(v)
            if sc.p_regime_switch and rng.random() < sc.p_regime_switch:
                high_vol = not high_vol
            if sc.p_trend_switch and rng.random() < sc.p_trend_switch:
                trend = rng.choice((-1, 0, 1))
            sigma = sc.sigma_high if high_vol else sc.sigma
            dv = trend * sc.drift + sigma * rng.gauss(0.0, 1.0)
            if sc.jump_rate and rng.random() < sc.jump_rate:
                dv += rng.choice((-1.0, 1.0)) * rng.expovariate(1.0 / sc.jump_size)
                self.jump_steps.add(t + 1)
            if sc.flash_crash_at >= 0:
                if sc.flash_crash_at <= t < crash_end:
                    dv -= sc.flash_crash_size / sc.flash_crash_len
                    self.jump_steps.add(t + 1)
                elif crash_end <= t < rebound_end:
                    dv += 0.5 * sc.flash_crash_size / (4 * sc.flash_crash_len)
            v = max(100.0, v + dv)

    def value(self, step: int) -> float:
        return self.path[min(step, len(self.path) - 1)]
