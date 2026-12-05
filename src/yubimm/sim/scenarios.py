"""Scenario definitions. Each scenario stresses a different failure mode of a
market maker. Parameters are *distributions' parameters*, not paths: every seed
produces a fresh path, and the test-suite additionally samples random
parameter combinations (hypothesis) to guard against over-fitting.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    steps: int = 3000
    start_price: float = 10_000.0     # ticks (e.g. INR 100.00 at 1 tick = 0.01)
    sigma: float = 0.8                # fundamental vol, ticks/sqrt(step)
    sigma_high: float = 2.0           # vol in the high-vol regime
    p_regime_switch: float = 0.0      # per-step prob. of toggling vol regime
    drift: float = 0.0                # ticks/step in trend regime
    p_trend_switch: float = 0.0
    jump_rate: float = 0.0            # Poisson jumps per step
    jump_size: float = 15.0           # mean |jump| in ticks (exponential)
    # background liquidity provider (slow, wide, lagged => snipeable)
    lp_half_spread: int = 5
    lp_levels: int = 3
    lp_size: int = 10
    lp_lag: int = 3
    lp_refresh: float = 0.35
    lp_level_gap: int = 2             # ticks between LP levels
    taker_slippage: int = 10          # max ticks a noise market order may walk
    # uninformed flow
    noise_rate: float = 0.9           # market orders per step (Poisson)
    noise_max_qty: int = 4
    # informed / toxic flow
    informed_rate: float = 0.15       # prob. informed trader checks the book per step
    informed_edge: float = 2.0        # min edge (ticks) before it trades
    informed_qty: int = 6
    informed_lookahead: int = 0       # >0: trader sees the fundamental this many steps ahead
    sniper: bool = False              # latency-advantaged stale-quote sniper
    sniper_priority: float = 0.7      # prob. sniper acts before market makers on a jump
    momentum_rate: float = 0.0        # trend-chasing market orders
    spoofer: bool = False
    flash_crash_at: int = -1          # step at which a crash starts (-1: none)
    flash_crash_size: float = 120.0   # ticks
    flash_crash_len: int = 40

    def with_steps(self, steps: int) -> "Scenario":
        return replace(self, steps=steps)

    def scaled(self, k: float) -> "Scenario":
        """Same market in different price units: every price-denominated
        parameter is multiplied by ``k`` (k=10 ~ a 10x finer tick). A strategy
        whose parameters are hard-coded in ticks is mis-specified at k != 1;
        this is how the test-suite checks the agent generalises to an unknown
        venue's tick size / price level."""
        r = lambda x: max(1, int(round(x * k)))  # noqa: E731
        return replace(
            self, name=f"{self.name}@x{k:g}", start_price=self.start_price * k,
            sigma=self.sigma * k, sigma_high=self.sigma_high * k, drift=self.drift * k,
            jump_size=self.jump_size * k, lp_half_spread=r(self.lp_half_spread),
            lp_level_gap=r(self.lp_level_gap), taker_slippage=r(self.taker_slippage),
            informed_edge=self.informed_edge * k, flash_crash_size=self.flash_crash_size * k)


SCENARIOS: dict[str, Scenario] = {s.name: s for s in [
    Scenario("calm", "Low vol, mostly uninformed flow: can the agent earn the spread?",
             sigma=0.6, informed_rate=0.05),
    Scenario("volatile", "Regime-switching volatility (Markov, 0.8 <-> 2.5 ticks).",
             sigma=0.8, sigma_high=2.5, p_regime_switch=0.004, informed_rate=0.12),
    Scenario("toxic", "Heavy informed flow with 20-step lookahead: pure adverse selection.",
             sigma=1.0, informed_rate=0.6, informed_lookahead=20, informed_edge=1.0,
             informed_qty=8),
    Scenario("jumps", "Poisson price jumps + a latency-advantaged sniper picking off stale quotes.",
             sigma=0.7, jump_rate=0.02, jump_size=25.0, sniper=True),
    Scenario("trend", "Persistent drift regimes plus momentum traders: inventory runs one way.",
             sigma=0.8, drift=0.25, p_trend_switch=0.003, momentum_rate=0.4,
             informed_rate=0.15),
    Scenario("spoof", "Spoofer posts fake walls to drag microprice, then trades the other side.",
             sigma=0.7, spoofer=True, informed_rate=0.1),
    Scenario("flash_crash", "120-tick crash over 40 steps with informed selling, partial rebound.",
             sigma=0.8, flash_crash_at=1500, flash_crash_size=120.0, flash_crash_len=40,
             sniper=True, informed_rate=0.2),
]}
