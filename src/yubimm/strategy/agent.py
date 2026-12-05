"""AdaptiveMarketMaker: GLFT quoting + adverse-selection defences + hard risk gate.

Per step (pure function of the observable MarketView plus O(1) internal state):

 1. Fair value   f = mid of the *external* book (own quotes removed); optional
                 clipped microprice; last trade when a side was swept away.
 2. Estimators   sigma (EWMA), aggressor-flow imbalance, per-side markout
                 toxicity, fill-intensity curve (A, kappa).
 3. Shock guard  if |f_t - f_{t-1}| > jump_k * sigma, quotes are widened and
                 shrunk for ``shock_cooldown`` steps (stale-quote sniping
                 defence).
 4. GLFT         half-spread h and per-lot skew s from (sigma, A, kappa, gamma).
 5. Quotes       r = f + alpha - q*s;  bid = floor(r - h_b), ask = ceil(r + h_a)
                 with h_side = h * (1 + w_tox*tox_side) * shock_mult; post-only
                 clamp against the external touch.
 6. Opportunistic take: if the external touch is mispriced by more than
                 take_k*sigma + take_min vs. fair, take it with a small IOC.
 7. Risk gate    every action passes RiskGate.filter (hard guarantees G1-G5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from yubimm.strategy.common import external_book, microprice, reconcile
from yubimm.strategy.estimators import (
    Ewma, FillIntensityEstimator, FlowImbalance, MarkoutTracker, VolatilityEstimator,
)
from yubimm.strategy.glft import glft_quote
from yubimm.strategy.risk import RiskGate, RiskLimits
from yubimm.types import Action, MarketView, PlaceOrder, Side, TimeInForce


@dataclass(frozen=True)
class AgentConfig:
    quote_size: int = 5
    gamma: float = 0.02            # CARA risk aversion, 1/(tick*lot)
    prior_sigma: float = 1.0       # ticks/sqrt(step)
    sigma_floor: float = 0.3
    vol_halflife: float = 60.0
    prior_a: float = 0.6           # fills/step at the touch
    prior_kappa: float = 0.35      # 1/tick
    learn_intensity: bool = True
    min_half_spread: float = 1.0   # ticks
    max_half_spread: float = 40.0
    flow_halflife: float = 15.0
    flow_alpha_k: float = 0.4      # fair shift per unit flow imbalance, in sigmas
    trade_weight: float = 0.0      # weight of this step's trade VWAP in fair value (0: off;
                                   # uninformed prints are noise, see SUBMISSION AI log)
    micro_clip: float = 0.0        # 0 => plain external mid. Ablation showed size-weighted
                                   # microprice LOSES here: depth imbalance is mostly
                                   # uninformed depletion + spoofing (see SUBMISSION s.6)
    markout_horizon: int = 10
    markout_halflife: float = 40.0
    tox_weight: float = 0.6        # spread widening per unit toxicity
    tox_cap: float = 4.0
    tox_size_cut: float = 0.25     # size reduction per unit toxicity
    # Shock guard. Chosen on dev seeds 0-2 by *max-min* over scenarios (best
    # worst case), from a 16-point grid whose totals all lie within 2% of each
    # other (flat optimum => not a knife-edge fit). Reported results use
    # held-out seeds >= 1000.
    jump_k: float = 6.0
    shock_cooldown: int = 6
    shock_mult: float = 1.5
    behind_mode: str = "adaptive"  # what to do when a rival quotes better than our model
                                   # price: "compete" (improve/join down to an edge floor),
                                   # "backoff" (step deeper), "stay" (pure GLFT),
                                   # "adaptive" (per side, from the rivalry detector)
    edge_floor_frac: float = 0.5   # floor = frac * (toxicity/shock-adjusted half-spread)
    rivalry_halflife: float = 20.0 # events (steps we were alone at the touch)
    rivalry_threshold: float = 0.3 # overtaken-rate above which we stop price-competing
    backoff_pull_tox: float = 0.5  # behind a rival with side toxicity above this: no quote
    # Scale calibration: every price-unit prior above is expressed for a market
    # whose quoted spread is ``ref_spread`` ticks. On the first two-sided book
    # the agent rescales them by s = observed_spread / ref_spread, so it starts
    # sensibly on a venue with any tick size / price level (then the online
    # estimators take over). 0 < s is clamped to [scale_min, scale_max].
    auto_scale: bool = True
    ref_spread: float = 10.0
    scale_min: float = 0.2
    scale_max: float = 50.0
    scale_drawdown: bool = True    # False: risk.max_drawdown is an absolute limit set by
                                   # the operator (e.g. a dollar loss limit when live)
    take_enabled: bool = True
    take_k: float = 3.0
    take_min: float = 3.0
    take_qty: int = 5
    risk: RiskLimits = field(default_factory=RiskLimits)


class AdaptiveMarketMaker:
    def __init__(self, name: str = "adaptive", config: AgentConfig | None = None) -> None:
        self.name = name
        self.cfg = config or AgentConfig()
        self.scale = 1.0
        self._calibrated = not self.cfg.auto_scale
        self._build(self.cfg)
        self.fair: float | None = None
        self.shock_until = -1
        self._last_quote_dist: dict[Side, float] = {}
        self._alone_at_top: dict[Side, int] = {}
        self.rivalry = {s: Ewma(self.cfg.rivalry_halflife, 0.0) for s in (Side.BUY, Side.SELL)}
        for e in self.rivalry.values():
            e.initialised = True  # prior: assume no rival until observed
        # telemetry for reports/tests
        self.last_debug: dict = {}

    def _build(self, cfg: AgentConfig) -> None:
        self.cfg = cfg
        self.gate = RiskGate(cfg.risk)
        self.vol = VolatilityEstimator(cfg.vol_halflife, cfg.prior_sigma, cfg.sigma_floor)
        self.flow = FlowImbalance(cfg.flow_halflife)
        self.markouts = MarkoutTracker(cfg.markout_horizon, cfg.markout_halflife)
        lo, hi = 0.15 / self.scale, 1.5 / self.scale
        self.intensity = FillIntensityEstimator(
            cfg.prior_a, cfg.prior_kappa, max_delta=max(15, int(15 * self.scale)),
            kappa_bounds=(lo, hi))

    def _calibrate(self, spread: int) -> None:
        """Rescale price-unit priors to this market's observed spread (once,
        before the first order is sent, so no live state is discarded)."""
        c = self.cfg
        s = min(c.scale_max, max(c.scale_min, spread / c.ref_spread))
        self.scale = s
        self._calibrated = True
        if abs(s - 1.0) < 1e-9:
            return
        risk = replace(c.risk, price_band=max(c.risk.price_band, int(math.ceil(c.risk.price_band * s))),
                       max_drawdown=c.risk.max_drawdown * (s if c.scale_drawdown else 1.0))
        self._build(replace(
            c, prior_sigma=c.prior_sigma * s, sigma_floor=c.sigma_floor * min(s, 1.0),
            prior_kappa=c.prior_kappa / s, max_half_spread=c.max_half_spread * s,
            take_min=c.take_min * s, risk=risk))

    # ---------------------------------------------------------------- fair --

    def _fair_value(self, view: MarketView) -> float | None:
        bids, asks = external_book(view)
        micro = microprice(bids, asks, self.cfg.micro_clip)
        if micro is None:
            # One-sided / empty external book. This is typically the moment
            # right after a sweep (e.g. a sniper lifted every ask after a jump),
            # so the *last trade* is the freshest information we have; our
            # previous fair is the stale price that just got picked off.
            last = float(view.tape[-1].price) if view.tape else self.fair
            if bids:
                micro = max(bids[0][0] + 1.0, last if last is not None else bids[0][0])
            elif asks:
                micro = min(asks[0][0] - 1.0, last if last is not None else asks[0][0])
            else:
                micro = last
            return micro
        vol = sum(t.qty for t in view.tape)
        if vol > 0 and self.cfg.trade_weight > 0:
            vwap = sum(t.price * t.qty for t in view.tape) / vol
            micro = (1 - self.cfg.trade_weight) * micro + self.cfg.trade_weight * vwap
        return micro

    # ---------------------------------------------------------------- step --

    def on_step(self, view: MarketView) -> list[Action]:
        if not self._calibrated:
            eb, ea = external_book(view)
            if not (eb and ea):
                return []  # wait for a two-sided book before committing to a scale
            self._calibrate(ea[0][0] - eb[0][0])
        cfg = self.cfg
        fair = self._fair_value(view)
        if fair is None:  # nothing observable yet: no basis to quote
            return []
        prev_step_rms = self.vol.step_rms
        jumped = self.fair is not None and abs(fair - self.fair) > cfg.jump_k * prev_step_rms
        sigma = self.vol.update(fair)
        self.fair = fair
        if jumped:
            self.shock_until = view.step + cfg.shock_cooldown

        # flow imbalance from the public tape
        signed = sum(t.qty * t.aggressor_side.sign for t in view.tape)
        total = sum(t.qty for t in view.tape)
        imb = self.flow.update(signed, total)

        # own fills -> markouts + fill-intensity observations
        hit = {Side.BUY: False, Side.SELL: False}
        for f in view.my_fills:
            side = f.side_for(self.name)
            if side is None:
                continue
            self.markouts.record_fill(f.step, side.sign, fair, f.qty)
            if f.maker_owner == self.name:
                hit[side] = True
        self.markouts.update(view.step, fair, sigma)
        if cfg.learn_intensity:
            for side, dist in self._last_quote_dist.items():
                self.intensity.observe(dist, hit[side])
            self.intensity.step()

        # rivalry: were we alone at the touch last step, and has a rival now
        # quoted strictly through our old price? (one Bernoulli event per side)
        ext_bids, ext_asks = external_book(view)
        for side, prev in self._alone_at_top.items():
            if side is Side.BUY:
                overtaken = bool(ext_bids) and ext_bids[0][0] > prev
            else:
                overtaken = bool(ext_asks) and ext_asks[0][0] < prev
            self.rivalry[side].update(1.0 if overtaken else 0.0)

        q = view.position
        self.gate.update_equity(view.step, view.cash + q * fair)
        reduce_only = self.gate.reduce_only(view.step)

        a = self.intensity.a if cfg.learn_intensity else cfg.prior_a
        kappa = self.intensity.kappa if cfg.learn_intensity else cfg.prior_kappa
        g = glft_quote(sigma, a, kappa, cfg.gamma, cfg.quote_size)

        tox_b = min(cfg.tox_cap, self.markouts.toxicity(+1, sigma))  # our bid fills
        tox_a = min(cfg.tox_cap, self.markouts.toxicity(-1, sigma))  # our ask fills
        shock = view.step < self.shock_until
        mult = cfg.shock_mult if shock else 1.0

        alpha = cfg.flow_alpha_k * imb * sigma
        reservation = fair + alpha - q * g.skew_per_lot
        h_b = min(cfg.max_half_spread, max(cfg.min_half_spread, g.half_spread * (1 + cfg.tox_weight * tox_b) * mult))
        h_a = min(cfg.max_half_spread, max(cfg.min_half_spread, g.half_spread * (1 + cfg.tox_weight * tox_a) * mult))
        bid = math.floor(reservation - h_b)
        ask = math.ceil(reservation + h_a)
        if ask <= bid:
            ask = bid + 1

        # Queue competition. GLFT assumes our fill rate depends only on our own
        # distance from fair; with rival quoters it depends on being at the top.
        # Sitting behind a rival means we only trade when a *sweep* goes through
        # them, which is mostly toxic flow. So we improve (or join) the rival's
        # touch, but never closer to our reservation price than an edge floor
        # that itself widens with toxicity and shocks (h_b/h_a already do).
        mode_b = mode_a = cfg.behind_mode
        if cfg.behind_mode == "adaptive":
            # Opponent-aware posture, decided per side from observed behaviour:
            # if rivals re-undercut us soon after we take the touch, a price war
            # only transfers edge to the sniper/informed flow -> back off;
            # if the touch belongs to slow liquidity, competing wins the queue.
            mode_b = "backoff" if self.rivalry[Side.BUY].value > cfg.rivalry_threshold else "compete"
            mode_a = "backoff" if self.rivalry[Side.SELL].value > cfg.rivalry_threshold else "compete"
        if "compete" in (mode_b, mode_a):
            floor_b = max(cfg.min_half_spread, cfg.edge_floor_frac * h_b)
            floor_a = max(cfg.min_half_spread, cfg.edge_floor_frac * h_a)
            if ext_bids and mode_b == "compete":
                for cand in (ext_bids[0][0] + 1, ext_bids[0][0]):  # improve, else join
                    if cand <= reservation - floor_b:
                        bid = max(bid, cand)
                        break
            if ext_asks and mode_a == "compete":
                for cand in (ext_asks[0][0] - 1, ext_asks[0][0]):
                    if cand >= reservation + floor_a:
                        ask = min(ask, cand)
                        break
        # Behind a strictly better rival quote, small (uninformed) orders are
        # absorbed by the rival; only sweeps reach us, and sweeps are toxic.
        # So step one more half-spread deeper: get paid for being swept.
        # If those sweeps are measurably toxic, stop quoting that side at all.
        pull_b = pull_a = False
        if mode_b == "backoff" and ext_bids and ext_bids[0][0] > bid:
            bid = min(bid, math.floor(ext_bids[0][0] - h_b))
            pull_b = tox_b > cfg.backoff_pull_tox
        if mode_a == "backoff" and ext_asks and ext_asks[0][0] < ask:
            ask = max(ask, math.ceil(ext_asks[0][0] + h_a))
            pull_a = tox_a > cfg.backoff_pull_tox
        if ask <= bid:
            ask = bid + 1

        # post-only clamp: never cross the external touch with a passive quote
        if ext_asks:
            bid = min(bid, ext_asks[0][0] - 1)
        if ext_bids:
            ask = max(ask, ext_bids[0][0] + 1)

        base = cfg.quote_size / (2.0 if shock else 1.0)
        size_b = max(1, round(base * max(0.2, 1 - cfg.tox_size_cut * tox_b)))
        size_a = max(1, round(base * max(0.2, 1 - cfg.tox_size_cut * tox_a)))

        bid_px: int | None = bid if bid > 0 and not pull_b else None
        ask_px: int | None = None if pull_a else ask
        if reduce_only:
            # only work the side that flattens us, priced to get done
            bid_px = math.floor(fair) - 1 if q < 0 else None
            ask_px = math.ceil(fair) + 1 if q > 0 else None
            size_b = size_a = min(abs(q), cfg.risk.max_order_qty) or 1

        actions: list[Action] = []
        actions += reconcile(view, Side.BUY, bid_px, size_b)
        actions += reconcile(view, Side.SELL, ask_px, size_a)

        # opportunistic liquidity taking against clearly stale external quotes
        if cfg.take_enabled and not reduce_only and not shock:
            edge = cfg.take_k * sigma + cfg.take_min
            if ext_asks and fair - ext_asks[0][0] > edge:
                actions.append(PlaceOrder(Side.BUY, ext_asks[0][0], min(cfg.take_qty, ext_asks[0][1]), TimeInForce.IOC))
            elif ext_bids and ext_bids[0][0] - fair > edge:
                actions.append(PlaceOrder(Side.SELL, ext_bids[0][0], min(cfg.take_qty, ext_bids[0][1]), TimeInForce.IOC))

        out = self.gate.filter(view, actions, ref_price=fair)

        self._alone_at_top = {}
        if bid_px is not None and (not ext_bids or bid_px > ext_bids[0][0]):
            self._alone_at_top[Side.BUY] = bid_px
        if ask_px is not None and (not ext_asks or ask_px < ext_asks[0][0]):
            self._alone_at_top[Side.SELL] = ask_px

        self._last_quote_dist = {}
        if bid_px is not None:
            self._last_quote_dist[Side.BUY] = fair - bid_px
        if ask_px is not None:
            self._last_quote_dist[Side.SELL] = ask_px - fair
        self.last_debug = {
            "fair": fair, "sigma": sigma, "imb": imb, "tox_b": tox_b, "tox_a": tox_a,
            "A": a, "kappa": kappa, "half": g.half_spread, "skew": g.skew_per_lot,
            "bid": bid_px, "ask": ask_px, "shock": shock, "reduce_only": reduce_only,
            "mode_b": mode_b, "mode_a": mode_a,
        }
        return out
