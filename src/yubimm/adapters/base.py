"""Gateway abstraction: the agent never talks to a venue directly.

    venue  <->  Gateway (protocol translation, tick conversion)  <->  agent.on_step(MarketView)

The strategy is a pure function of ``MarketView`` -> ``list[Action]``, so
connecting to the tournament's real API means writing one Gateway (decode its
messages into a MarketView, encode Actions into its order messages). The
strategy, risk gate and all their tests are untouched.
"""

from __future__ import annotations

from typing import Protocol

from yubimm.strategy.common import Participant
from yubimm.types import Action, MarketView


class Gateway(Protocol):
    def recv(self) -> MarketView | None:
        """Next market view, or None when the session ends."""

    def send(self, step: int, actions: list[Action]) -> None: ...


def run_agent(agent: Participant, gateway: Gateway) -> int:
    """Drive ``agent`` until the gateway closes. Returns the number of steps."""
    n = 0
    while (view := gateway.recv()) is not None:
        try:
            actions = agent.on_step(view)
        except Exception as exc:  # never die mid-session: go flat-quoted instead
            import sys
            print(f"agent error at step {view.step}: {exc!r}", file=sys.stderr)
            from yubimm.types import CancelAll
            actions = [CancelAll()]
        gateway.send(view.step, actions)
        n += 1
    return n
