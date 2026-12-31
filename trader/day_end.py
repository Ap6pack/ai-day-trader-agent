"""
Before every close, the desk sells what the news bot and the autopilot bought that day.

Each agent does this itself while it runs. Once it is stopped, switched to signals or left off
after a restart, nobody would: its stop and target are day orders, so the shares would be held
overnight with nothing protecting them.

There is nothing to remember here, and so nothing to lose. Every order carries the name of the
agent that sent it, and Alpaca is asked each time what is left of them. Your own shares, of the
same stock too, are never sold. The desk has to be running with the market still open.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, List, Sequence, Set

from trader import alpaca, market_feed
from trader.journal import Journal
from trader.newsbot import _parse_time
from trader.news_sources import alpaca_configured

logger = logging.getLogger("trader.day_end")

EVENT = "day_end"
CHECK_SECONDS = 30
CLOCK_FAILURES = 4  # in a row before the desk says so, about two minutes
DEFAULT_MINUTES = 10
HEAD_START_MINUTES = 2  # an agent that still runs gets this long to do it itself


@dataclass(frozen=True)
class Agent:
    name: str
    prefix: str                     # how the ids of its orders start
    minutes: Callable[[], int]      # how long before the close it sells
    running: Callable[[], bool]


def still_open(symbols: Sequence[str]) -> str:
    """What to add when an agent is switched off while it holds shares."""
    if not symbols:
        return ""
    return f". Still open: {', '.join(symbols)}. The desk sells what it bought before the close, if the desk is running"


class DayEnd:
    def __init__(self, agents: Sequence[Agent], journal: Journal, tell: Callable[[str], None], broker: Any = alpaca,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        self.agents, self.journal, self.tell, self.broker, self.now = agents, journal, tell, broker, now
        self._said: Set[str] = set()
        self._clock_failures = 0

    async def run(self) -> None:
        while True:
            if alpaca_configured() and not market_feed.demo_mode_enabled():
                try:
                    await asyncio.to_thread(self.check)
                except Exception as exc:
                    logger.warning("End-of-day check failed, trying again: %s", exc)
            await asyncio.sleep(CHECK_SECONDS)

    def check(self) -> None:
        try:
            clock = self.broker.market_clock()
        except Exception as exc:
            self._clock_failures += 1
            logger.warning("Alpaca's market clock did not answer: %s", exc)
            if self._clock_failures == CLOCK_FAILURES:
                self.tell(f"Alpaca's market clock does not answer: {exc}. Until it does, the desk cannot sell what the "
                          "news bot and the autopilot bought before the close. Still trying")
            return
        self._clock_failures = 0
        close = _parse_time(clock.get("next_close"))
        if not clock.get("is_open") or close is None:
            return
        for agent in self.agents:
            try:
                minutes = agent.minutes()
            except ValueError as exc:   # a setting that cannot be read must not keep the shares overnight
                logger.warning("Selling the %s's shares %s minutes before the close: %s", agent.name, DEFAULT_MINUTES, exc)
                minutes = DEFAULT_MINUTES
            if agent.running():
                minutes = max(1, minutes - HEAD_START_MINUTES)
            if close - self.now() > timedelta(minutes=minutes):
                continue
            try:
                self._sell(agent, clock["next_close"])
            except Exception as exc:
                self._warn(clock["next_close"], f"Could not look up what the {agent.name} still holds: {exc}")

    def _sell(self, agent: Agent, close: str) -> None:
        """Safe to repeat: close_owned never sells the same shares twice, whoever else is selling."""
        for symbol in self.broker.owned_positions(agent.prefix):
            try:
                order = self.broker.close_owned(agent.prefix, symbol)
            except Exception as exc:
                self._warn(close, f"The {agent.name}'s {symbol} is not sold yet: {exc}")
                continue
            if order and self._new(str(order.get("id"))):
                self.journal.log_event(EVENT, tool="desk", symbol=symbol, side="sell", quantity=float(order.get("qty") or 0),
                                       detail=f"selling {order.get('qty')} {symbol} before the close: "
                                              f"the {agent.name} bought it today", payload={"order": order}, now=self.now())

    def _warn(self, close: str, problem: str) -> None:
        if self._new(close + problem):  # once a day each, although it is tried every time
            self.tell(f"{problem}. Trying again until the market closes")

    def _new(self, what: str) -> bool:
        if what in self._said:
            return False
        self._said.add(what)
        return True


def held(prefix: str) -> List[str]:
    """What an agent still has open, or nothing if Alpaca cannot say."""
    if market_feed.demo_mode_enabled() or not alpaca_configured():
        return []
    try:
        return sorted(alpaca.owned_positions(prefix))
    except Exception as exc:
        logger.warning("Could not list what %s orders left open: %s", prefix, exc)
        return []
