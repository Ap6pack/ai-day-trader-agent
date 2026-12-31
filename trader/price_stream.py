"""
Live stock prices for the desk, streamed by Alpaca instead of polled.

Off unless DESK_STREAM_SYMBOLS is set to how many symbols to stream (Alpaca's free plan allows
30). The desk keeps polling as before: the stream only moves the last price, bid and ask between
two polls. So a stream that stops, is refused or skips a symbol costs speed, never a price.

Everything that a trade does not say (previous close, volume, the day's open) comes from the last
poll, which is why a symbol appears here only after it was polled once.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Set

from trader import market_feed
from trader.newsbot import parse_messages

logger = logging.getLogger("trader.price_stream")

STREAM_URL = "wss://stream.data.alpaca.markets/v2/{feed}"
PUSH_SECONDS = 0.25                 # changes are collected and sent to the page this often
RETRY_SECONDS = (5.0, 60.0)         # first and longest wait before connecting again
NEVER_RETRY = {402, 409}            # wrong keys, or a feed the plan does not include
# Trades agreed at another price or time than the market's now, such as averages, late reports and
# official closes: https://docs.alpaca.markets/us/docs/market-data-faq. Odd lots do count, as they
# do in the polled price.
OFF_MARKET = frozenset("BCGHMNPQRUVWZ479")
NOT_IN_DAY_RANGE = frozenset("TI")  # extended hours and odd lots never set the day's high or low

Quotes = Dict[str, Dict[str, Any]]


class Refused(RuntimeError):
    """Alpaca will not stream to these keys: trying again cannot help."""


def max_symbols() -> int:
    """How many symbols to stream. 0, the default, is off."""
    raw = (os.getenv("DESK_STREAM_SYMBOLS") or "0").strip()
    if not raw.isdigit():
        raise ValueError(f"DESK_STREAM_SYMBOLS must be a whole number, got {raw!r}")
    return int(raw)


def updated(quote: Mapping[str, Any], message: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The quote after one stream message, or None if the message changes nothing."""
    if message.get("T") == "q":
        return {**quote, "bid": message.get("bp") or None, "ask": message.get("ap") or None,
                "bid_size": message.get("bs"), "ask_size": message.get("as")}
    price, conditions = message.get("p"), set(message.get("c") or ())
    if message.get("T") != "t" or not price or OFF_MARKET & conditions:
        return None
    out = {**quote, "last": float(price), "timestamp": market_feed._to_epoch(message.get("t")) or quote.get("timestamp")}
    for name, pick in (("high", max), ("low", min)):
        if quote.get(name) is not None and not NOT_IN_DAY_RANGE & conditions:
            out[name] = pick(quote[name], out["last"])
    if quote.get("prev_close"):
        out["change"] = out["last"] - quote["prev_close"]
        out["change_pct"] = out["change"] / quote["prev_close"] * 100
    return out


class PriceStream:
    """Keeps one connection for the symbols that `wanted` names, and hands changed quotes to `share`.

    known(symbol) is the last quote the desk has. share(quotes, traded) gets the changed quotes,
    and which of them have a new last price: a new bid does not make an old last price fresh."""

    def __init__(self, wanted: Callable[[], List[str]], known: Callable[[str], Optional[Dict[str, Any]]],
                 share: Callable[[Quotes, Set[str]], Awaitable[None]], tell: Callable[[str], None] = logger.info,
                 limit: Optional[int] = None, url: Optional[str] = None) -> None:
        self.wanted, self.known, self.share, self._tell = wanted, known, share, tell
        self.limit = max_symbols() if limit is None else limit
        self.url = url or STREAM_URL.format(feed=market_feed._alpaca_feed())
        self._waiting: List[Dict[str, Any]] = []
        self._told: Set[str] = set()

    def tell(self, news: str) -> None:
        """Once each, however often the connection comes and goes."""
        if news not in self._told:
            self._told.add(news)
            self._tell(news)

    async def run(self) -> None:
        """Until cancelled, or refused for good. The caller polls either way."""
        from websockets.asyncio.client import connect

        wait = RETRY_SECONDS[0]
        while True:
            try:
                async with connect(self.url) as ws:
                    await self._sign_in(ws)
                    wait = RETRY_SECONDS[0]
                    self.tell("Prices are streaming from Alpaca")
                    await self._listen(ws)
                logger.info("Price stream closed: connecting again")
            except Refused as exc:
                self.tell(f"Prices are polled, not streamed. {exc}")
                return
            except Exception as exc:
                logger.warning("Price stream lost (%s): prices are polled until it is back", exc)
            await asyncio.sleep(wait)
            wait = min(wait * 2, RETRY_SECONDS[1])

    async def _sign_in(self, ws: Any) -> None:
        keys = market_feed._alpaca_credentials()
        if keys is None:
            raise Refused("ALPACA_API_KEY and ALPACA_SECRET_KEY are not set")
        await ws.send(json.dumps({"action": "auth", "key": keys["APCA-API-KEY-ID"], "secret": keys["APCA-API-SECRET-KEY"]}))
        while True:
            for message in parse_messages(await ws.recv()):
                if message.get("T") == "error":
                    problem = f"Alpaca answered {message.get('code')}: {message.get('msg')}"
                    raise Refused(problem) if message.get("code") in NEVER_RETRY else RuntimeError(problem)
                if message.get("msg") == "authenticated":
                    return

    async def _listen(self, ws: Any) -> None:
        """Read and share until either one ends."""
        self._waiting.clear()
        tasks = [asyncio.create_task(self._read(ws)), asyncio.create_task(self._push(ws))]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _read(self, ws: Any) -> None:
        async for raw in ws:
            for message in parse_messages(raw):
                if message.get("T") in ("t", "q"):
                    self._waiting.append(message)
                elif message.get("T") == "error":
                    # Such as 405, too many symbols. What was streaming before goes on.
                    self.tell(f"Alpaca's price stream answered {message.get('code')}: {message.get('msg')}. "
                              "Symbols it does not stream are polled (DESK_STREAM_SYMBOLS)")

    async def _push(self, ws: Any) -> None:
        asked: Set[str] = set()
        while True:
            wanted = set(self.wanted()[:self.limit])
            # Leaving first makes room under the plan's limit.
            for action, symbols in (("unsubscribe", asked - wanted), ("subscribe", wanted - asked)):
                if symbols:
                    await ws.send(json.dumps({"action": action, "trades": sorted(symbols), "quotes": sorted(symbols)}))
            asked = wanted
            try:
                await self._share_waiting(asked)
            except Exception:
                logger.exception("Streamed prices were not shared")
            await asyncio.sleep(PUSH_SECONDS)

    async def _share_waiting(self, symbols: Set[str]) -> None:
        messages, self._waiting = self._waiting, []
        changed: Quotes = {}
        traded: Set[str] = set()
        for message in messages:
            symbol = message.get("S")
            quote = changed.get(symbol) or (self.known(symbol) if symbol in symbols else None)
            after = updated(quote, message) if quote else None
            if after:
                changed[symbol] = after
                if message["T"] == "t":
                    traded.add(symbol)
        if changed:
            await self.share(changed, traded)
