"""Streamed prices, against a local stand-in for Alpaca's stock stream."""

import asyncio
import json
from collections import Counter

import pytest

from trader import desk, market_feed, price_stream
from trader.journal import Journal
from trader.price_stream import PriceStream, updated

QUOTE = {"symbol": "NVDA", "last": 100.0, "bid": 99.9, "ask": 100.1, "bid_size": 1, "ask_size": 1, "high": 101.0, "low": 99.0,
         "prev_close": 80.0, "change": 20.0, "change_pct": 25.0, "volume": 5, "timestamp": 1, "source": "alpaca"}


def trade(price, *conditions, symbol="NVDA"):
    return {"T": "t", "S": symbol, "p": price, "s": 100, "c": list(conditions), "t": "2026-12-31T15:00:00.123456789Z"}


def book(bid, ask, symbol="NVDA"):
    return {"T": "q", "S": symbol, "bp": bid, "ap": ask, "bs": 2, "as": 3, "t": "2026-12-31T15:00:00Z"}


@pytest.fixture(autouse=True)
def settings(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    for name in ("DESK_DEMO_MODE", "DESK_STREAM_SYMBOLS", "DESK_TOKEN", "ALPACA_DATA_FEED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(price_stream, "PUSH_SECONDS", 0.01)
    monkeypatch.setattr(price_stream, "RETRY_SECONDS", (0.01, 0.02))


def test_a_trade_moves_the_price_and_what_follows_from_it():
    after = updated(QUOTE, trade(102, "@"))
    assert (after["last"], after["change"], after["high"], after["low"]) == (102, 22, 102, 99) and after["change_pct"] == pytest.approx(27.5)
    assert after["timestamp"] == 1798729200 and after["volume"] == 5 and QUOTE["last"] == 100.0
    assert updated(QUOTE, trade(98, "@"))["low"] == 98


@pytest.mark.parametrize("condition", ["W", "4", "7", "Z", "M", "Q", "9"])
def test_a_trade_that_is_not_at_the_market_price_is_ignored(condition):
    assert updated(QUOTE, trade(150, "@", condition)) is None


@pytest.mark.parametrize("condition", ["T", "I"])
def test_extended_hours_and_odd_lots_do_not_set_the_days_range(condition):
    after = updated(QUOTE, trade(150, "@", condition))
    assert (after["last"], after["high"], after["low"]) == (150, 101, 99)


def test_a_quote_moves_only_the_book():
    after = updated(QUOTE, book(99.95, 0))
    assert (after["bid"], after["ask"], after["bid_size"], after["ask_size"], after["last"]) == (99.95, None, 2, 3, 100)


class Alpaca:
    """Accepts keys k and s, notes subscriptions, and sends what a test puts in `sessions`."""

    def __init__(self, *sessions, refuse=None):
        self.sessions, self.refuse, self.asked, self.connections = list(sessions), refuse, [], 0

    async def handle(self, ws):
        self.connections += 1
        await ws.send(json.dumps([{"T": "success", "msg": "connected"}]))
        assert json.loads(await ws.recv()) == {"action": "auth", "key": "k", "secret": "s"}
        if self.refuse:
            await ws.send(json.dumps([{"T": "error", "code": self.refuse, "msg": "no"}]))
            return
        await ws.send(json.dumps([{"T": "success", "msg": "authenticated"}]))
        self.asked.append(json.loads(await ws.recv()))
        if self.sessions:
            await ws.send(json.dumps(self.sessions.pop(0)))
            if self.sessions:
                return          # hang up: the next session is for the next connection
        async for raw in ws:
            self.asked.append(json.loads(raw))


def stream(alpaca, until, wanted=lambda: ["NVDA"], known=lambda s: QUOTE, limit=30):
    """Run a stream until `until(shared, told)`, and return (what was shared, what was told)."""
    from websockets.asyncio.server import serve

    shared, told = [], []

    async def share(quotes, traded):
        shared.append((quotes, traded))

    async def run():
        async with serve(alpaca.handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            task = asyncio.create_task(PriceStream(wanted, known, share, told.append, limit, f"ws://127.0.0.1:{port}").run())
            async with asyncio.timeout(5):
                while not until(shared, told):
                    await asyncio.sleep(0.01)
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    asyncio.run(run())
    return shared, told


def test_prices_that_arrive_together_are_shared_once():
    alpaca = Alpaca([trade(101), book(100.9, 101.1), trade(102), trade(5, symbol="OTHER"), {"T": "subscription", "trades": ["NVDA"]}])
    shared, told = stream(alpaca, lambda shared, told: shared)
    [(quotes, traded)] = shared
    assert set(quotes) == traded == {"NVDA"} and (quotes["NVDA"]["last"], quotes["NVDA"]["bid"]) == (102, 100.9)
    assert alpaca.asked == [{"action": "subscribe", "trades": ["NVDA"], "quotes": ["NVDA"]}] and "streaming" in told[0]


def test_a_symbol_that_was_never_polled_is_not_invented():
    seen = []
    shared, _ = stream(Alpaca([trade(101)]), lambda shared, told: seen, known=lambda s: seen.append(s))
    assert seen and shared == []


def test_it_follows_the_watchlist_within_the_limit():
    lists = iter([["AMD", "F", "NVDA"], ["AMD", "NVDA"]])
    now = {"list": next(lists)}
    alpaca = Alpaca()

    def until(shared, told):
        if len(alpaca.asked) == 1:
            now["list"] = next(lists, now["list"])
        return len(alpaca.asked) == 3
    stream(alpaca, until, wanted=lambda: now["list"], limit=2)
    assert [(a["action"], a["trades"]) for a in alpaca.asked] == [
        ("subscribe", ["AMD", "F"]), ("unsubscribe", ["F"]), ("subscribe", ["NVDA"])]


def test_it_comes_back_after_a_lost_connection_and_says_so_once():
    alpaca = Alpaca([trade(101)], [trade(102)], [trade(103)])
    shared, told = stream(alpaca, lambda shared, told: any(q["NVDA"]["last"] == 103 for q, _ in shared))
    assert alpaca.connections == 3 and Counter(told).most_common(1)[0][1] == 1


@pytest.mark.parametrize("code", sorted(price_stream.NEVER_RETRY))
def test_refused_keys_are_not_tried_again(code):
    alpaca = Alpaca(refuse=code)
    _, told = stream(alpaca, lambda shared, told: told)
    assert alpaca.connections == 1 and "polled, not streamed" in told[0] and str(code) in told[0]


def test_a_full_connection_limit_is_tried_again():
    alpaca = Alpaca(refuse=406)
    _, told = stream(alpaca, lambda shared, told: alpaca.connections >= 3)
    assert told == []


def test_too_many_symbols_is_said_and_the_rest_goes_on():
    alpaca = Alpaca([{"T": "error", "code": 405, "msg": "symbol limit exceeded"}, trade(101)])
    shared, told = stream(alpaca, lambda shared, told: shared)
    assert shared and any("405" in t and "DESK_STREAM_SYMBOLS" in t for t in told)


# --- in the desk --------------------------------------------------------------------------------


@pytest.fixture
def hub(tmp_path):
    return desk.Hub(Journal(tmp_path / "desk.db"))


def test_the_desk_streams_only_when_asked_and_only_real_prices(hub, monkeypatch):
    assert hub.make_price_stream() is None, "off by default"
    monkeypatch.setenv("DESK_STREAM_SYMBOLS", "30")
    made = hub.make_price_stream()
    assert made.limit == 30 and made.url == "wss://stream.data.alpaca.markets/v2/iex"
    hub.remember({"NVDA": QUOTE, "AMD": {**QUOTE, "source": "yahoo_finance"}})
    assert made.known("NVDA") is QUOTE and made.known("AMD") is None and made.known("F") is None
    monkeypatch.setenv("DESK_STREAM_SYMBOLS", "many")
    assert hub.make_price_stream() is None
    monkeypatch.setenv("DESK_STREAM_SYMBOLS", "30")
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    assert hub.make_price_stream() is None


def test_a_new_bid_does_not_make_an_old_last_price_usable(hub, monkeypatch):
    """Local fills use the last price: only a trade or a poll may call it fresh."""
    monkeypatch.setattr(market_feed, "get_quotes", lambda symbols: {})
    hub.remember({"NVDA": QUOTE})
    hub.quoted_at["NVDA"] -= 3600
    asyncio.run(hub.share_quotes({"NVDA": {**QUOTE, "bid": 99.95}}, set()))
    assert hub.last_quotes["NVDA"]["bid"] == 99.95 and hub.quotes_for(["NVDA"]) == {}
    asyncio.run(hub.share_quotes({"NVDA": {**QUOTE, "last": 101.0}}, {"NVDA"}))
    assert hub.quotes_for(["NVDA"])["NVDA"]["last"] == 101.0
