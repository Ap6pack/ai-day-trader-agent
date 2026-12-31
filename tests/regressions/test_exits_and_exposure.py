"""Exits must never be held back by entry limits, and entries must be held back by the book.

Findings J1-J8 in FINDINGS.md."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from tests.regressions.conftest import MARKET_OPEN, NOW, FakeBroker, decision
from trader import alpaca, analysis, halt, market_feed, newsbot
from trader.autotrader import ORDER_EVENT, AutoTrader, Limits, RunConfig

RECORD = RunConfig(["NVDA"], 300, "record")
PAPER = RunConfig(["NVDA"], 300, "paper")
LIMITS = Limits(cooldown_minutes=30, max_trades_per_day=1)


class Desk:
    def __init__(self, journal, portfolios, limits=LIMITS):
        self.price, self.clock, self.events = {"NVDA": 100.0}, [NOW], []
        self.journal, self.portfolios, self.broker = journal, portfolios, FakeBroker()
        self.trader = AutoTrader(journal, portfolios, publish=self.events.append, broker=self.broker,
                                 quotes=lambda syms: {s: {"last": self.price[s]} for s in syms if s in self.price},
                                 limits=limits, now=lambda: self.clock[0])

    def held(self, symbol="NVDA"):
        return self.portfolios.held("default", symbol)


@pytest.fixture
def desk(journal, portfolios):
    return Desk(journal, portfolios)


def test_j1_an_exit_ignores_the_cooldown_and_the_daily_cap(desk):
    assert desk.trader.act(decision(), RECORD)["action"] == "buy"
    # One buy uses up the day's cap of 1 and starts the cooldown. The exit still goes.
    assert desk.trader.act(decision(rec="SELL"), RECORD)["action"] == "sell"
    assert desk.held() == 0
    blocked = desk.trader.act(decision("AMD"), RECORD)
    assert "daily trade limit" in blocked["reason"], "the cap must still hold back new buys"


def test_j1_the_cap_counts_buys_not_exits(desk):
    desk.trader.limits = Limits(cooldown_minutes=0, max_trades_per_day=2)
    for _ in range(2):
        assert desk.trader.act(decision(), RECORD)["action"] == "buy"
        assert desk.trader.act(decision(rec="SELL"), RECORD)["action"] == "sell"
    assert desk.trader.status()["trades_today"] == 2


@pytest.mark.parametrize("price, exit_price, why", [(95.0, 95.0, "stop"), (110.0, 106.0, "target")])
def test_j2_record_mode_obeys_its_stop_and_target(desk, price, exit_price, why):
    desk.trader.act(decision(), RECORD)          # stop 96, target 106
    desk.trader.watch(RECORD)
    assert desk.held() == 5, "sold although neither level was reached"
    desk.price["NVDA"] = price
    desk.trader.watch(RECORD)
    assert desk.held() == 0
    fill = desk.portfolios.fills("default")[0]
    assert fill["price"] == exit_price and why in fill["note"]


def test_j2_record_mode_is_flat_at_the_close(desk):
    desk.trader.act(decision(), RECORD)
    desk.portfolios.record_fill("default", "AMD", "buy", 1, 100.0, source="manual")
    desk.price["AMD"] = 100.0
    desk.clock[0] = datetime(2026, 9, 28, 19, 51, tzinfo=timezone.utc)  # 15:51 ET
    assert desk.trader.maybe_flatten(RECORD) == 1
    assert desk.held() == 0 and desk.held("AMD") == 1, "it must not sell what you added yourself"


def test_j2_a_flatten_without_a_price_is_tried_again(desk):
    desk.trader.act(decision(), RECORD)
    price = desk.price.pop("NVDA")
    desk.clock[0] = datetime(2026, 9, 28, 19, 51, tzinfo=timezone.utc)
    assert desk.trader.maybe_flatten(RECORD) is None and desk.held() == 5
    desk.price["NVDA"] = price
    assert desk.trader.maybe_flatten(RECORD) == 1 and desk.held() == 0


def test_j3_a_held_symbol_is_not_bought_again(desk):
    desk.trader.limits = Limits(cooldown_minutes=0, max_trades_per_day=10)
    desk.trader.analyze = lambda symbol, capital, held, capital_source: decision(symbol)
    desk.trader.run_cycle(RECORD)
    [second] = desk.trader.run_cycle(RECORD)
    assert "already holding" in second["reason"] and desk.held() == 5


def test_j4_open_positions_and_exposure_are_capped(desk):
    desk.trader.limits = Limits(cooldown_minutes=0, max_trades_per_day=99, max_positions=3)
    desk.price.update({s: 100.0 for s in ("AMD", "MU", "F")})
    results = [desk.trader.act(decision(s), RECORD) for s in ("NVDA", "AMD", "MU", "F")]
    assert [r["action"] for r in results] == ["buy", "buy", "buy", "none"]
    assert "positions open" in results[3]["reason"]
    desk.trader.limits = Limits(cooldown_minutes=0, max_trades_per_day=99, max_exposure_pct=35)
    assert "exposure" in desk.trader.act(decision("F"), RECORD)["reason"]   # 40% of $5,000


def test_j4_paper_mode_counts_its_own_positions_at_the_broker(desk):
    desk.trader.limits = Limits(cooldown_minutes=0, max_positions=2)
    desk.broker.owned = {"AMD": {"qty": 5.0}, "MU": {"qty": 0.0, "open_order_ids": ["x"]}}
    assert "2 positions open" in desk.trader.act(decision(), PAPER)["reason"]
    assert desk.broker.orders == []


def test_j5_a_losing_day_stops_new_buys_but_not_exits(desk):
    desk.trader.limits = Limits(cooldown_minutes=0, max_trades_per_day=9)
    desk.trader.act(decision(qty=20), RECORD)       # $2,000 of $5,000
    desk.price["NVDA"] = 94.0                       # down $120, 2.4%
    assert "down $" in desk.trader.act(decision("AMD", qty=1), RECORD)["reason"]
    assert desk.trader.act(decision(rec="SELL", qty=20, price=94.0), RECORD)["action"] == "sell"


def test_j6_the_news_bot_closes_only_its_own_paper_positions(journal):
    class Broker(FakeBroker):
        def close_all_positions(self):
            raise AssertionError("closed positions the bot did not open")

    broker = Broker()
    broker.owned = {"NVDA": {"qty": 5.0}}
    broker.positions_held = {"NVDA": 5.0, "YOURS": 100.0}
    pre_close = datetime(2026, 9, 28, 19, 52, tzinfo=timezone.utc)
    bot = newsbot.NewsBot(newsbot.load_settings({"NEWSBOT_EXECUTION": "paper"}), journal=journal, broker=broker,
                          judge=lambda s, a: None, now=lambda: pre_close)
    assert bot.maybe_flatten()["closed"] == 1


def bars(n, end, seconds=900, last=None):
    out = [{"time": int(end.timestamp()) - seconds * (n - 1 - i), "open": 100 + i * 0.1, "high": 101 + i * 0.1,
            "low": 99 + i * 0.1, "close": 100 + i * 0.1, "volume": 1000} for i in range(n)]
    if last:
        out[-1]["close"] = last
    return out


def test_j7_signals_ignore_the_bar_still_forming(monkeypatch):
    now = datetime(2026, 9, 28, 18, 7, tzinfo=timezone.utc)                      # 14:07 ET
    forming = datetime(2026, 9, 28, 18, 0, tzinfo=timezone.utc)
    seen = {}

    def feed(last):
        rows = bars(18, forming, last=last)
        closed = market_feed.closed_bars(rows, "15Min", now)
        assert closed == rows[:-1]
        return closed

    assert feed(50.0) == feed(500.0), "a half-made bar changed what the signal sees"

    real = market_feed.signal_bars
    monkeypatch.setattr(market_feed, "signal_bars", lambda f, now_=None: seen.setdefault("bars", real(f, now)))
    monkeypatch.setattr(market_feed, "get_bars", lambda s, tf, limit: {
        "symbol": s, "timeframe": tf, "source": "alpaca", "bars": bars(18, forming, last=123.0)})
    result = analysis.analyze("NVDA", 1000, dividend_rows=[], articles=[])
    assert seen["bars"][-1]["time"] == int(forming.timestamp()) - 900
    assert result["current_price"] == 123.0, "orders still need the latest price"


def test_j7_pre_market_and_evening_bars_are_left_out():
    day = datetime(2026, 9, 28, tzinfo=timezone.utc)
    rows = [{"time": int((day + timedelta(minutes=15 * i)).timestamp()), "close": 1} for i in range(96)]
    kept = market_feed.regular_session(rows, "15Min")
    assert len(kept) == 26                                                       # 09:30 to 16:00 ET
    assert kept[0]["time"] == int((day + timedelta(hours=13, minutes=30)).timestamp())
    hourly = [r for r in rows if r["time"] % 3600 == 0]
    assert len(market_feed.regular_session(hourly, "1Hour")) == 7                # 09:00 holds the open


def test_j7_a_daily_bar_counts_only_after_the_close():
    midnight_et = int(datetime(2026, 9, 28, 4, 0, tzinfo=timezone.utc).timestamp())
    rows = [{"time": midnight_et - 86400 * 3, "close": 1}, {"time": midnight_et, "close": 2}]
    before = datetime(2026, 9, 28, 19, 59, tzinfo=timezone.utc)
    assert len(market_feed.closed_bars(rows, "1Day", before)) == 1
    assert len(market_feed.closed_bars(rows, "1Day", before + timedelta(minutes=1))) == 2


def test_j8_a_dividend_cannot_lead_a_day_trade():
    today = datetime.now(timezone.utc).date()
    rows = [{"ex_date": (today - timedelta(days=80 + 90 * i)).isoformat(), "rate": 2.5} for i in range(3)]
    rows.append({"ex_date": (today + timedelta(days=2)).isoformat(), "rate": 2.5})
    kw = dict(bars=bars(60, NOW), articles=[], dividend_rows=rows)
    day_trade = analysis.analyze("KO", 1000, **kw)
    assert day_trade["primary_strategy"] != "dividend"
    assert "held overnight" in day_trade["all_signals"]["dividend"]["reason"]
    assert analysis.analyze("KO", 1000, day_trade=False, **kw)["primary_strategy"] == "dividend"


# --- the kill switch ------------------------------------------------------------------------


@pytest.fixture
def sent(monkeypatch):
    calls = []
    monkeypatch.setattr(alpaca, "_request", lambda method, url, **kw: calls.append(kw.get("json")) or {"id": "1"})
    return calls


def test_halt_stops_every_way_in_and_no_way_out(desk, journal, sent):
    halt.halt("test")
    with pytest.raises(halt.HaltedError, match="test"):
        alpaca.submit_order(alpaca.market_order_payload("NVDA", "buy", 1))
    alpaca.submit_order(alpaca.market_order_payload("NVDA", "sell", 1))
    assert [p["side"] for p in sent] == ["sell"]

    assert "halted" in desk.trader.act(decision(), RECORD)["reason"]
    desk.portfolios.record_fill("default", "NVDA", "buy", 5, 100.0)
    assert desk.trader.act(decision(rec="SELL"), RECORD)["action"] == "sell"

    bot = newsbot.NewsBot(newsbot.load_settings({"NEWSBOT_EXECUTION": "paper"}), journal=journal, broker=desk.broker,
                          judge=lambda s, a: None, now=lambda: NOW)
    assert "halted" in bot._check_limits("NVDA", 100.0)[0]
    assert halt.resume()["halted"] is False
    alpaca.submit_order(alpaca.market_order_payload("NVDA", "buy", 1))


def test_halt_covers_robinhood_buys(journal):
    from trader import config, guard

    limits = config.Limits(mode="live", max_order_usd=1000)
    order = {"symbol": "NVDA", "side": "buy", "quantity": 1, "limit_price": 100, "type": "limit"}
    journal.log_event("review", symbol="NVDA", side="buy", now=NOW)
    journal.log_event("review", symbol="NVDA", side="sell", now=NOW)
    assert guard.evaluate_order("place_equity_order", order, limits, journal, NOW).allowed
    halt.halt("test")
    assert not guard.evaluate_order("place_equity_order", order, limits, journal, NOW).allowed
    assert guard.evaluate_order("place_equity_order", {**order, "side": "sell"}, limits, journal, NOW).allowed


def test_halt_fails_closed_and_survives_odd_files(monkeypatch):
    halt.path().parent.mkdir(parents=True, exist_ok=True)
    halt.path().touch()
    assert halt.status() == {"halted": True, "reason": "halted by hand", "since": None, "by": None}
    first = halt.halt("second reason")
    assert first["reason"] == "halted by hand", "a second halt must not rewrite the first"
    halt.resume()
    halt.path().mkdir()  # not readable as a file
    assert halt.is_halted()


@pytest.mark.parametrize("payload, opens", [
    ({"side": "buy"}, True), ({"side": "sell"}, False), ({}, True), ({"order_class": "mleg"}, True),
    ({"side": "sell", "position_intent": "sell_to_open"}, True), ({"side": "buy", "position_intent": "buy_to_close"}, False),
    ({"legs": [{"position_intent": "sell_to_close"}, {"position_intent": "buy_to_close"}]}, False),
    ({"legs": [{"position_intent": "sell_to_close"}, {"position_intent": "buy_to_open"}]}, True), ({"legs": [{}]}, True)])
def test_what_counts_as_opening_risk(payload, opens):
    assert alpaca.opens_risk(payload) is opens
