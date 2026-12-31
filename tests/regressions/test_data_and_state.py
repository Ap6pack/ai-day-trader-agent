"""Regressions for data provenance (D), flatten accounting (H) and stored state.

Each test asserts the INTENDED SAFE BEHAVIOUR; unfixed findings carry
`xfail(strict=True)` naming the finding id.
"""

from __future__ import annotations

import sqlite3
import threading

import pytest

from trader import alpaca, analysis, market_feed, newsbot
from trader.autotrader import AutoTrader, Limits, RunConfig
from trader.portfolios import PortfolioError
from .conftest import NOW, FakeBroker, decision

LIMITS = Limits(min_confidence=0.5, max_trades_per_day=5, cooldown_minutes=0,
                min_price=5, entry_cutoff_minutes=15, flatten_minutes=10)


# --- D: simulated or stale prices must not reach a broker order ------------


def test_d1a_analysis_result_carries_its_market_data_provenance(monkeypatch):
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    monkeypatch.setattr(analysis.jev_news, "is_configured", lambda: False)
    monkeypatch.setattr(analysis.dividends, "enabled", lambda: False)

    result = analysis.analyze("NVDA", capital=10_000)

    provenance = result.get("price_source") or result.get("source")
    assert provenance == "demo", (
        "analyze() reports no market-data provenance, so a caller about to send a "
        f"real order cannot tell simulated data from live. Got: {provenance!r}"
    )


def test_d1b_broker_modes_refuse_demo_sourced_prices(journal, portfolios, monkeypatch):
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    broker = FakeBroker(mode="paper")

    def demo_analyze(symbol, capital, held, capital_source=None):
        bars = market_feed.get_bars(symbol, "15Min", 50)
        assert bars["source"] == "demo"
        return decision(symbol=symbol, price=bars["bars"][-1]["close"])

    pilot = AutoTrader(journal, portfolios, analyze=demo_analyze, broker=broker,
                       limits=LIMITS, now=lambda: NOW,
                       quotes=lambda syms: {}, universe=lambda: ["NVDA"])
    pilot.run_cycle(RunConfig(["NVDA"], 60, "paper", "default"))

    assert broker.orders == [], (
        "a broker order was built from simulated data: "
        f"{broker.orders[0] if broker.orders else None}"
    )


@pytest.mark.parametrize("rec", ["BUY", "SELL"])
@pytest.mark.parametrize("source", ["demo", None, "caller"])
def test_d1b_orders_need_a_real_price_source(journal, portfolios, source, rec):
    """The label alone is enough, with demo mode off: an unknown source is refused too."""
    broker = FakeBroker(mode="live")
    pilot = AutoTrader(journal, portfolios, broker=broker, limits=LIMITS, now=lambda: NOW)
    result = pilot.act({**decision(rec=rec), "price_source": source}, RunConfig(["NVDA"], 60, "live"))
    assert "not real market data" in result["reason"] and broker.orders == []


@pytest.mark.parametrize("mode", ["paper", "live"])
def test_d1b_broker_modes_do_not_start_in_demo_mode(journal, portfolios, monkeypatch, mode):
    import asyncio

    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    pilot = AutoTrader(journal, portfolios, broker=FakeBroker(mode=mode), limits=LIMITS, now=lambda: NOW)
    with pytest.raises(ValueError, match="simulated"):
        asyncio.run(pilot.start(RunConfig(["NVDA"], 60, mode)))
    assert not pilot.running


def test_d1b_record_mode_still_works_on_demo_prices(journal, portfolios, monkeypatch):
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    pilot = AutoTrader(journal, portfolios, broker=FakeBroker(), limits=LIMITS, now=lambda: NOW)
    result = pilot.act({**decision(), "price_source": "demo"}, RunConfig(["NVDA"], 60, "record"))
    assert result["action"] == "buy" and portfolios.held("default", "NVDA") == 5


def test_d1a_a_price_from_the_quote_fallback_names_the_quote_source(monkeypatch):
    monkeypatch.setattr(analysis.jev_news, "is_configured", lambda: False)
    monkeypatch.setattr(analysis.dividends, "enabled", lambda: False)
    monkeypatch.setattr(market_feed, "get_bars", lambda *a: {"bars": [], "source": None})
    monkeypatch.setattr(market_feed, "get_quotes",
                        lambda syms: {"NVDA": {"last": 100.0, "source": "yahoo_finance"}})
    result = analysis.analyze("NVDA", capital=10_000)
    assert (result["current_price"], result["price_source"]) == (100.0, "yahoo_finance")


def test_d1c_a_freshness_check_alone_cannot_detect_simulated_data(monkeypatch):
    """Not a defect - a constraint on how D1a/D1b may be fixed.

    Simulated bars legitimately carry current timestamps; DemoMarket builds them
    from the wall clock on purpose, so the chart meets the quote. That means a
    bar-age guard, the obvious fix for "stale data reached an order", passes
    fabricated data unchanged. The feed already labels it, so the execution
    boundary has to consult `source`, not just the timestamp.

    Pinned as a passing test rather than an xfail: making this fail would mean
    falsifying demo timestamps, which is not the fix anyone wants.
    """
    import time

    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    bars = market_feed.get_bars("NVDA", "1Min", 20)

    assert bars["source"] == "demo", "the feed must label simulated data at source"
    newest_age = time.time() - bars["bars"][-1]["time"]
    assert newest_age < 300, (
        "demo bars are timestamped as current, so any fix for D1a/D1b that keys "
        "only off bar age would admit them"
    )


# --- H2: a failed flatten must not be recorded as a success ----------------


def test_h2_a_partially_failed_flatten_is_not_counted_as_closed(journal, monkeypatch):
    """Drives the real alpaca.close_all_positions: Alpaca answers DELETE /v2/positions
    with HTTP 207 and one status per symbol, and a refusal must not end the retries."""
    from datetime import datetime, timezone

    answers = [
        [{"symbol": "AAPL", "status": 200}, {"symbol": "TSLA", "status": 500},
         {"symbol": "NVDA", "status": 403}],
        [{"symbol": "TSLA", "status": 200}, {"symbol": "NVDA", "status": 200}],
    ]
    calls = []

    def fake_request(method, url, **kwargs):
        calls.append(method)
        return answers[len(calls) - 1]

    monkeypatch.setattr(alpaca, "_request", fake_request)

    class RealFlattenBroker(FakeBroker):
        def flatten_owned(self, prefix):
            return alpaca.close_all_positions()

    # 19:52Z is 15:52 ET: eight minutes before the 16:00 close, so the flatten
    # window (NEWSBOT_FLATTEN_MINUTES, default 10) is open.
    pre_close = datetime(2026, 9, 28, 19, 52, tzinfo=timezone.utc)
    settings = newsbot.load_settings({"NEWSBOT_EXECUTION": "paper"})
    bot = newsbot.NewsBot(settings, journal=journal, broker=RealFlattenBroker(mode="paper"),
                          judge=lambda s, a: None, now=lambda: pre_close)

    with pytest.raises(alpaca.FlattenError, match="2 of 3 positions not closed"):
        bot.maybe_flatten()
    assert bot.maybe_flatten()["closed"] == 2, "the failed symbols were never retried"
    assert calls == ["DELETE", "DELETE"]


# --- portfolio ledger integrity --------------------------------------------


class _ReadSyncConnection:
    """A sqlite3 connection that pauses at its first portfolio read.

    Synchronising the *database reads* rather than the thread start is what
    makes this deterministic. Timing the threads leaves the interleaving to the
    scheduler, which reproduced the defect only intermittently.
    """

    def __init__(self, conn, arrive):
        self._conn = conn
        self._arrive = arrive
        self._paused = False

    def execute(self, sql, *args, **kwargs):
        cursor = self._conn.execute(sql, *args, **kwargs)
        if not self._paused and "FROM portfolios WHERE name" in sql:
            self._paused = True
            self._arrive()
        return cursor

    def __enter__(self):
        return self._conn.__enter__()

    def __exit__(self, *exc):
        return self._conn.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self._conn, name)


def test_p1_concurrent_fills_cannot_overspend_the_cash_balance(portfolios, monkeypatch):
    """Deterministic in both directions.

    Today: a deferred transaction lets both threads reach the read, the barrier
    trips, both act on the same stale balance.

    Once BEGIN IMMEDIATE lands: the second thread blocks acquiring the write
    lock *before* its read, so the barrier times out, the first fill completes,
    and the second reads the true balance and is rejected. The timeout is the
    fixed path, not a failure - which is why it is caught rather than asserted.
    """
    portfolios.create("race", 1000.0)
    both_have_read = threading.Barrier(2)

    def arrive():
        try:
            both_have_read.wait(timeout=1.0)
        except threading.BrokenBarrierError:
            pass        # correctly serialized: the other thread never got here

    real_connect = type(portfolios)._connect

    def syncing_connect(self):
        return _ReadSyncConnection(real_connect(self), arrive)

    monkeypatch.setattr(type(portfolios), "_connect", syncing_connect)

    accepted, rejected, crashed = [], [], []

    def buy():
        try:
            portfolios.record_fill("race", "AAPL", "buy", 10, 100.0)   # $1,000 each
            accepted.append(1)
        except PortfolioError:
            rejected.append(1)
        except BaseException as exc:                                   # noqa: BLE001
            crashed.append(exc)

    threads = [threading.Thread(target=buy) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    # A worker that died proves nothing either way, so fail loudly instead of
    # letting an empty result satisfy the assertion below.
    assert not crashed, f"worker raised an unexpected exception: {crashed!r}"
    assert not any(t.is_alive() for t in threads), "a worker never finished"
    assert len(accepted) + len(rejected) == 2, "both workers must reach a verdict"

    view = portfolios.get("race")
    held = view["holdings"][0]["qty"] if view["holdings"] else 0
    assert len(accepted) == 1 and len(rejected) == 1, (
        f"{len(accepted)} of 2 $1,000 buys were accepted against $1,000 of cash"
    )
    assert view["cash"] == 0.0 and held == 10, (
        f"ledger disagrees with itself: cash={view['cash']}, held={held}, "
        f"accepted={len(accepted)}"
    )


def test_portfolio_rejects_an_oversized_buy_when_uncontended(portfolios):
    """The sequential path is correct; pinned so a concurrency fix cannot
    regress it."""
    portfolios.create("solo", 1000.0)
    portfolios.record_fill("solo", "AAPL", "buy", 10, 100.0)
    with pytest.raises(PortfolioError, match="Not enough cash"):
        portfolios.record_fill("solo", "AAPL", "buy", 10, 100.0)
    assert portfolios.get("solo")["cash"] == 0.0


# --- H1: the scoring window ------------------------------------------------


def test_unscored_decisions_returns_rows_strictly_before_its_cutoff(journal):
    """The query is correct and stays correct: `older_than` means what it says.

    H1 is about the cutoff the *caller* chooses, not about this contract, so it
    is pinned here to keep a fix for H1 from loosening the query underneath it.
    """
    from datetime import datetime, timezone

    ten_am_et = datetime(2026, 9, 28, 14, 0, tzinfo=timezone.utc)
    journal.add_decision("NVDA", "buy", 100.0, thesis="intraday", now=ten_am_et)

    before = datetime(2026, 9, 28, 13, 0, tzinfo=timezone.utc)
    after = datetime(2026, 9, 28, 20, 20, tzinfo=timezone.utc)   # 16:20 ET
    assert journal.unscored_decisions(older_than=before) == []
    assert [r["symbol"] for r in journal.unscored_decisions(older_than=after)] == ["NVDA"]


def test_h1_the_pending_command_lists_same_day_decisions_after_the_close(
    journal, monkeypatch, capsys
):
    from datetime import datetime, timezone

    from trader import journal as journal_module

    ten_am_et = datetime(2026, 9, 28, 14, 0, tzinfo=timezone.utc)
    journal.add_decision("NVDA", "buy", 100.0, thesis="intraday", now=ten_am_et)

    # Run the actual CLI the scoring cron invokes, with the clock at 16:20 ET.
    score_time = datetime(2026, 9, 28, 20, 20, tzinfo=timezone.utc)
    monkeypatch.setattr(journal_module, "_now", lambda: score_time)
    monkeypatch.setattr(journal_module, "Journal", lambda *a, **k: journal)

    assert journal_module.main(["pending"]) == 0
    listed = capsys.readouterr().out

    assert "NVDA" in listed, (
        "`journal pending` at 16:20 ET does not list the decision made at 10:00 ET, "
        "so the after-close scoring run skips the very session it exists to score"
    )


@pytest.mark.parametrize("now, expected", [
    ("2026-09-28T15:59:59-04:00", "2026-09-28T00:00:00-04:00"),   # still trading
    ("2026-09-28T16:00:00-04:00", "2026-09-28T16:00:00-04:00"),
    ("2026-09-28T23:30:00-04:00", "2026-09-28T16:00:00-04:00"),   # already the 29th in UTC
    ("2026-12-28T16:20:00-05:00", "2026-12-28T16:00:00-05:00"),   # winter time
])
def test_h1_todays_decisions_can_be_scored_only_after_the_close(now, expected):
    from datetime import datetime

    from trader.journal import scoring_cutoff

    assert scoring_cutoff(datetime.fromisoformat(now)) == datetime.fromisoformat(expected)


def test_p1_concurrent_sells_cannot_sell_the_same_shares(portfolios):
    portfolios.create("sells", 1000.0)
    portfolios.record_fill("sells", "AAPL", "buy", 10, 100.0)
    accepted, rejected = [], []

    def sell():
        try:
            accepted.append(portfolios.record_fill("sells", "AAPL", "sell", 10, 100.0))
        except PortfolioError:
            rejected.append(1)

    threads = [threading.Thread(target=sell) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert (len(accepted), len(rejected)) == (1, 3)
    assert portfolios.get("sells")["cash"] == 1000.0 and portfolios.held("sells", "AAPL") == 0
