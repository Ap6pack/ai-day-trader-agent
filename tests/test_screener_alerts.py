from datetime import datetime, timedelta, timezone

import pytest

from trader import alerts, halt, market_feed, screener, studies
from trader.alerts import AlertError, Alerts

END = datetime(2026, 9, 28, 18, 0, tzinfo=timezone.utc)      # 14:00 ET, Monday


def bars(closes, end=END, seconds=900):
    n = len(closes)
    return [{"time": int(end.timestamp()) - seconds * (n - i), "open": c, "high": c, "low": c, "close": c, "volume": 100}
            for i, c in enumerate(closes)]


def feed(**symbols):
    return lambda names, tf, limit: {s: {"symbol": s, "timeframe": tf, "source": "alpaca", "bars": bars(c)}
                                     for s, c in symbols.items() if s in names}


@pytest.fixture
def store(tmp_path):
    return Alerts(tmp_path / "a.db")


def test_screen_matches_on_completed_bars_newest_first(monkeypatch):
    monkeypatch.setattr(market_feed, "get_many_bars", feed(UP=[1, 1, 1, 5, 6, 7], NEW=[1, 1, 1, 1, 1, 7], DOWN=[9] * 6, X=[1]))
    result = screener.screen("close > sma(close, 3)", ["UP", "NEW", "DOWN", "X", "GONE"], columns=["close - 1"], now=END)
    assert [(m["symbol"], m["bars_true"]) for m in result["matches"]] == [("NEW", 1), ("UP", 3)]
    assert result["matches"][0]["close - 1"] == 6
    assert result["not_enough_data"] == ["X", "GONE"], "no answer must not read as no match"


def test_screen_refuses_a_number_and_unknown_symbols():
    with pytest.raises(studies.ExpressionError):
        screener.screen("close", ["A"])
    with pytest.raises(ValueError):
        screener.universe(symbols=["../etc"])
    assert len(set(screener.LIQUID)) == len(screener.LIQUID) >= 100


def test_every_preset_runs(monkeypatch):
    monkeypatch.setattr(market_feed, "get_many_bars", feed(A=[10 + i % 7 for i in range(300)]))
    for text in studies.reference()["examples"].values():
        screener.screen(text, ["A"], now=END)


def test_price_alert_fires_once_and_stops(store):
    store.add("nvda", above=200, note="breakout")
    assert store.check_prices({"NVDA": {"last": 199.9}}) == [] and store.check_prices({}) == []
    [hit] = store.check_prices({"NVDA": {"last": 200.0}})
    assert hit["message"] == "NVDA above 200 at 200 · breakout"
    assert store.check_prices({"NVDA": {"last": 210}}) == [] and store.list(active_only=True) == []


def test_repeating_alert_waits_for_the_price_to_come_back(store):
    store.add("NVDA", below=100, repeats=True)
    prices = [99, 98, 101, 99]
    assert [len(store.check_prices({"NVDA": {"last": p}})) for p in prices] == [1, 0, 0, 1]


def test_condition_alert_fires_when_it_turns_true(store):
    store.add("NVDA", when="close > 100", repeats=True)
    fired = lambda closes, end: len(store.check_conditions(end, lambda s, tf, n: {"NVDA": {"bars": bars(closes, end)}}))
    step = timedelta(minutes=15)
    assert fired([99, 99], END) == 0
    assert fired([99, 99, 101], END + step) == 1
    assert fired([99, 99, 101], END + step) == 0, "the same bar must not fire twice"
    assert fired([99, 99, 101, 102], END + 2 * step) == 0, "still true is not news"
    # The desk was off for three bars, and it crossed in between.
    assert fired([99, 99, 101, 102, 99, 103, 104], END + 5 * step) == 1


def test_a_condition_already_true_fires_at_the_first_check(store):
    store.add("NVDA", when="close > 100")
    assert len(store.check_conditions(END, feed(NVDA=[101, 102]))) == 1


def test_alert_without_data_says_so(store):
    store.add("ZZZZ", when="close > 1")
    assert store.check_conditions(END, feed()) == [] and store.list()[0]["error"] == "no price bars"


@pytest.mark.parametrize("bad", [dict(), dict(above=1, below=2), dict(above=-1), dict(above=float("nan")), dict(above=True, below=1),
                                 dict(when="close"), dict(when="import os"), dict(when="close > 1", timeframe="7Min")])
def test_bad_alerts_are_refused(store, bad):
    with pytest.raises(AlertError):
        store.add("NVDA", **bad)
    with pytest.raises(AlertError):
        store.add("NV DA; drop", above=1)


def test_alert_limit(store, monkeypatch):
    monkeypatch.setattr(alerts, "MAX_ACTIVE", 1)
    first = store.add("A", above=1)
    with pytest.raises(AlertError, match="At most"):
        store.add("B", above=1)
    assert store.delete(first["id"]) and not store.delete(first["id"])
