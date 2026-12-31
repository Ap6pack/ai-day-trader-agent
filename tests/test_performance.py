from datetime import datetime, timedelta, timezone

import pytest

from trader import performance
from trader.journal import MARKET_TZ, Journal

DAY = datetime(2026, 9, 28, 9, 30, tzinfo=MARKET_TZ)
NOW = datetime(2026, 9, 28, 22, 0, tzinfo=timezone.utc)


def bars(closes, day=DAY, spread=0.2):
    return [{"time": int((day + timedelta(minutes=5 * i)).timestamp()), "open": c, "high": c + spread,
             "low": c - spread, "close": c, "volume": 1} for i, c in enumerate(closes)]


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "j.db")


def decide(journal, minutes=0, symbol="NVDA", action="buy", price=100.0, stop=98.0, target=103.0, mode="autotrader-paper",
           confidence=0.7, day=DAY):
    return journal.add_decision(symbol=symbol, action=action, confidence=confidence, price=price, thesis="t", mode=mode,
                                stop=stop, target=target, now=(day + timedelta(minutes=minutes)).astimezone(timezone.utc))


def history(**prices):
    return lambda symbols, tf, days: {"bars": {s: b for s, b in prices.items() if s in symbols}, "errors": [], "source": "alpaca"}


def row(journal, i=0):
    return dict(journal.scored_decisions(None)[i])


@pytest.mark.parametrize("closes, expected, why", [
    ([100, 101, 103, 90], 0.03, "target"), ([100, 101, 104, 90], 0.04, "target"), ([100, 97, 110], -0.02, "stop"), ([100, 101, 102], 0.02, "end of day"),
    ([100, 95, 95], -0.05, "stop")])
def test_a_buy_exits_as_its_bracket_would(journal, closes, expected, why):
    decide(journal)
    prices = bars(closes, spread=0.01)
    # Trades through the level inside the bar. The other stop and target cases open beyond it.
    if closes[1] == 97:
        prices[1]["open"] = 99.5
    if closes[2] == 103:
        prices[2]["open"] = 102
    assert performance.score(journal, NOW, history(NVDA=prices, SPY=bars([500, 505, 505, 505][:len(closes)])))["scored"] == 1
    r = row(journal)
    assert r["result_return"] == pytest.approx(expected) and r["result_exit"] == why
    assert r["market_return"] == pytest.approx(0.01)


def test_the_stop_wins_a_bar_that_touches_both(journal):
    decide(journal)
    performance.score(journal, NOW, history(NVDA=[{**bars([100])[0], "high": 110, "low": 90}]))
    assert row(journal)["result_exit"] == "stop"


def test_prices_before_the_decision_are_not_used(journal):
    decide(journal, minutes=11)
    performance.score(journal, NOW, history(NVDA=bars([100, 50, 200, 101, 102])))
    assert row(journal)["result_return"] == pytest.approx(0.02)


def test_an_unfinished_day_and_demo_prices_are_not_scored(journal):
    decide(journal)
    before_close = datetime(2026, 9, 28, 19, 0, tzinfo=timezone.utc)
    assert performance.score(journal, before_close, history(NVDA=bars([100, 101])))["pending"] == 0
    demo = lambda *a: {"bars": {"NVDA": bars([100, 101])}, "errors": [], "source": "demo"}
    assert performance.score(journal, NOW, demo)["scored"] == 0 and journal.scored_decisions(None) == []


def test_what_cannot_be_scored_leaves_the_queue_without_an_invented_result(journal):
    decide(journal)
    assert performance.score(journal, NOW, history())["scored"] == 0
    assert len(journal.unscored_decisions(NOW)) == 1, "the source may have it tomorrow"
    performance.score(journal, NOW + timedelta(days=8), history())
    assert journal.unscored_decisions(NOW + timedelta(days=8)) == []
    assert performance.report(journal, now=NOW + timedelta(days=8))["sources"] == []


def test_repeated_signals_are_one_trade_and_sources_stay_apart(journal):
    for minutes in (0, 5, 10):
        decide(journal, minutes, stop=None, target=None)
    decide(journal, 0, mode="newsbot-paper", stop=None, target=None)
    for minutes in (0, 5):
        decide(journal, minutes, action="sell")
    performance.score(journal, NOW, history(NVDA=bars([100, 100, 100, 101]), SPY=bars([500] * 4)))
    report = performance.report(journal, now=NOW)
    auto, news = report["sources"]
    assert (auto["signals"], auto["stats"]["trades"], news["stats"]["trades"]) == (3, 1, 1)
    assert auto["stats"]["mean_bps"] == pytest.approx(100 - performance.COST_BPS)
    assert auto["exit_signals"] == {"n": 1, "right": 0, "mean_bps": pytest.approx(-100)}
    assert "Too early to tell" in auto["verdict"]


def test_verdicts_need_evidence_and_a_better_result_than_spy(journal):
    def fill(mode, returns, market):
        for i, r in enumerate(returns):
            d = decide(journal, mode=mode, day=DAY - timedelta(days=i % 40), symbol="ABCDEFGHIJ"[i // 40])
            journal.set_outcome(d, 100 * (1 + r), 100, NOW)
            journal.set_result(d, r, "end of day", int((DAY - timedelta(days=i % 40, hours=-6)).timestamp()), market)
    fill("winner", [0.01, 0.004] * 60, 0.0)
    fill("coin", [0.02, -0.019] * 60, 0.0)
    fill("loser", [-0.01, 0.002] * 60, 0.0)
    fill("beta", [0.01, 0.004] * 60, 0.02)
    verdicts = {s["source"]: s["verdict"] for s in performance.report(journal, now=NOW)["sources"]}
    assert "more than chance" in verdicts["winner"] and "Losing" in verdicts["loser"]
    assert "SPY did better" in verdicts["beta"] and "more than chance" not in verdicts["coin"]


def test_win_rate_range_is_wide_when_there_is_little_to_go_on():
    assert performance.wilson(0, 0) is None
    low, high = performance.wilson(3, 3)
    assert low < 0.6 and high == 1.0
