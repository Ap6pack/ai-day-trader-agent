"""The study language: same answers as the live indicators, no look-ahead, no code execution."""

import math
import random
from datetime import datetime, timedelta

import pytest

from trader import studies, technicals
from trader.studies import MARKET_TZ, ExpressionError, Frame, parse


def make_bars(sessions=4, seed=1, minutes=15, start=datetime(2026, 3, 2, 9, 30, tzinfo=MARKET_TZ)):
    rng, price, bars = random.Random(seed), 100.0, []
    for d in range(sessions):
        for i in range(390 // minutes):
            o = price
            price *= math.exp(rng.gauss(0, 0.004))
            bars.append({"time": int((start + timedelta(days=d, minutes=i * minutes)).timestamp()), "open": o,
                         "high": max(o, price) * 1.001, "low": min(o, price) * 0.999, "close": price,
                         "volume": rng.randint(1000, 9000)})
    return bars


BARS = make_bars()


def closes(*values):
    start = int(datetime(2026, 3, 2, 9, 30, tzinfo=MARKET_TZ).timestamp())
    return [{"time": start + 900 * i, "open": v, "high": v, "low": v, "close": v, "volume": 100}
            for i, v in enumerate(values)]


@pytest.mark.parametrize("expression, key", [
    ("rsi(14)", "rsi"), ("macd()", "macd"), ("macd_signal", "macd_signal"), ("sma(close, 20)", "sma_20"),
    ("ema(close, 20)", "ema_20"), ("atr(14)", "atr"), ("close", "current_price")])
def test_matches_the_live_indicators(expression, key):
    assert parse(expression).last(BARS) == pytest.approx(technicals.indicators(BARS)[key], rel=1e-9)


def test_desk_rule_matches_the_live_signal_on_every_bar():
    frame = Frame(BARS)
    buy, sell = parse("desk_buy(0.2)").series(frame), parse("desk_sell(0.2)").series(frame)
    seen = set()
    for i in range(1, len(BARS)):
        live = technicals.technical_signal(BARS[:i + 1])["signal"]
        seen.add(live)
        assert (buy[i], sell[i]) == (live == "BUY", live == "SELL")
    assert {"BUY", "SELL"} <= seen


def all_calls():
    for name, fn in studies.FUNCTIONS.items():
        args = [{"series": "close", "cond": "close > open"}.get(kind, f"{default:g}" if default else "5")
                for _, kind, default in fn.params]
        yield f"{name}({', '.join(args)})"


@pytest.mark.parametrize("expression", [*all_calls(), *studies.FIELDS, *studies.reference()["examples"].values()])
def test_later_bars_never_change_an_earlier_value(expression):
    full = parse(expression).series(BARS)
    assert len(full) == len(BARS)
    for cut in (1, 30, 57, 90):
        assert parse(expression).series(BARS[:cut]) == full[:cut]


def test_operators_offsets_and_crosses():
    bars = closes(1, 2, 3, 2, 5)
    assert parse("close[1]").series(bars) == [None, 1, 2, 3, 2]
    assert parse("close + 2 * 3").last(bars) == 11
    assert parse("-(close - 1) / 2").last(bars) == -2
    assert parse("close crosses above 2.5").series(bars) == [None, False, True, False, True]
    assert parse("close crosses below 2.5").series(bars) == [None, False, False, True, False]
    assert parse("not close > 2 or close == 5").series(bars) == [True, True, False, True, True]
    assert parse("highest(close, 3)[1]").last(bars) == 3
    assert parse("bars_since(close == 3)").series(bars) == [None, None, 0, 1, 2]
    assert parse("count(close > 1, 3)").last(bars) == 3


def test_missing_history_never_counts_as_true():
    bars = closes(1, 2, 3)
    for text in ("close > sma(close, 50)", "close < sma(close, 50)", "not close > sma(close, 50)"):
        assert parse(text).last(bars) is None
    # An impossible half still decides an `and`, a true half decides an `or`.
    assert parse("close > 99 and close > sma(close, 50)").last(bars) is False
    assert parse("close > 0 or close > sma(close, 50)").last(bars) is True
    assert parse("1 / (close - close) > 0").last(bars) is None


def test_session_fields_restart_each_day():
    bars = make_bars(sessions=2)
    n = len(bars) // 2
    f = Frame(bars)
    assert parse("minutes").series(f)[0] == 0 and parse("minutes").series(f)[n] == 0
    assert parse("prev_close").series(f)[n] == bars[n - 1]["close"]
    assert parse("prev_close").series(f)[0] is None
    b = bars[n]
    assert parse("vwap").series(f)[n] == pytest.approx((b["high"] + b["low"] + b["close"]) / 3)
    assert parse("day_high").series(f)[n] == b["high"]


def test_opening_range_appears_only_once_complete():
    f = Frame(BARS)
    values = parse("or_high(30)").series(f)
    assert values[0] is None
    assert values[1] == max(BARS[0]["high"], BARS[1]["high"])
    assert values[20] == values[1]


def test_thinkscript_names_work():
    f = Frame(BARS)
    assert parse("Average(CLOSE, 10)").series(f) == parse("sma(close, 10)").series(f)
    assert parse("ExpAverage(close, 9)").series(f) == parse("ema(close, 9)").series(f)
    assert parse("rsi(close, 14)").series(f) == parse("rsi(14)").series(f)


@pytest.mark.parametrize("text, says", [
    ("close[-1] > 2", "future"), ("import os", "Unknown name"), ("close >", "ends too early"),
    ("rsi(14)", "not a condition"), ("__class__ > 1", "Did not expect"), ("close and 1", "needs a condition"),
    ("smaa(close, 3) > 1", "Did you mean sma"), ("sma(close, 99999) > 1", "between"), ("close < open < high", "two values"),
    ("sma() > 1", "needs x"), ("a" * 2000, "under"), ("(" * 60 + "1" + ")" * 60, "nested"), ("close; 1", "Cannot read"),
    ("", "Write a condition"), ("close.real > 1", "Cannot read"), ("1 2", "Did not expect"), ("sma(close, 2.5) > 1", "whole number")])
def test_bad_expressions_are_refused_in_plain_words(text, says):
    with pytest.raises(ExpressionError, match=says):
        parse(text, condition=True)


def test_flat_prices_do_not_divide_by_zero():
    bars = closes(*[10] * 60)
    f = Frame(bars)
    for expression in all_calls():
        parse(expression).series(f)
    assert parse("rsi(14)").last(f) == 50 and parse("stoch_k()").last(f) == 50
