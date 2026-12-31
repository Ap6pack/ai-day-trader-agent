"""The backtester, checked against trades worked out by hand."""

from datetime import datetime, timedelta

import pytest

from trader import backtest as bt
from trader.backtest import Costs, Plan
from trader.studies import MARKET_TZ
from tests.test_studies import make_bars

FREE = Costs(0)
OPEN = datetime(2026, 3, 2, 9, 30, tzinfo=MARKET_TZ)


def tape(*ohlc, day=0):
    return [{"time": int((OPEN + timedelta(days=day, minutes=15 * i)).timestamp()), "open": o, "high": h, "low": l,
             "close": c, "volume": 1000} for i, (o, h, l, c) in enumerate(ohlc)]


def run(plan, bars, costs=FREE, capital=1000.0, **kw):
    data = bars if isinstance(bars, dict) else {"X": bars}
    return bt.backtest(plan, data, costs, capital, baseline=False, **kw)


def plan(entry="close == 10", **kw):
    base = dict(stop_atr=None, target_atr=None, position_pct=100.0, day_trade=False)
    return Plan(entry, **{**base, **kw})


FLAT = (10, 10, 10, 10)


def only(result):
    assert len(result["trades"]) == 1, result["trades"]
    return result["trades"][0]


def test_signal_fills_at_the_next_open_not_at_the_signal_close():
    t = only(run(plan(max_bars=1), tape(FLAT, (12, 13, 11, 13), (13, 13, 13, 13))))
    assert (t["entry"], t["exit"], t["reason"]) == (12, 13, "time")


def test_stop_target_and_gap_fills():
    p = plan(stop_pct=10.0, target_pct=10.0)
    assert only(run(p, tape(FLAT, (20, 21, 17, 20), FLAT)))["exit"] == 18            # stop at its price
    gap = only(run(p, tape(FLAT, (20, 20, 19, 20), (15, 16, 14, 15), (15, 15, 15, 15))))
    assert (gap["exit"], gap["reason"]) == (15, "stop")                              # gapped through: the open
    assert only(run(p, tape(FLAT, (20, 23, 19, 21), (21, 21, 21, 21))))["exit"] == 22  # target
    assert only(run(p, tape(FLAT, (20, 21, 19, 20), (25, 26, 24, 25), (25, 25, 25, 25))))["exit"] == 25


def test_a_touch_is_not_a_target_fill_and_the_stop_wins_a_tie():
    p = plan(stop_pct=10.0, target_pct=10.0)
    touched = only(run(p, tape(FLAT, (20, 22, 19, 20), (20, 20, 20, 20))))
    assert touched["reason"] == "end of data"
    r = run(p, tape(FLAT, (20, 23, 17, 20), (20, 20, 20, 20)))
    assert only(r)["reason"] == "stop"
    assert any("same bar" in w for w in r["warnings"])


def test_costs_come_off_both_sides():
    t = only(run(plan(max_bars=1), tape(FLAT, (20, 20, 20, 20), (20, 20, 20, 20)), Costs(10, 0.01), capital=2000))
    assert t["entry"] == pytest.approx(20.02) and t["exit"] == pytest.approx(19.98)
    assert t["gross_ret"] == 0
    qty = 2000 / 20.02
    assert t["pnl"] == pytest.approx(-(0.04 + 0.02) * qty, abs=1e-3)


def test_short_side_mirrors_the_long_side():
    t = only(run(plan(side="short", stop_pct=10.0, target_pct=10.0), tape(FLAT, (20, 21, 17, 18), (18, 18, 18, 18))))
    assert (t["exit"], t["reason"]) == (18, "target") and t["pnl"] > 0


def test_trailing_stop_follows_and_never_loosens():
    bars = tape(*[(100, 101, 99, 100)] * 20, (100, 110, 100, 110), (110, 111, 109, 111), (111, 111, 60, 60), (60, 60, 60, 60))
    t = only(run(plan("close == 110", trail_atr=1.0), bars))
    assert t["reason"] == "trailing stop" and 105 < t["exit"] < 111


def test_day_trades_are_flat_by_the_close_and_never_open_on_the_last_bar():
    two_days = tape(*[FLAT] * 4) + tape(*[FLAT] * 4, day=1)
    r = run(plan(day_trade=True), two_days)
    assert [(t["reason"], t["bars"]) for t in r["trades"]] == [("end of day", 3)] * 2


def test_no_leverage_and_skipped_signals_are_counted():
    bars = {s: tape(*[FLAT] * 4) for s in "ABC"}
    r = run(plan(position_pct=60.0, max_positions=3), bars)
    assert sum(t["entry"] * t["qty"] for t in r["trades"]) <= 1000 + 1e-6
    assert any("skipped" in w for w in r["warnings"])
    assert {t["symbol"] for t in run(plan(position_pct=10.0, max_positions=2), bars)["trades"]} == {"A", "B"}


def test_risk_sizing_loses_the_chosen_percent_at_the_stop():
    r = run(plan(stop_pct=10.0, risk_pct=1.0), tape(FLAT, (20, 20, 10, 10), (10, 10, 10, 10)))
    assert r["trades"][0]["pnl"] == pytest.approx(-10, abs=0.01)       # 1% of 1000


def test_trades_already_closed_do_not_change_when_more_data_arrives():
    bars = make_bars(sessions=12, seed=5)
    p = Plan("close crosses above vwap", "close crosses below vwap")
    full = run(p, bars)["trades"]
    part = run(p, bars[:26 * 7])["trades"]
    assert part and full[:len(part)] == part


def test_random_prices_earn_no_praise():
    data = {f"S{i}": make_bars(sessions=60, seed=i) for i in range(4)}
    r = bt.backtest(Plan("rsi(14) < 45"), data, Costs(3))
    assert r["random_entries"]["runs"] == bt.RANDOM_RUNS
    assert r["verdict"]["grade"] in ("none", "weak")
    assert len(r["equity"]) == 60 and r["stats"]["trades"] > 100


def test_few_trades_mean_no_verdict():
    assert run(plan(max_bars=1), tape(FLAT, FLAT, (11, 11, 11, 11)))["verdict"]["headline"].startswith("Too little")


def test_same_day_trades_count_as_one_observation():
    many = bt.significance([("d1", 0.01)] * 50 + [("d2", -0.008)] * 50)
    assert many["groups"] == 2 and many["t_stat"] < 1


def test_deflated_sharpe_falls_as_more_variants_are_tried():
    import random
    rng = random.Random(3)
    returns = [rng.gauss(0.001, 0.01) for _ in range(250)]
    few = bt.deflated_sharpe(returns, [0.1, 0.02])
    many = bt.deflated_sharpe(returns, [0.1, 0.02] * 25)
    assert 0 < many < few < 1
    # With one trial it is the plain probabilistic Sharpe ratio against zero.
    assert bt.deflated_sharpe(returns, [0.1]) > few


def test_sweep_picks_on_early_days_and_scores_on_later_ones():
    data = {f"S{i}": make_bars(sessions=40, seed=i) for i in range(3)}
    r = bt.sweep(Plan("close > highest(high, {n})[1]"), {"n": [5, 10], "stop_atr": [1, 2]}, data)
    assert r["tried"] == 4 and r["best"]["plan"]["entry"].count("{") == 0
    assert r["unseen"]["trades"] > 0 and 0 <= r["deflated_sharpe"] <= 1
    with pytest.raises(ValueError, match="No values"):
        bt.sweep(Plan("close > sma(close, {n})"), {"stop_atr": [1]}, data)
    with pytest.raises(ValueError, match="neither"):
        bt.sweep(Plan("close > 1"), {"position_pct": [1]}, data)


@pytest.mark.parametrize("bad", [dict(side="up"), dict(stop_atr=-1), dict(position_pct=float("nan")), dict(position_pct=150),
                                 dict(max_positions=0), dict(risk_pct=1.0), dict(timeframe="1Day", day_trade=True)])
def test_nonsense_settings_are_refused(bad):
    with pytest.raises(ValueError):
        run(plan(**bad), tape(FLAT, FLAT))


def test_every_built_in_strategy_is_valid():
    for name, p in bt.STRATEGIES.items():
        assert p.check().name == name


def test_command_line_on_demo_prices(monkeypatch, capsys):
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    assert bt.main(["--strategy", "desk", "--symbols", "SPY,NVDA", "--days", "30"]) == 0
    assert "Simulated prices" in capsys.readouterr().out
    assert bt.main(["--entry", "close >"]) == 2
