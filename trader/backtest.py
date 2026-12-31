"""
Backtester: does a rule make money after costs, or does it only look like it does?

    python -m trader.backtest --strategy desk
    python -m trader.backtest --entry "close crosses above or_high(30) and rvol(20) > 1.5" \\
        --exit "close crosses below vwap" --symbols SPY,QQQ,NVDA --days 59
    python -m trader.backtest --entry "close > highest(high, {n})[1]" --sweep n=10,20,40
    python -m trader.backtest --all           # every built-in strategy, side by side

Conditions use the desk's study language (trader.studies). How a trade is simulated:

* A condition is read on a completed bar and filled at the NEXT bar's open.
* A stop fills at its price, or at the open if the bar gapped through it.
* If one bar touches both the stop and the target, the stop is assumed to come first.
* A target must be traded through, not just touched, and earns no slippage.
* Every other fill pays slippage; commissions are optional.
* No leverage: open positions never exceed equity. When several symbols signal at once
  and slots run out, they are taken in alphabetical order.
* Day trades are closed on the session's last bar.

What the report adds, because most backtests flatter their author:

* buying and holding the same symbols over the same days;
* the first 70% of the period against the last 30%;
* how sure we can be the average trade is above zero, counting days rather than trades
  (trades on the same day move together), or months for rules that hold for longer;
* the same exits with random entries: if chance does as well, the entry adds nothing;
* for a sweep, the Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014), which
  discounts the winner for every variant that was tried.

It cannot see: your own market impact, halts, borrow costs for shorts, or that you
picked today's popular stocks knowing how they did.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import statistics
import sys
from dataclasses import asdict, dataclass, replace
from statistics import NormalDist
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from trader import config, market_feed, studies
from trader.studies import ExpressionError, Frame

Bar = Dict[str, Any]
NORMAL = NormalDist()
MIN_TRADES = 30
MIN_DAYS = 20
HOLDOUT = 0.3
MAX_SWEEP = 60
RANDOM_RUNS = 20
DEFAULT_SYMBOLS = ("SPY,QQQ,AAPL,MSFT,NVDA,TSLA,AMZN,META,GOOGL,AMD,PLTR,INTC,F,BAC,SOFI,COIN,MU,AVGO,NFLX,UBER,"
                   "PFE,KO,XOM,JPM,DIS,WMT").split(",")


@dataclass(frozen=True)
class Plan:
    """A complete trading rule. Stops and targets are distances from the entry price, in
    ATRs of the signal bar or in percent (percent wins if both are set)."""

    entry: str
    exit: str = ""
    side: str = "long"
    timeframe: str = "15Min"
    stop_atr: Optional[float] = 2.0
    stop_pct: Optional[float] = None
    target_atr: Optional[float] = 3.0
    target_pct: Optional[float] = None
    trail_atr: Optional[float] = None
    max_bars: Optional[int] = None
    day_trade: bool = True
    last_entry_minute: int = 375      # no new day trades in the last 15 minutes
    position_pct: float = 10.0        # percent of equity per trade
    risk_pct: Optional[float] = None  # or: percent of equity lost if the stop is hit
    max_positions: int = 5
    name: str = "custom"

    def check(self) -> "Plan":
        studies.parse(self.entry, condition=True)
        if self.exit.strip():
            studies.parse(self.exit, condition=True)
        if self.side not in ("long", "short"):
            raise ValueError("side must be long or short")
        if self.timeframe not in market_feed.TIMEFRAMES:
            raise ValueError(f"timeframe must be one of {', '.join(market_feed.TIMEFRAMES)}")
        for name in ("stop_atr", "stop_pct", "target_atr", "target_pct", "trail_atr", "risk_pct"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and 0 < value <= 100):
                raise ValueError(f"{name} must be between 0 and 100")
        if not (math.isfinite(self.position_pct) and 0 < self.position_pct <= 100):
            raise ValueError("position_pct must be between 0 and 100")
        if self.risk_pct and not (self.stop_atr or self.stop_pct):
            raise ValueError("Sizing by risk needs a stop")
        if not 1 <= self.max_positions <= 100:
            raise ValueError("max_positions must be between 1 and 100")
        if self.max_bars is not None and self.max_bars < 1:
            raise ValueError("max_bars must be at least 1")
        if self.timeframe == "1Day" and self.day_trade:
            raise ValueError("Daily bars cannot be day traded: turn day_trade off or use a shorter timeframe")
        return self


@dataclass(frozen=True)
class Costs:
    slippage_bps: float = 3.0         # each way: half the spread plus a little
    commission_per_share: float = 0.0

    def check(self) -> "Costs":
        for name, value in asdict(self).items():
            if not (math.isfinite(value) and 0 <= value <= 500):
                raise ValueError(f"{name} must be between 0 and 500")
        return self


def _daily(entry: str, exit: str, name: str, **kw: Any) -> Plan:
    return Plan(entry, exit, timeframe="1Day", day_trade=False, name=name, **kw)


# The desk's own rule exactly as the autopilot trades it, then well-known textbook rules.
STRATEGIES: Dict[str, Plan] = {
    "desk": Plan("desk_buy(0.5)", "desk_sell(0.5)", name="desk"),
    "opening-range": Plan("close crosses above or_high(30) and minutes < 150", "close crosses below vwap",
                          name="opening-range"),
    "vwap-reclaim": Plan("close crosses above vwap and change > 0 and rvol(20) > 1", "close crosses below vwap",
                         name="vwap-reclaim"),
    "breakout": Plan("close > highest(high, 20)[1] and rvol(20) > 1.5", "close < ema(close, 9)", name="breakout"),
    "oversold-bounce": Plan("rsi(14) crosses above 30", "rsi(14) > 55", name="oversold-bounce"),
    "gap-and-go": Plan("gap > 2 and close > day_open and close > vwap and minutes < 60", "close < vwap",
                       name="gap-and-go"),
    "rsi2-daily": _daily("close > sma(close, 200) and rsi(2) < 10", "close > sma(close, 5)", "rsi2-daily",
                         stop_atr=None, target_atr=None),
    "trend-daily": _daily("sma(close, 50) crosses above sma(close, 200)", "sma(close, 50) crosses below sma(close, 200)",
                          "trend-daily", stop_atr=None, target_atr=None),
    "breakout-daily": _daily("close > highest(high, 55)[1]", "close < lowest(low, 20)[1]", "breakout-daily",
                             stop_atr=2.0, target_atr=None),
}


# --- simulation ---------------------------------------------------------------------------------


@dataclass
class Trade:
    symbol: str
    side: str
    entry_time: int
    entry: float
    qty: float
    stop: Optional[float]
    target: Optional[float]
    day: str
    exit_time: int = 0
    exit: float = 0.0
    reason: str = ""
    bars: int = 0
    pnl: float = 0.0
    ret: float = 0.0        # after costs, on the position's value
    gross_ret: float = 0.0
    r_multiple: Optional[float] = None


@dataclass
class _Open:
    trade: Trade
    index: int
    raw_entry: float
    best: float
    trail: Optional[float]
    risk: Optional[float]


class _Tape:
    """One symbol's bars with the plan's conditions already evaluated."""

    def __init__(self, bars: Sequence[Bar], plan: Plan, entries: Optional[List[bool]] = None) -> None:
        self.frame = Frame(bars)
        self.bars = self.frame.bars
        self.at = {b["time"]: i for i, b in enumerate(self.bars)}
        self.entry = entries if entries is not None else [
            v is True for v in studies.parse(plan.entry, condition=True).series(self.frame)]
        self.exit = ([v is True for v in studies.parse(plan.exit, condition=True).series(self.frame)]
                     if plan.exit.strip() else [False] * len(self.bars))
        needs_atr = (plan.stop_atr and not plan.stop_pct) or (plan.target_atr and not plan.target_pct) or plan.trail_atr
        self.atr = studies.parse("atr(14)").series(self.frame) if needs_atr else None
        self.days = self.frame.dates
        self.minutes = self.frame.field("minutes")

    def last_of_day(self, i: int) -> bool:
        return i + 1 >= len(self.bars) or self.days[i + 1] != self.days[i]

    def eligible(self, i: int, plan: Plan) -> bool:
        """Whether a condition on bar i may open a trade on bar i + 1."""
        n = i + 1
        if n >= len(self.bars) or (self.atr is not None and not self.atr[i]):
            return False
        return not plan.day_trade or (self.days[n] == self.days[i] and not self.last_of_day(n)
                                      and self.minutes[n] < plan.last_entry_minute)


def simulate(plan: Plan, tapes: Mapping[str, _Tape], costs: Costs, capital: float) -> Dict[str, Any]:
    long = plan.side == "long"
    sign = 1 if long else -1
    slip = costs.slippage_bps / 1e4
    realized, marks = 0.0, {}
    live: Dict[str, _Open] = {}
    trades: List[Trade] = []
    daily: Dict[Any, float] = {}
    exposure_bars = steps = ambiguous = skipped = 0

    def equity() -> float:
        return capital + realized + sum(
            sign * (marks[s] - o.trade.entry) * o.trade.qty for s, o in live.items())

    def close(symbol: str, price: float, bar: Bar, i: int, reason: str, limit: bool = False) -> None:
        nonlocal realized
        o = live.pop(symbol)
        t = o.trade
        t.exit = price if limit else price * (1 - sign * slip)
        t.exit_time, t.reason, t.bars = bar["time"], reason, i - o.index + 1
        t.pnl = sign * (t.exit - t.entry) * t.qty - 2 * costs.commission_per_share * t.qty
        t.ret = t.pnl / (t.entry * t.qty)
        t.gross_ret = sign * (price / o.raw_entry - 1)
        t.r_multiple = t.pnl / (o.risk * t.qty) if o.risk else None
        realized += t.pnl
        trades.append(t)

    clock = sorted(set(itertools.chain.from_iterable(t.at for t in tapes.values())))
    symbols = sorted(tapes)
    for now in clock:
        here = [(s, tapes[s], tapes[s].at[now]) for s in symbols if now in tapes[s].at]
        # 1. At the open: yesterday's or last bar's exit condition, and gaps through a stop.
        for s, tape, i in here:
            if s not in live:
                continue
            bar, o = tape.bars[i], live[s]
            stop = o.trail if o.trail is not None else o.trade.stop
            if tape.exit[i - 1]:
                close(s, bar["open"], bar, i, "exit rule")
            elif stop is not None and sign * (bar["open"] - stop) <= 0:
                close(s, bar["open"], bar, i, "stop")
        # 2. New entries at the same open, with the cash and slots free at that moment.
        for s, tape, i in here:
            if s in live or i == 0 or not tape.entry[i - 1] or not tape.eligible(i - 1, plan):
                continue
            if len(live) >= plan.max_positions:
                skipped += 1
                continue
            bar = tape.bars[i]
            raw = bar["open"]
            fill = raw * (1 + sign * slip)
            atr = tape.atr[i - 1] if tape.atr is not None else None
            stop_gap = fill * plan.stop_pct / 100 if plan.stop_pct else plan.stop_atr * atr if plan.stop_atr else None
            target_gap = (fill * plan.target_pct / 100 if plan.target_pct
                          else plan.target_atr * atr if plan.target_atr else None)
            worth = equity()
            used = sum(marks[k] * o.trade.qty for k, o in live.items())
            value = worth * plan.position_pct / 100
            if plan.risk_pct and stop_gap:
                value = worth * plan.risk_pct / 100 / stop_gap * fill
            value = min(value, worth - used)
            if value <= 0 or fill <= 0 or (long and stop_gap and stop_gap >= fill):
                skipped += 1
                continue
            trade = Trade(s, plan.side, bar["time"], fill, value / fill,
                          fill - sign * stop_gap if stop_gap else None,
                          fill + sign * target_gap if target_gap else None, tape.days[i].isoformat())
            trail = fill - sign * plan.trail_atr * atr if plan.trail_atr else None
            if trail is not None and trade.stop is not None:
                trail = max(trail, trade.stop) if long else min(trail, trade.stop)
            live[s] = _Open(trade, i, raw, fill, trail, stop_gap)
            marks[s] = raw
        # 3. During the bar: stop first, then target, then the clock.
        for s, tape, i in here:
            if s not in live:
                continue
            bar, o = tape.bars[i], live[s]
            t = o.trade
            stop = o.trail if o.trail is not None else t.stop
            hit_stop = stop is not None and (bar["low"] <= stop if long else bar["high"] >= stop)
            hit_target = t.target is not None and (bar["high"] > t.target if long else bar["low"] < t.target)
            if hit_stop:
                ambiguous += hit_target
                close(s, stop, bar, i, "trailing stop" if o.trail is not None and stop != t.stop else "stop")
            elif hit_target:
                # Opened beyond the target: a limit order gets the better open.
                price = max(bar["open"], t.target) if long else min(bar["open"], t.target)
                close(s, price if i > o.index else t.target, bar, i, "target", limit=True)
            elif plan.day_trade and tape.last_of_day(i):
                close(s, bar["close"], bar, i, "end of day")
            elif plan.max_bars and i - o.index + 1 >= plan.max_bars:
                close(s, bar["close"], bar, i, "time")
            elif i + 1 >= len(tape.bars):
                close(s, bar["close"], bar, i, "end of data")
            else:
                marks[s] = bar["close"]
                if plan.trail_atr and tape.atr[i]:
                    o.best = max(o.best, bar["high"]) if long else min(o.best, bar["low"])
                    level = o.best - sign * plan.trail_atr * tape.atr[i]
                    o.trail = max(o.trail, level) if long else min(o.trail, level)
        steps += 1
        exposure_bars += bool(live)
        if here:
            daily[here[0][1].days[here[0][2]]] = equity()
    trades.sort(key=lambda t: (t.entry_time, t.symbol))
    return {"trades": trades, "daily": daily, "exposure": exposure_bars / steps if steps else 0.0,
            "ambiguous": ambiguous, "skipped": skipped}


# --- statistics --------------------------------------------------------------------------------------


def _curve_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    """From one equity value per day."""
    if len(values) < 3:
        return {"return_pct": None, "sharpe": None, "max_drawdown_pct": None, "sortino": None}
    returns = [b / a - 1 for a, b in zip(values, values[1:]) if a > 0]
    sd = statistics.stdev(returns)
    mean = statistics.fmean(returns)
    down = math.sqrt(statistics.fmean([min(r, 0.0) ** 2 for r in returns]))
    peak, worst = values[0], 0.0
    for v in values:
        peak = max(peak, v)
        worst = min(worst, v / peak - 1)
    return {
        "return_pct": (values[-1] / values[0] - 1) * 100,
        "sharpe": mean / sd * math.sqrt(252) if sd > 1e-12 else None,
        "sortino": mean / down * math.sqrt(252) if down > 1e-12 else None,
        "max_drawdown_pct": worst * 100,
    }


def significance(pairs: Sequence[Tuple[str, float]], seed: int = 7, draws: int = 1000) -> Dict[str, Any]:
    """Is the average return above zero? pairs: (group, return), the group being the day,
    or the month for rules that hold for days.

    Trades on the same day share the market's move, so 500 trades over 20 days are closer
    to 20 observations than to 500. The standard error is clustered by group, and the range
    comes from redrawing whole groups."""
    by_day: Dict[str, List[float]] = {}
    for day, value in pairs:
        by_day.setdefault(day, []).append(value)
    n, days = len(pairs), len(by_day)
    if n < 2 or days < 2:
        return {"trades": n, "groups": days, "mean_bps": pairs[0][1] * 1e4 if pairs else None,
                "t_stat": None, "p_value": None, "low_bps": None, "high_bps": None}
    mean = sum(v for _, v in pairs) / n
    sums = [(sum(v), len(v)) for v in by_day.values()]
    spread = sum((s - k * mean) ** 2 for s, k in sums) * days / (days - 1)
    se = math.sqrt(spread) / n
    t = mean / se if se > 0 else None
    rng = random.Random(seed)
    means = []
    for _ in range(draws):
        picked = rng.choices(sums, k=days)
        means.append(sum(s for s, _ in picked) / sum(k for _, k in picked))
    means.sort()
    return {"trades": n, "groups": days, "mean_bps": mean * 1e4, "t_stat": t,
            "p_value": 1 - NORMAL.cdf(t) if t is not None else None,  # one-sided: is it above zero
            "low_bps": means[int(0.05 * draws)] * 1e4, "high_bps": means[int(0.95 * draws) - 1] * 1e4}


def trade_stats(trades: Sequence[Trade], day_trade: bool = True) -> Dict[str, Any]:
    wins = [t for t in trades if t.pnl > 0]
    losses = [t for t in trades if t.pnl <= 0]
    lost = -sum(t.pnl for t in losses)
    rs = [t.r_multiple for t in trades if t.r_multiple is not None]
    return {
        **significance([(t.day if day_trade else t.day[:7], t.ret) for t in trades]),
        "days": len({t.day for t in trades}),
        "gross_mean_bps": statistics.fmean(t.gross_ret for t in trades) * 1e4 if trades else None,
        "win_rate": len(wins) / len(trades) if trades else None,
        "avg_win_bps": statistics.fmean(t.ret for t in wins) * 1e4 if wins else None,
        "avg_loss_bps": statistics.fmean(t.ret for t in losses) * 1e4 if losses else None,
        "profit_factor": sum(t.pnl for t in wins) / lost if lost > 0 else None,
        "avg_r": statistics.fmean(rs) if rs else None,
        "avg_bars": statistics.fmean(t.bars for t in trades) if trades else None,
        "pnl": sum(t.pnl for t in trades),
    }


def deflated_sharpe(returns: Sequence[float], trial_sharpes: Sequence[float]) -> Optional[float]:
    """Probability that the true Sharpe ratio is above what the luckiest of N worthless
    variants would show (Bailey & Lopez de Prado, 2014). Per-period, not annualized."""
    t, n = len(returns), len(trial_sharpes)
    if t < 10 or n < 1:
        return None
    mean, sd = statistics.fmean(returns), statistics.pstdev(returns)
    if sd <= 1e-12:
        return None
    sr = mean / sd
    skew = statistics.fmean([((r - mean) / sd) ** 3 for r in returns])
    kurt = statistics.fmean([((r - mean) / sd) ** 4 for r in returns])
    bar = 0.0
    if n > 1:
        euler = 0.5772156649
        spread = statistics.stdev(trial_sharpes)
        bar = spread * ((1 - euler) * NORMAL.inv_cdf(1 - 1 / n) + euler * NORMAL.inv_cdf(1 - 1 / (n * math.e)))
    denominator = 1 - skew * sr + (kurt - 1) / 4 * sr * sr
    if denominator <= 0:
        return None
    return NORMAL.cdf((sr - bar) * math.sqrt(t - 1) / math.sqrt(denominator))


def _benchmark(tapes: Mapping[str, _Tape]) -> Dict[Any, float]:
    """Equal money in every symbol on day one, then left alone."""
    closes: Dict[str, Dict[Any, float]] = {
        s: {d: b["close"] for d, b in zip(t.days, t.bars)} for s, t in tapes.items() if t.bars}
    first = {s: t.bars[0]["open"] for s, t in tapes.items() if t.bars}
    last = dict(first)
    out = {}
    for day in sorted(set(itertools.chain.from_iterable(closes.values()))):
        for s in closes:
            last[s] = closes[s].get(day, last[s])
        out[day] = statistics.fmean(last[s] / first[s] for s in closes)
    return out


def random_baseline(plan: Plan, tapes: Mapping[str, _Tape], costs: Costs, capital: float, actual: float,
                    runs: int = RANDOM_RUNS, seed: int = 11) -> Dict[str, Any]:
    """The same exits, sizing and hours with entries drawn at random, as often per symbol."""
    rng = random.Random(seed)
    means = []
    for _ in range(runs):
        noise = {}
        for s, tape in tapes.items():
            allowed = [i for i in range(len(tape.bars)) if tape.eligible(i, plan)]
            wanted = sum(1 for i in allowed if tape.entry[i])
            picked = set(rng.sample(allowed, min(wanted, len(allowed))))
            copy = _Tape.__new__(_Tape)
            copy.__dict__.update(tape.__dict__)
            copy.entry = [i in picked for i in range(len(tape.bars))]
            noise[s] = copy
        trades = simulate(plan, noise, costs, capital)["trades"]
        if trades:
            means.append(statistics.fmean(t.ret for t in trades) * 1e4)
    if not means:
        return {"runs": 0, "mean_bps": None, "beaten": None}
    return {"runs": len(means), "mean_bps": statistics.fmean(means),
            "beaten": sum(actual > m for m in means) / len(means)}


# --- the verdict ---------------------------------------------------------------------------------------------


def verdict(full: Dict[str, Any], early: Dict[str, Any], late: Dict[str, Any], baseline: Optional[Dict[str, Any]],
            strategy: Dict[str, Any], held: Dict[str, Any], day_trade: bool = True) -> Dict[str, Any]:
    """Plain words. grade: none, weak or promising. Nothing here ever says 'proven'."""
    reasons: List[str] = []
    n, days, mean = full["trades"], full["days"], full["mean_bps"]
    if n < MIN_TRADES or full["groups"] < MIN_DAYS:
        return {"grade": "none", "headline": "Too little evidence to say anything",
                "reasons": [f"{n} trades in {full['groups']} {'days' if day_trade else 'months'}. Below {MIN_TRADES} "
                            f"trades and {MIN_DAYS} {'days' if day_trade else 'months'}, "
                            "luck explains almost any result."]}
    if mean is None or mean <= 0:
        gross = full["gross_mean_bps"]
        reasons.append(f"The average trade lost {abs(mean):.1f} bps after costs"
                       + (f" (it made {gross:.1f} bps before them)." if gross and gross > 0 else ", and lost before costs too."))
        return {"grade": "none", "headline": "No edge: it loses money", "reasons": reasons}
    p = full["p_value"]
    if p is not None and p > 0.05:
        reasons.append(f"The average trade made {mean:.1f} bps, but chance alone does this well {p:.0%} of the time.")
    for label, part in (("first 70%", early), ("last 30%", late)):
        if part["mean_bps"] is not None and part["mean_bps"] <= 0:
            reasons.append(f"It lost money in the {label} of the period ({part['mean_bps']:.1f} bps a trade).")
    if baseline and baseline.get("beaten") is not None and baseline["beaten"] < 0.95:
        reasons.append(f"Random entries with the same exits did as well or better in "
                       f"{1 - baseline['beaten']:.0%} of {baseline['runs']} tries.")
    s, h = strategy.get("sharpe"), held.get("sharpe")
    if s is not None and h is not None and s < h and not day_trade:
        reasons.append(f"Simply holding the same symbols paid better for the risk (Sharpe {h:.2f} against {s:.2f}).")
    if reasons:
        return {"grade": "weak", "headline": "Not convincing", "reasons": reasons}
    reasons.append(f"The average trade made {mean:.1f} bps after costs over {n} trades on {days} days, "
                   f"in both parts of the period, and beat random entries.")
    if s is not None and h is not None and s < h:
        reasons.append(f"Even so, simply holding the same symbols had a better return for its risk "
                       f"(Sharpe {h:.2f} against {s:.2f}).")
    reasons.append("This is one test on past data. Paper trade it before risking money.")
    return {"grade": "promising", "headline": "Worth paper trading", "reasons": reasons}


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round(v) for v in value]
    return value


def _split_day(days: Sequence[str]) -> Optional[str]:
    return days[int(len(days) * (1 - HOLDOUT))] if len(days) >= 4 else None


def backtest(plan: Plan, data: Mapping[str, Sequence[Bar]], costs: Costs = Costs(), capital: float = 10_000.0,
             *, baseline: bool = True, source: Optional[str] = None) -> Dict[str, Any]:
    """Run the plan and judge the result. data: {symbol: bars, oldest first}."""
    plan.check()
    costs.check()
    if not (math.isfinite(capital) and capital > 0):
        raise ValueError("capital must be positive")
    data = {s: list(b) for s, b in data.items() if b}
    if not data:
        raise ValueError("No price history for these symbols")
    tapes = {s: _Tape(b, plan) for s, b in data.items()}
    sim = simulate(plan, tapes, costs, capital)
    trades: List[Trade] = sim["trades"]
    days = [d.isoformat() for d in sorted(sim["daily"])]
    values = [sim["daily"][d] for d in sorted(sim["daily"])]
    held = _benchmark(tapes)
    held_values = [held[d] * capital for d in sorted(held)]
    cut = _split_day(days)
    full = trade_stats(trades, plan.day_trade)
    early = trade_stats([t for t in trades if cut is None or t.day < cut], plan.day_trade)
    late = trade_stats([t for t in trades if cut is not None and t.day >= cut], plan.day_trade)
    strategy, benchmark = _curve_stats([capital, *values]), _curve_stats([capital, *held_values])
    chance = (random_baseline(plan, tapes, costs, capital, full["mean_bps"])
              if baseline and len(trades) >= MIN_TRADES else None)
    per_symbol: Dict[str, List[float]] = {}
    reasons: Dict[str, List[float]] = {}
    for t in trades:
        per_symbol.setdefault(t.symbol, []).append(t.ret)
        reasons.setdefault(t.reason, []).append(t.ret)

    def group(rows: Dict[str, List[float]], label: str) -> List[Dict[str, Any]]:
        return sorted(({label: k, "trades": len(v), "mean_bps": statistics.fmean(v) * 1e4,
                        "win_rate": sum(r > 0 for r in v) / len(v)} for k, v in rows.items()),
                      key=lambda r: -r["trades"])

    warnings = []
    if source == "demo":
        warnings.append("Simulated prices (demo mode): a random walk. The result means nothing about real markets.")
    warnings.append("You chose these symbols knowing how they did since. That alone flatters a backtest.")
    if sim["ambiguous"]:
        warnings.append(f"{sim['ambiguous']} trades touched stop and target in the same bar; the stop was assumed.")
    if sim["skipped"]:
        warnings.append(f"{sim['skipped']} signals were skipped for lack of a free slot or cash.")
    if trades and full["avg_bars"] and full["avg_bars"] < 2:
        warnings.append("Most trades last one or two bars, where bar data hides the real order of prices. "
                        "Try a shorter timeframe.")
    return _round({
        "plan": asdict(plan), "costs": asdict(costs), "capital": capital, "source": source,
        "symbols": sorted(data), "start": days[0] if days else None, "end": days[-1] if days else None,
        "sessions": len(days), "split": cut,
        "stats": {**full, **strategy, "exposure": sim["exposure"]},
        "first_part": early, "last_part": late, "buy_and_hold": benchmark, "random_entries": chance,
        "verdict": verdict(full, early, late, chance, strategy, benchmark, plan.day_trade),
        "by_symbol": group(per_symbol, "symbol"), "by_exit": group(reasons, "reason"),
        "equity": [{"day": d, "equity": v, "hold": h} for d, v, h in zip(days, values, held_values)],
        "trades": [asdict(t) for t in trades], "warnings": warnings,
    })


# --- trying many variants ------------------------------------------------------------------------------------------


def sweep(plan: Plan, grid: Mapping[str, Sequence[float]], data: Mapping[str, Sequence[Bar]], costs: Costs = Costs(),
          capital: float = 10_000.0, source: Optional[str] = None) -> Dict[str, Any]:
    """Try every combination on the first 70% of the days, then run only the winner on the rest.

    grid names are {placeholders} in the entry or exit, or Plan fields such as stop_atr."""
    names = list(grid)
    combos = list(itertools.product(*[list(grid[n]) for n in names]))
    if not combos or len(combos) > MAX_SWEEP:
        raise ValueError(f"A sweep tries 1 to {MAX_SWEEP} combinations, not {len(combos)}")
    fields = {"stop_atr", "stop_pct", "target_atr", "target_pct", "trail_atr", "max_bars"}
    placeholders = set(re.findall(r"\{(\w+)\}", plan.entry + plan.exit))
    if placeholders - set(names):
        raise ValueError(f"No values given for {', '.join(sorted(placeholders - set(names)))}")
    for name in names:
        if name not in placeholders and name not in fields:
            raise ValueError(f"{name} is neither a {{placeholder}} in the rule nor one of {', '.join(sorted(fields))}")

    def variant(values: Sequence[float]) -> Plan:
        chosen = dict(zip(names, values))
        swap = lambda text: re.sub(r"\{(\w+)\}", lambda m: f"{chosen[m.group(1)]:g}", text)
        extra = {k: (int(v) if k == "max_bars" else float(v)) for k, v in chosen.items() if k in fields}
        return replace(plan, entry=swap(plan.entry), exit=swap(plan.exit), **extra).check()

    plans = [variant(c) for c in combos]
    costs.check()
    data = {s: list(b) for s, b in data.items() if b}
    if not data:
        raise ValueError("No price history for these symbols")
    frames = {s: Frame(b) for s, b in data.items()}
    days = sorted({d.isoformat() for f in frames.values() for d in f.dates})
    cut = _split_day(days)
    if cut is None:
        raise ValueError("Not enough days for a sweep")
    train = {s: [b for b, d in zip(f.bars, f.dates) if d.isoformat() < cut] for s, f in frames.items()}
    rows, series = [], []
    for combo, candidate in zip(combos, plans):
        sim = simulate(candidate, {s: _Tape(b, candidate) for s, b in train.items() if b}, costs, capital)
        values = [capital, *[sim["daily"][d] for d in sorted(sim["daily"])]]
        returns = [b / a - 1 for a, b in zip(values, values[1:])]
        sd = statistics.pstdev(returns) if len(returns) > 1 else 0.0
        stats = trade_stats(sim["trades"], plan.day_trade)
        rows.append({"values": dict(zip(names, combo)), "trades": stats["trades"], "mean_bps": stats["mean_bps"],
                     "sharpe": statistics.fmean(returns) / sd * math.sqrt(252) if sd > 1e-12 else None,
                     "return_pct": (values[-1] / values[0] - 1) * 100})
        series.append(returns)
    usable = [i for i, r in enumerate(rows) if r["sharpe"] is not None and r["trades"] >= 10]
    if not usable:
        return _round({"tried": len(rows), "variants": rows, "best": None, "split": cut,
                       "note": "No variant made 10 trades in the first 70% of the period."})
    best = max(usable, key=lambda i: rows[i]["sharpe"])
    per_day = [rows[i]["sharpe"] / math.sqrt(252) for i in usable]
    dsr = deflated_sharpe(series[best], per_day)
    # The winner over the whole period, so its warm-up is complete; only later trades are scored.
    whole = simulate(plans[best], {s: _Tape(b, plans[best]) for s, b in data.items()}, costs, capital)
    unseen = trade_stats([t for t in whole["trades"] if t.day >= cut], plan.day_trade)
    survived = unseen["mean_bps"] is not None and unseen["mean_bps"] > 0
    note = (f"Best of {len(rows)} on the first 70% of the days. On the last 30%, which it was not chosen on, it "
            + ("made no trades." if unseen["mean_bps"] is None else
               f"{'made' if survived else 'lost'} {abs(unseen['mean_bps']):.1f} bps a trade over {unseen['trades']} trades."))
    if dsr is not None:
        note += (f" Allowing for {len(rows)} attempts, the chance its edge is real is {dsr:.0%}"
                 + (", below the usual 95% bar." if dsr < 0.95 else "."))
    return _round({"tried": len(rows), "variants": sorted(rows, key=lambda r: -(r["sharpe"] if r["sharpe"] is not None else -99)),
                   "best": {**rows[best], "plan": asdict(plans[best])}, "unseen": unseen, "deflated_sharpe": dsr,
                   "split": cut, "source": source, "note": note})


# --- command line ---------------------------------------------------------------------------------------------------------


def _fmt(value: Any, suffix: str = "", digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}{suffix}"


def report(r: Dict[str, Any]) -> str:
    s, h, c = r["stats"], r["buy_and_hold"], r["random_entries"]
    p = r["plan"]
    lines = [
        f"{p['name']}: {r['verdict']['headline'].upper()}",
        *[f"  - {x}" for x in r["verdict"]["reasons"]],
        "",
        f"  Entry {p['entry']}" + (f" | exit {p['exit']}" if p["exit"] else ""),
        f"  {len(r['symbols'])} symbols, {p['timeframe']} bars, {r['start']} to {r['end']} ({r['sessions']} sessions), "
        f"prices from {r['source']}",
        "",
        f"  {'':24}{'strategy':>12}{'buy & hold':>12}",
        f"  {'Return':24}{_fmt(s['return_pct'], '%'):>12}{_fmt(h['return_pct'], '%'):>12}",
        f"  {'Sharpe ratio':24}{_fmt(s['sharpe'], digits=2):>12}{_fmt(h['sharpe'], digits=2):>12}",
        f"  {'Worst drawdown':24}{_fmt(s['max_drawdown_pct'], '%'):>12}{_fmt(h['max_drawdown_pct'], '%'):>12}",
        "",
        f"  Trades {s['trades']} on {s['days']} days, win rate {_fmt((s['win_rate'] or 0) * 100, '%')}, "
        f"profit factor {_fmt(s['profit_factor'], digits=2)}, average {_fmt(s['avg_bars'])} bars",
        f"  Average trade {_fmt(s['mean_bps'])} bps after costs ({_fmt(s['gross_mean_bps'])} before), "
        f"90% range {_fmt(s['low_bps'])} to {_fmt(s['high_bps'])}, t = {_fmt(s['t_stat'], digits=2)}",
        f"  First 70% {_fmt(r['first_part']['mean_bps'])} bps, last 30% {_fmt(r['last_part']['mean_bps'])} bps",
    ]
    if c and c["runs"]:
        lines.append(f"  Random entries, same exits: {_fmt(c['mean_bps'])} bps; beat {c['beaten']:.0%} of {c['runs']} tries")
    return "\n".join(lines + [f"  Note: {w}" for w in r["warnings"]])


def load(symbols: Sequence[str], timeframe: str, days: int) -> Dict[str, Any]:
    history = market_feed.get_history(symbols, timeframe, days)
    if not history["bars"]:
        raise ValueError("No price history: " + ("; ".join(history["errors"]) or "the source returned nothing"))
    return history


def default_days(timeframe: str) -> int:
    return {"1Min": 7, "5Min": 59, "15Min": 59, "1Hour": 700, "1Day": 3650}[timeframe]


def main(argv: Optional[List[str]] = None) -> int:
    config.load_env()
    parser = argparse.ArgumentParser(prog="python -m trader.backtest", description="Test a trading rule on past prices.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--strategy", choices=sorted(STRATEGIES))
    what.add_argument("--entry", help="entry condition in the study language")
    what.add_argument("--all", action="store_true", help="every built-in strategy, one line each")
    what.add_argument("--studies", action="store_true", help="print the study language")
    parser.add_argument("--exit", default=None, help="exit condition")
    parser.add_argument("--symbols", help="comma-separated (default: 26 liquid names)")
    parser.add_argument("--timeframe", choices=list(market_feed.TIMEFRAMES))
    parser.add_argument("--days", type=int, help="calendar days of history")
    parser.add_argument("--side", choices=["long", "short"])
    for name in ("stop-atr", "stop-pct", "target-atr", "target-pct", "trail-atr", "risk-pct", "position-pct"):
        parser.add_argument(f"--{name}", type=float, help="0 turns it off" if name.endswith("atr") else None)
    parser.add_argument("--max-bars", type=int)
    parser.add_argument("--max-positions", type=int)
    parser.add_argument("--hold-overnight", action="store_true")
    parser.add_argument("--slippage-bps", type=float, default=3.0, help="each way (default 3)")
    parser.add_argument("--capital", type=float, default=10_000.0)
    parser.add_argument("--sweep", action="append", default=[], metavar="NAME=1,2,3")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if args.studies:
        print(json.dumps(studies.reference(), indent=2))
        return 0
    symbols = [s.strip().upper() for s in args.symbols.split(",")] if args.symbols else DEFAULT_SYMBOLS
    costs = Costs(args.slippage_bps)
    try:
        if args.all:
            print(f"{'strategy':18}{'trades':>8}{'net bps':>9}{'gross':>8}{'t':>7}{'last 30%':>10}{'return':>9}{'hold':>8}  verdict")
            for name, plan in STRATEGIES.items():
                history = load(symbols, plan.timeframe, args.days or default_days(plan.timeframe))
                r = backtest(plan, history["bars"], costs, args.capital, source=history["source"])
                s = r["stats"]
                print(f"{name:18}{s['trades']:>8}{_fmt(s['mean_bps']):>9}{_fmt(s['gross_mean_bps']):>8}"
                      f"{_fmt(s['t_stat'], digits=2):>7}{_fmt(r['last_part']['mean_bps']):>10}{_fmt(s['return_pct'], '%'):>9}"
                      f"{_fmt(r['buy_and_hold']['return_pct'], '%'):>8}  {r['verdict']['headline']}")
            return 0
        plan = STRATEGIES[args.strategy] if args.strategy else Plan(args.entry)
        changes: Dict[str, Any] = {}
        for name in ("exit", "timeframe", "side", "max_bars", "max_positions", "position_pct", "risk_pct",
                     "stop_pct", "target_pct"):
            if getattr(args, name) is not None:
                changes[name] = getattr(args, name)
        for name in ("stop_atr", "target_atr", "trail_atr"):
            if getattr(args, name) is not None:
                changes[name] = getattr(args, name) or None
        if args.hold_overnight or changes.get("timeframe") == "1Day":
            changes["day_trade"] = False
        plan = replace(plan, **changes)
        history = load(symbols, plan.timeframe, args.days or default_days(plan.timeframe))
        if args.sweep:
            grid = {k.strip(): [float(v) for v in vs.split(",")] for k, _, vs in (g.partition("=") for g in args.sweep)}
            result = sweep(plan, grid, history["bars"], costs, args.capital, source=history["source"])
            print(json.dumps(result, indent=2) if args.json else "\n".join(
                [result["note"], ""] + [f"  {r['values']}  sharpe {_fmt(r['sharpe'], digits=2)}, {r['trades']} trades, "
                                        f"{_fmt(r['mean_bps'])} bps" for r in result["variants"]]))
            return 0
        result = backtest(plan, history["bars"], costs, args.capital, source=history["source"])
    except (ExpressionError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
