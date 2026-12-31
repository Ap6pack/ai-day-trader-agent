"""
Studies and conditions: one small language for scans, alerts and backtests.

    close crosses above sma(close, 50) and rsi(14) < 60 and rvol(20) > 1.5
    close > or_high(30) and minutes < 120
    close > highest(high, 20)[1]

Think of it as this desk's thinkScript. A condition written once means the same
thing in the scanner, in an alert and in a backtest, because all three evaluate it
here.

Two rules make results trustworthy:

* No look-ahead. Every study uses the current and earlier bars only, `x[n]` reaches
  back and never forward, and tests check that cutting off future bars never changes a
  past value.
* No guessing. A study without enough history is None, and a condition that touches
  None is not true. It never fires on missing data.

Expressions are parsed, never eval()ed: only the names listed in FUNCTIONS and FIELDS
exist, so text from a browser or from an AI agent cannot run code.

Bars are {time, open, high, low, close, volume}, oldest first. Plain Python.
"""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
from zoneinfo import ZoneInfo

from trader import technicals

MARKET_TZ = ZoneInfo("America/New_York")
OPEN_MINUTE = 9 * 60 + 30
MAX_LENGTH = 1000          # characters in one expression
MAX_PERIOD = 500           # bars a study may look back
MAX_NODES = 200
MAX_DEPTH = 40

Series = List[Optional[float]]
Conditions = List[Optional[bool]]
Bar = Dict[str, Any]


class ExpressionError(ValueError):
    """The expression cannot be understood. The message says why, in plain words."""


# --- series helpers ---------------------------------------------------------------------


def _roll(values: Series, n: int, fn: Callable[[List[float]], Optional[float]]) -> Series:
    out: Series = []
    window: deque = deque(maxlen=n)
    for v in values:
        window.append(v)
        out.append(fn(list(window)) if len(window) == n and None not in window else None)
    return out


def sma(x: Series, n: int) -> Series:
    out: Series = []
    total, missing = 0.0, 0
    for i, v in enumerate(x):
        total, missing = total + (v or 0.0), missing + (v is None)
        if i >= n:
            old = x[i - n]
            total, missing = total - (old or 0.0), missing - (old is None)
        out.append(total / n if i >= n - 1 and not missing else None)
    return out


def _smooth(x: Series, n: int, k: float) -> Series:
    """Exponential smoothing seeded with the simple average of the first n values."""
    out: Series = []
    seed: List[float] = []
    prev: Optional[float] = None
    for v in x:
        if v is None:
            # A gap restarts it; before the first value there is nothing to restart.
            seed, prev = [], None
            out.append(None)
        elif prev is None:
            seed.append(v)
            prev = sum(seed) / n if len(seed) == n else None
            out.append(prev)
        else:
            prev = v * k + prev * (1 - k)
            out.append(prev)
    return out


def ema(x: Series, n: int) -> Series:
    return _smooth(x, n, 2 / (n + 1))


def wilder(x: Series, n: int) -> Series:
    return _smooth(x, n, 1 / n)


def wma(x: Series, n: int) -> Series:
    weights = range(1, n + 1)
    return _roll(x, n, lambda w: sum(a * b for a, b in zip(w, weights)) / (n * (n + 1) / 2))


def stdev(x: Series, n: int) -> Series:
    def f(w: List[float]) -> float:
        mean = sum(w) / n
        return math.sqrt(sum((v - mean) ** 2 for v in w) / n)
    return _roll(x, n, f)


def _extreme(x: Series, n: int, better: Callable[[float, float], bool]) -> Series:
    """Rolling max or min in one pass."""
    out: Series = []
    best: deque = deque()
    valid = 0
    for i, v in enumerate(x):
        valid = valid + 1 if v is not None else 0
        if v is None:
            best.clear()
        else:
            while best and not better(best[-1][1], v):
                best.pop()
            best.append((i, v))
        while best and best[0][0] <= i - n:
            best.popleft()
        out.append(best[0][1] if valid >= n else None)
    return out


def highest(x: Series, n: int) -> Series:
    return _extreme(x, n, lambda a, b: a > b)


def lowest(x: Series, n: int) -> Series:
    return _extreme(x, n, lambda a, b: a < b)


def _map(fn: Callable[..., Optional[float]], *xs: Series) -> Series:
    return [None if None in vals else fn(*vals) for vals in zip(*xs)]


def _div(a: float, b: float) -> Optional[float]:
    return a / b if b else None


def shift(x: Sequence[Any], n: int) -> List[Any]:
    return ([None] * min(n, len(x)) + list(x[: max(0, len(x) - n)])) if n else list(x)


def rsi_of(x: Series, n: int) -> Series:
    prev = shift(x, 1)
    gains = _map(lambda a, b: max(a - b, 0.0), x, prev)
    losses = _map(lambda a, b: max(b - a, 0.0), x, prev)

    def value(g: float, l: float) -> float:
        if l == 0:
            return 100.0 if g > 0 else 50.0
        return 100 - 100 / (1 + g / l)
    return _map(value, wilder(gains, n), wilder(losses, n))


# --- bars, with the values that need the session -------------------------------------------


class Frame:
    """Bars plus everything derived from them, computed once each."""

    def __init__(self, bars: Sequence[Bar]) -> None:
        self.bars = list(bars)
        self._cache: Dict[Any, Any] = {}
        self._times: Optional[List[datetime]] = None

    def __len__(self) -> int:
        return len(self.bars)

    def cached(self, key: Any, make: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    @property
    def local(self) -> List[datetime]:
        if self._times is None:
            self._times = [datetime.fromtimestamp(b["time"], timezone.utc).astimezone(MARKET_TZ) for b in self.bars]
        return self._times

    @property
    def dates(self) -> List[Any]:
        return self.cached("dates", lambda: [t.date() for t in self.local])

    def col(self, name: str) -> Series:
        return self.cached(("col", name), lambda: [
            float(b[name]) if b.get(name) is not None else None for b in self.bars])

    def field(self, name: str) -> Series:
        return self.cached(("field", name), lambda: FIELDS[name][0](self))


def _session(f: Frame, step: Callable[[Any, Bar], Tuple[Any, Optional[float]]]) -> Series:
    """Run step(state, bar) through each session, starting every session with state None."""
    out: Series = []
    state, day = None, None
    for bar, date in zip(f.bars, f.dates):
        if date != day:
            state, day = None, date
        state, value = step(state, bar)
        out.append(value)
    return out


def _vwap(f: Frame) -> Series:
    def step(state, bar):
        pv, vol = state or (0.0, 0.0)
        volume = float(bar.get("volume") or 0)
        pv += (bar["high"] + bar["low"] + bar["close"]) / 3 * volume
        vol += volume
        return (pv, vol), pv / vol if vol else None
    return _session(f, step)


def _prev_close(f: Frame) -> Series:
    """Last close of the previous session in these bars."""
    out: Series = []
    day, prior, last = None, None, None
    for bar, date in zip(f.bars, f.dates):
        if date != day:
            prior, day = last, date
        out.append(prior)
        last = float(bar["close"])
    return out


def _tr(f: Frame) -> Series:
    h, l, pc = f.col("high"), f.col("low"), shift(f.col("close"), 1)
    return _map(lambda a, b, c: max(a - b, abs(a - c), abs(b - c)), h, l, pc)


def _obv(f: Frame) -> Series:
    out: Series = []
    total = 0.0
    prev = None
    for b in f.bars:
        c, v = float(b["close"]), float(b.get("volume") or 0)
        if prev is not None:
            total += v if c > prev else -v if c < prev else 0.0
        prev = c
        out.append(total)
    return out


FIELDS: Dict[str, Tuple[Callable[[Frame], Series], str]] = {
    "open": (lambda f: f.col("open"), "Bar open"),
    "high": (lambda f: f.col("high"), "Bar high"),
    "low": (lambda f: f.col("low"), "Bar low"),
    "close": (lambda f: f.col("close"), "Bar close"),
    "volume": (lambda f: f.col("volume"), "Bar volume"),
    "hl2": (lambda f: _map(lambda h, l: (h + l) / 2, f.col("high"), f.col("low")), "(high + low) / 2"),
    "hlc3": (lambda f: _map(lambda h, l, c: (h + l + c) / 3, f.col("high"), f.col("low"), f.col("close")),
             "(high + low + close) / 3"),
    "vwap": (_vwap, "Volume-weighted average price since the session opened"),
    "tr": (_tr, "True range of the bar"),
    "obv": (_obv, "On-balance volume"),
    "prev_close": (_prev_close, "Previous session's last close"),
    "day_open": (lambda f: _session(f, lambda s, b: (s or b["open"],) * 2), "Session open"),
    "day_high": (lambda f: _session(f, lambda s, b: (max(s, b["high"]) if s else b["high"],) * 2),
                 "Session high so far"),
    "day_low": (lambda f: _session(f, lambda s, b: (min(s, b["low"]) if s else b["low"],) * 2),
                "Session low so far"),
    "gap": (lambda f: _map(lambda o, p: (o / p - 1) * 100 if p else None, f.field("day_open"), f.field("prev_close")),
            "Session open against the previous close, percent"),
    "change": (lambda f: _map(lambda c, p: (c / p - 1) * 100 if p else None, f.col("close"), f.field("prev_close")),
               "Close against the previous session's close, percent"),
    "minutes": (lambda f: [float(t.hour * 60 + t.minute - OPEN_MINUTE) for t in f.local],
                "Minutes from the 09:30 ET open to the start of the bar"),
}


# --- functions ---------------------------------------------------------------------------------


def _macd(f: Frame, fast: int, slow: int, signal: int) -> Tuple[Series, Series]:
    def make():
        line = _map(lambda a, b: a - b, ema(f.col("close"), fast), ema(f.col("close"), slow))
        return line, ema(line, signal)
    return f.cached(("macd", fast, slow, signal), make)


def _stoch_k(f: Frame, n: int, smooth: int) -> Series:
    raw = _map(lambda c, h, l: (c - l) / (h - l) * 100 if h > l else 50.0,
               f.col("close"), highest(f.col("high"), n), lowest(f.col("low"), n))
    return sma(raw, smooth)


def _dmi(f: Frame, n: int) -> Tuple[Series, Series, Series]:
    def make():
        h, l = f.col("high"), f.col("low")
        up = _map(lambda a, b: a - b, h, shift(h, 1))
        dn = _map(lambda a, b: b - a, l, shift(l, 1))
        plus = _map(lambda u, d: u if u > d and u > 0 else 0.0, up, dn)
        minus = _map(lambda u, d: d if d > u and d > 0 else 0.0, up, dn)
        tr = wilder(f.field("tr"), n)
        pdi = _map(lambda a, t: a / t * 100 if t else 0.0, wilder(plus, n), tr)
        mdi = _map(lambda a, t: a / t * 100 if t else 0.0, wilder(minus, n), tr)
        dx = _map(lambda a, b: abs(a - b) / (a + b) * 100 if a + b else 0.0, pdi, mdi)
        return pdi, mdi, wilder(dx, n)
    return f.cached(("dmi", n), make)


def _cci(f: Frame, n: int) -> Series:
    def last(w: List[float]) -> float:
        mean = sum(w) / n
        dev = sum(abs(v - mean) for v in w) / n
        return (w[-1] - mean) / (0.015 * dev) if dev else 0.0
    return _roll(f.field("hlc3"), n, last)


def _mfi(f: Frame, n: int) -> Series:
    tp = f.field("hlc3")
    flow = _map(lambda p, v: p * v, tp, f.col("volume"))
    up = _map(lambda a, b, m: m if a > b else 0.0, tp, shift(tp, 1), flow)
    dn = _map(lambda a, b, m: m if a < b else 0.0, tp, shift(tp, 1), flow)
    plus, minus = _roll(up, n, sum), _roll(dn, n, sum)
    return _map(lambda a, b: 100.0 if not b and a else 50.0 if not b else 100 - 100 / (1 + a / b), plus, minus)


def _band(f: Frame, n: int, k: float) -> Series:
    c = f.col("close")
    return _map(lambda m, s: m + k * s, sma(c, n), stdev(c, n))


def _keltner(f: Frame, n: int, k: float) -> Series:
    return _map(lambda m, a: m + k * a, ema(f.col("close"), n), wilder(f.field("tr"), n))


def _squeeze(f: Frame, n: int) -> Conditions:
    """Bollinger Bands (2 sd) inside Keltner Channels (1.5 ATR): volatility is compressed."""
    return _map(lambda bu, bl, ku, kl: bu < ku and bl > kl,
                _band(f, n, 2.0), _band(f, n, -2.0), _keltner(f, n, 1.5), _keltner(f, n, -1.5))


def _house(f: Frame, side: str, least: float) -> Conditions:
    """The desk's own technical rule (trader.technicals), bar by bar."""
    def make() -> List[Dict[str, Any]]:
        close = f.col("close")
        line, signal = _macd(f, 12, 26, 9)
        rows = zip(close, rsi_of(close, 14), line, signal, sma(close, 20), ema(close, 20))
        keys = ("current_price", "rsi", "macd", "macd_signal", "sma_20", "ema_20")
        return [technicals.score_indicators(dict(zip(keys, row))) for row in rows]
    return [s["signal"] == side and s["strength"] >= least for s in f.cached("house", make)]


def _opening_range(f: Frame, minutes: int, side: str) -> Series:
    """High or low of the first `minutes` of the session, once that range is complete."""
    out: Series = []
    day, value = None, None
    pick = max if side == "high" else min
    offsets = f.field("minutes")
    # The bar must END by the cutoff to belong to the range.
    seconds = _bar_seconds(f)
    for bar, date, start in zip(f.bars, f.dates, offsets):
        if date != day:
            day, value = date, None
        if start < 0:
            out.append(None)
        elif start + seconds / 60 <= minutes:
            value = bar[side] if value is None else pick(value, bar[side])
            out.append(value if start + seconds / 60 >= minutes else None)
        else:
            out.append(value)
    return out


def _bar_seconds(f: Frame) -> int:
    def make() -> int:
        # Only the first few bars, so the answer never depends on later data.
        gaps = [b["time"] - a["time"] for a, b in zip(f.bars[:12], f.bars[1:12]) if b["time"] > a["time"]]
        return min(gaps) if gaps else 60
    return f.cached("bar_seconds", make)


def _bars_since(cond: Conditions) -> Series:
    out: Series = []
    since: Optional[float] = None
    for c in cond:
        since = 0.0 if c else None if since is None else since + 1
        out.append(since)
    return out


def _count(cond: Conditions, n: int) -> Series:
    return _roll([None if c is None else float(c) for c in cond], n, sum)


def _slope(x: Series, n: int) -> Series:
    """Least-squares slope per bar."""
    mx = (n - 1) / 2
    den = sum((i - mx) ** 2 for i in range(n))
    return _roll(x, n, lambda w: sum((i - mx) * v for i, v in enumerate(w)) / den if den else 0.0)


@dataclass(frozen=True)
class Fn:
    """params: (name, kind, default). kind: series, cond, int (a whole number of bars) or num.
    default None means the argument is required."""
    impl: Callable[..., Any]
    params: Tuple[Tuple[str, str, Any], ...]
    returns: str
    doc: str


N = ("n", "int")
X = ("x", "series", None)
FUNCTIONS: Dict[str, Fn] = {
    "sma": Fn(lambda f, x, n: sma(x, n), (X, (*N, 20)), "num", "Simple moving average"),
    "ema": Fn(lambda f, x, n: ema(x, n), (X, (*N, 20)), "num", "Exponential moving average"),
    "wma": Fn(lambda f, x, n: wma(x, n), (X, (*N, 20)), "num", "Weighted moving average"),
    "wilder": Fn(lambda f, x, n: wilder(x, n), (X, (*N, 14)), "num", "Wilder's smoothing"),
    "stdev": Fn(lambda f, x, n: stdev(x, n), (X, (*N, 20)), "num", "Standard deviation"),
    "sum": Fn(lambda f, x, n: _roll(x, n, sum), (X, (*N, None)), "num", "Sum of the last n values"),
    "highest": Fn(lambda f, x, n: highest(x, n), (X, (*N, 20)), "num", "Highest of the last n values, this bar included"),
    "lowest": Fn(lambda f, x, n: lowest(x, n), (X, (*N, 20)), "num", "Lowest of the last n values, this bar included"),
    "slope": Fn(lambda f, x, n: _slope(x, n), (X, (*N, 10)), "num", "Straight-line slope per bar"),
    "zscore": Fn(lambda f, x, n: _map(lambda v, m, s: (v - m) / s if s else 0.0, x, sma(x, n), stdev(x, n)),
                 (X, (*N, 20)), "num", "Distance from the average in standard deviations"),
    "roc": Fn(lambda f, x, n: _map(lambda a, b: (a / b - 1) * 100 if b else None, x, shift(x, n)),
              (X, (*N, 10)), "num", "Percent change over n bars"),
    "abs": Fn(lambda f, x: _map(abs, x), (X,), "num", "Absolute value"),
    "max": Fn(lambda f, a, b: _map(max, a, b), (("a", "series", None), ("b", "series", None)), "num", "Larger of two"),
    "min": Fn(lambda f, a, b: _map(min, a, b), (("a", "series", None), ("b", "series", None)), "num", "Smaller of two"),
    "rsi": Fn(lambda f, n: rsi_of(f.col("close"), n), ((*N, 14),), "num", "Relative strength index (Wilder), 0-100"),
    "macd": Fn(lambda f, a, b, c: _macd(f, a, b, c)[0],
               (("fast", "int", 12), ("slow", "int", 26), ("signal", "int", 9)), "num", "MACD line"),
    "macd_signal": Fn(lambda f, a, b, c: _macd(f, a, b, c)[1],
                      (("fast", "int", 12), ("slow", "int", 26), ("signal", "int", 9)), "num", "MACD signal line"),
    "macd_hist": Fn(lambda f, a, b, c: _map(lambda m, s: m - s, *_macd(f, a, b, c)),
                    (("fast", "int", 12), ("slow", "int", 26), ("signal", "int", 9)), "num", "MACD minus its signal"),
    "atr": Fn(lambda f, n: wilder(f.field("tr"), n), ((*N, 14),), "num", "Average true range"),
    "atr_pct": Fn(lambda f, n: _map(lambda a, c: a / c * 100 if c else None, wilder(f.field("tr"), n), f.col("close")),
                  ((*N, 14),), "num", "Average true range as a percent of price"),
    "adx": Fn(lambda f, n: _dmi(f, n)[2], ((*N, 14),), "num", "Trend strength, 0-100"),
    "di_plus": Fn(lambda f, n: _dmi(f, n)[0], ((*N, 14),), "num", "Upward directional index"),
    "di_minus": Fn(lambda f, n: _dmi(f, n)[1], ((*N, 14),), "num", "Downward directional index"),
    "stoch_k": Fn(lambda f, n, s: _stoch_k(f, n, s), ((*N, 14), ("smooth", "int", 3)), "num", "Stochastic %K, 0-100"),
    "stoch_d": Fn(lambda f, n, s, d: sma(_stoch_k(f, n, s), d),
                  ((*N, 14), ("smooth", "int", 3), ("d", "int", 3)), "num", "Stochastic %D, 0-100"),
    "cci": Fn(_cci, ((*N, 20),), "num", "Commodity channel index"),
    "mfi": Fn(_mfi, ((*N, 14),), "num", "Money flow index, 0-100"),
    "bb_upper": Fn(lambda f, n, k: _band(f, n, k), ((*N, 20), ("k", "num", 2.0)), "num", "Upper Bollinger Band"),
    "bb_lower": Fn(lambda f, n, k: _band(f, n, -k), ((*N, 20), ("k", "num", 2.0)), "num", "Lower Bollinger Band"),
    "bb_width": Fn(lambda f, n, k: _map(lambda u, l, m: (u - l) / m * 100 if m else None, _band(f, n, k),
                                        _band(f, n, -k), sma(f.col("close"), n)),
                   ((*N, 20), ("k", "num", 2.0)), "num", "Bollinger Band width, percent of the average"),
    "kc_upper": Fn(lambda f, n, k: _keltner(f, n, k), ((*N, 20), ("k", "num", 1.5)), "num", "Upper Keltner Channel"),
    "kc_lower": Fn(lambda f, n, k: _keltner(f, n, -k), ((*N, 20), ("k", "num", 1.5)), "num", "Lower Keltner Channel"),
    "rvol": Fn(lambda f, n: _map(_div, f.col("volume"), shift(sma(f.col("volume"), n), 1)),
               ((*N, 20),), "num", "Volume against the average of the n bars before it"),
    "or_high": Fn(lambda f, m: _opening_range(f, m, "high"), (("minutes", "int", 30),), "num",
                  "High of the first minutes of the session, once complete"),
    "or_low": Fn(lambda f, m: _opening_range(f, m, "low"), (("minutes", "int", 30),), "num",
                 "Low of the first minutes of the session, once complete"),
    "desk_buy": Fn(lambda f, k: _house(f, "BUY", k), (("strength", "num", 0.5),), "bool",
                   "The desk's built-in technical rule says BUY at this strength or more"),
    "desk_sell": Fn(lambda f, k: _house(f, "SELL", k), (("strength", "num", 0.5),), "bool",
                    "The desk's built-in technical rule says SELL at this strength or more"),
    "squeeze": Fn(_squeeze, ((*N, 20),), "bool", "True while Bollinger Bands sit inside Keltner Channels"),
    "rising": Fn(lambda f, x, n: _map(lambda a, b: a > b, x, shift(x, n)), (X, (*N, 1)), "bool", "Higher than n bars ago"),
    "falling": Fn(lambda f, x, n: _map(lambda a, b: a < b, x, shift(x, n)), (X, (*N, 1)), "bool", "Lower than n bars ago"),
    "bars_since": Fn(lambda f, c: _bars_since(c), (("condition", "cond", None),), "num",
                     "Bars since the condition was last true"),
    "count": Fn(lambda f, c, n: _count(c, n), (("condition", "cond", None), (*N, 10)), "num",
                "How many of the last n bars met the condition"),
}

# Names thinkorswim and TradingView users already type.
ALIASES = {"average": "sma", "expaverage": "ema", "wildersaverage": "wilder", "movingaverage": "sma", "avg": "sma",
           "std": "stdev", "ma": "sma", "averagetruerange": "atr", "last": "close", "price": "close",
           "relvolume": "rvol", "barssince": "bars_since", "c": "close", "o": "open", "h": "high", "l": "low",
           "v": "volume", "pctchange": "change", "ttm_squeeze": "squeeze"}
KEYWORDS = {"and", "or", "not", "crosses", "above", "below", "true", "false"}


# --- parser -----------------------------------------------------------------------------------------

TOKEN = re.compile(r"\s*(?:(\d+\.?\d*|\.\d+)|([A-Za-z_][A-Za-z_0-9]*)|(<=|>=|==|!=|&&|\|\||[-+*/()<>,\[\]!]))")


@dataclass(frozen=True)
class Node:
    op: str
    kind: str                       # "num" or "bool"
    args: Tuple[Any, ...] = ()


def _tokens(text: str) -> List[str]:
    out, pos = [], 0
    text = text.rstrip()
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ExpressionError(f"Cannot read {text[pos:].strip()[:12]!r}")
        out.append(m.group(0).strip())
        pos = m.end()
    return out


class _Parser:
    def __init__(self, text: str) -> None:
        self.toks = _tokens(text)
        self.i = 0
        self.nodes = 0
        self.depth = 0

    def peek(self) -> str:
        return self.toks[self.i].lower() if self.i < len(self.toks) else ""

    def take(self, *options: str) -> Optional[str]:
        if self.peek() in options and self.peek():
            self.i += 1
            return self.toks[self.i - 1].lower()
        return None

    def expect(self, tok: str) -> None:
        if not self.take(tok):
            raise ExpressionError(f"Expected {tok!r} " + (f"before {self.peek()!r}" if self.peek() else "at the end"))

    def node(self, op: str, kind: str, *args: Any) -> Node:
        self.nodes += 1
        if self.nodes > MAX_NODES:
            raise ExpressionError("This expression is too long")
        return Node(op, kind, args)

    @staticmethod
    def need(node: Node, kind: str, where: str) -> Node:
        if node.kind != kind:
            raise ExpressionError(f"{where} needs a condition, like close > 100" if kind == "bool"
                                  else f"{where} needs a number, not a condition")
        return node

    def parse(self) -> Node:
        node = self.either()
        if self.peek():
            raise ExpressionError(f"Did not expect {self.peek()!r} here")
        return node

    def either(self) -> Node:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise ExpressionError("Too many nested brackets")
        left = self.both()
        while self.take("or", "||"):
            left = self.node("or", "bool", self.need(left, "bool", "'or'"), self.need(self.both(), "bool", "'or'"))
        self.depth -= 1
        return left

    def both(self) -> Node:
        left = self.negated()
        while self.take("and", "&&"):
            left = self.node("and", "bool", self.need(left, "bool", "'and'"), self.need(self.negated(), "bool", "'and'"))
        return left

    def negated(self) -> Node:
        flips = 0
        while self.take("not", "!"):
            flips += 1
        node = self.compare()
        for _ in range(flips % 2):
            node = self.node("not", "bool", self.need(node, "bool", "'not'"))
        if flips and not flips % 2:
            self.need(node, "bool", "'not'")
        return node

    def compare(self) -> Node:
        left = self.add()
        op = self.take("<", "<=", ">", ">=", "==", "!=")
        if op:
            right = self.add()
            node = self.node(op, "bool", self.need(left, "num", f"'{op}'"), self.need(right, "num", f"'{op}'"))
            if self.peek() in ("<", "<=", ">", ">=", "==", "!="):
                raise ExpressionError("Compare two values at a time: a < b and b < c")
            return node
        if self.take("crosses"):
            way = self.take("above", "below") or "either"
            right = self.add()
            return self.node(f"crosses {way}", "bool", self.need(left, "num", "'crosses'"),
                             self.need(right, "num", "'crosses'"))
        return left

    def add(self) -> Node:
        left = self.mul()
        while (op := self.take("+", "-")):
            left = self.node(op, "num", self.need(left, "num", f"'{op}'"), self.need(self.mul(), "num", f"'{op}'"))
        return left

    def mul(self) -> Node:
        left = self.unary()
        while (op := self.take("*", "/")):
            left = self.node(op, "num", self.need(left, "num", f"'{op}'"), self.need(self.unary(), "num", f"'{op}'"))
        return left

    def unary(self) -> Node:
        flips = 0
        while self.take("-"):
            flips += 1
        node = self.postfix()
        if flips:
            self.need(node, "num", "'-'")
        return self.node("neg", "num", node) if flips % 2 else node

    def postfix(self) -> Node:
        node = self.primary()
        while self.take("["):
            if self.peek() == "-":
                raise ExpressionError("x[-1] would look into the future; use x[1] for the bar before")
            n = self.integer("bars back")
            self.expect("]")
            node = self.node("shift", node.kind, node, n)
        return node

    def integer(self, what: str, least: int = 0) -> int:
        tok = self.peek()
        if not tok.isdigit():
            raise ExpressionError(f"{what} must be a whole number" + (f", not {tok!r}" if tok else ""))
        self.i += 1
        n = int(tok)
        if not least <= n <= MAX_PERIOD:
            raise ExpressionError(f"{what} must be between {least} and {MAX_PERIOD}")
        return n

    def number(self, what: str) -> float:
        sign = -1 if self.take("-") else 1
        tok = self.peek()
        if not re.fullmatch(r"\d+\.?\d*|\.\d+", tok):
            raise ExpressionError(f"{what} must be a number")
        self.i += 1
        return sign * float(tok)

    def primary(self) -> Node:
        tok = self.peek()
        if not tok:
            raise ExpressionError("The expression ends too early")
        if self.take("("):
            node = self.either()
            self.expect(")")
            return node
        self.i += 1
        if re.fullmatch(r"\d+\.?\d*|\.\d+", tok):
            return self.node("const", "num", float(tok))
        if tok in ("true", "false"):
            return self.node("const", "bool", tok == "true")
        name = ALIASES.get(tok, tok)
        if self.peek() == "(" and name in FUNCTIONS:
            return self.call(name)
        if name in FIELDS and self.peek() != "(":
            return self.node("field", "num", name)
        if name in FUNCTIONS:
            if all(p[2] is not None for p in FUNCTIONS[name].params):  # `rsi < 30` means rsi() < 30
                return self.node("call", FUNCTIONS[name].returns, name, tuple(p[2] for p in FUNCTIONS[name].params))
            raise ExpressionError(f"{name} needs its arguments, like {signature(name)}")
        if name in KEYWORDS or not name[0].isalpha():
            raise ExpressionError(f"Did not expect {tok!r} here")
        close = _nearest(name)
        raise ExpressionError(f"Unknown name {tok!r}" + (f". Did you mean {close}?" if close else ""))

    def call(self, name: str) -> Node:
        fn = FUNCTIONS[name]
        self.expect("(")
        args: List[Any] = []
        # rsi(close, 14): people coming from other platforms name the price first.
        if fn.params and fn.params[0][1] == "int" and self.peek() in ("close", "c"):
            self.i += 1
            if self.peek() != ")":
                self.expect(",")
        given = 0
        for pname, kind, default in fn.params:
            if self.peek() == ")":
                if default is None:
                    raise ExpressionError(f"{name} needs {pname}: {signature(name)}")
                args.append(default)
                continue
            if given:
                self.expect(",")
            given += 1
            label = f"{name}'s {pname}"
            if kind == "int":
                args.append(self.integer(label, least=1))
            elif kind == "num":
                args.append(self.number(label))
            else:
                args.append(self.need(self.either(), "bool" if kind == "cond" else "num", label))
        self.expect(")")
        return self.node("call", fn.returns, name, tuple(args))


def _nearest(name: str) -> Optional[str]:
    import difflib

    hit = difflib.get_close_matches(name, list(FUNCTIONS) + list(FIELDS), n=1, cutoff=0.6)
    return hit[0] if hit else None


def signature(name: str) -> str:
    return f"{name}({', '.join(p[0] + ('' if p[2] is None else f'={p[2]:g}') for p in FUNCTIONS[name].params)})"


# --- evaluation ----------------------------------------------------------------------------------------


def _bool2(a: Conditions, b: Conditions, op: str) -> Conditions:
    if op == "and":
        return [False if x is False or y is False else None if x is None or y is None else True for x, y in zip(a, b)]
    return [True if x or y else None if x is None or y is None else False for x, y in zip(a, b)]


_COMPARE: Dict[str, Callable[[float, float], bool]] = {
    "<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b, "!=": lambda a, b: a != b}
_MATH: Dict[str, Callable[[float, float], Optional[float]]] = {
    "+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": _div}


def _crosses(a: Series, b: Series, way: str) -> Conditions:
    """Crossed on this bar: on the other side (or touching) one bar ago, through it now."""
    out: Conditions = []
    for now_a, now_b, was_a, was_b in zip(a, b, shift(a, 1), shift(b, 1)):
        if None in (now_a, now_b, was_a, was_b):
            out.append(None)
            continue
        up = now_a > now_b and was_a <= was_b
        down = now_a < now_b and was_a >= was_b
        out.append(up if way == "above" else down if way == "below" else up or down)
    return out


def _run(node: Node, f: Frame) -> List[Any]:
    return f.cached(node, lambda: _compute(node, f))


def _compute(node: Node, f: Frame) -> List[Any]:
    op, args = node.op, node.args
    if op == "const":
        return [args[0]] * len(f)
    if op == "field":
        return f.field(args[0])
    if op == "call":
        fn = FUNCTIONS[args[0]]
        return fn.impl(f, *[_run(a, f) if isinstance(a, Node) else a for a in args[1]])
    if op == "shift":
        return shift(_run(args[0], f), args[1])
    if op == "neg":
        return _map(lambda v: -v, _run(args[0], f))
    if op == "not":
        return [None if v is None else not v for v in _run(args[0], f)]
    a, b = _run(args[0], f), _run(args[1], f)
    if op in ("and", "or"):
        return _bool2(a, b, op)
    if op.startswith("crosses"):
        return _crosses(a, b, op.split()[1])
    return _map(_COMPARE.get(op) or _MATH[op], a, b)


@dataclass(frozen=True)
class Expression:
    text: str
    root: Node

    @property
    def is_condition(self) -> bool:
        return self.root.kind == "bool"

    def series(self, bars: Union[Frame, Sequence[Bar]]) -> List[Any]:
        frame = bars if isinstance(bars, Frame) else Frame(bars)
        return _run(self.root, frame)

    def last(self, bars: Union[Frame, Sequence[Bar]]) -> Any:
        values = self.series(bars)
        return values[-1] if values else None

    def lookback(self) -> int:
        """Roughly how many bars it needs before it can say anything."""
        def need(n: Any) -> int:
            if not isinstance(n, Node):
                return 0
            if n.op == "call":
                own = sum(int(a) for a, p in zip(n.args[1], FUNCTIONS[n.args[0]].params) if p[1] == "int")
                return own + max([need(a) for a in n.args[1]] or [0])
            if n.op == "shift":
                return n.args[1] + need(n.args[0])
            return max([need(a) for a in n.args] or [0]) + (1 if n.op.startswith("crosses") else 0)
        return need(self.root) + 1


def parse(text: str, *, condition: Optional[bool] = None) -> Expression:
    """Parse an expression. condition=True insists on a condition, False on a number."""
    text = (text or "").strip()
    if not text:
        raise ExpressionError("Write a condition, like close > sma(close, 50)")
    if len(text) > MAX_LENGTH:
        raise ExpressionError(f"Keep it under {MAX_LENGTH} characters")
    root = _Parser(text).parse()
    if condition is True and root.kind != "bool":
        raise ExpressionError("This is a number, not a condition. Compare it with something, like rsi(14) < 30")
    if condition is False and root.kind != "num":
        raise ExpressionError("This is a condition, not a number")
    return Expression(text, root)


def reference() -> Dict[str, Any]:
    """The whole language, for the desk's help panel and for the copilot."""
    return {
        "fields": {name: doc for name, (_, doc) in FIELDS.items()},
        "functions": {signature(name): fn.doc + (" (condition)" if fn.returns == "bool" else "")
                      for name, fn in FUNCTIONS.items()},
        "operators": ["+ - * /", "< <= > >= == !=", "and, or, not", "a crosses above b, a crosses below b, a crosses b",
                      "x[n]: the value n bars ago"],
        "examples": {
            "Trend pullback": "close > sma(close, 50) and rsi(14) crosses above 40",
            "Opening range breakout": "close crosses above or_high(30) and rvol(20) > 1.5 and minutes < 150",
            "20-bar breakout on volume": "close > highest(high, 20)[1] and rvol(20) > 2",
            "VWAP reclaim": "close crosses above vwap and change > 0",
            "Oversold bounce": "rsi(14) < 30 and close > open",
            "Squeeze release": "squeeze(20)[1] and not squeeze(20) and close > ema(close, 20)",
        },
    }
