#!/usr/bin/env python3
"""
Market data feed for the live trading desk.

Quotes come from Alpaca's multi-symbol snapshot endpoint (one request for the
whole watchlist, with bid/ask, day OHLC and previous close), falling back to
Yahoo Finance when the optional yfinance package is installed. Chart bars come
from Alpaca bars, with the same fallback.

``DESK_DEMO_MODE=true`` swaps both for a seeded random-walk simulator so the
desk can be explored without API keys. Every demo payload carries
``source="demo"`` and the UI labels it as simulated data.
"""

from __future__ import annotations

import logging
import math
import os
import random
import threading
import time
from datetime import datetime, time as clock_time, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests

logger = logging.getLogger(__name__)

MARKET_TZ = ZoneInfo("America/New_York")
SESSION_OPEN, SESSION_CLOSE = clock_time(9, 30), clock_time(16, 0)

TIMEFRAMES = {
    # desk timeframe: (alpaca timeframe, seconds per bar, lookback days, yahoo period, yahoo interval)
    "1Min": ("1Min", 60, 3, "5d", "1m"),
    "5Min": ("5Min", 300, 10, "1mo", "5m"),
    "15Min": ("15Min", 900, 30, "1mo", "15m"),
    "1Hour": ("1Hour", 3600, 120, "6mo", "1h"),
    "1Day": ("1Day", 86400, 730, "2y", "1d"),
}
DEFAULT_TIMEFRAME = "5Min"


def demo_mode_enabled() -> bool:
    return os.getenv("DESK_DEMO_MODE", "false").strip().lower() in {"1", "true", "yes", "on"}


# Providers whose prices may be used for a broker order. Anything else, including a
# missing source, is refused: simulated bars carry current timestamps, so only the
# source tells them apart from real ones.
REAL_SOURCES = frozenset({"alpaca", "yahoo_finance"})


def order_price_problem(source: Optional[str]) -> Optional[str]:
    """Why prices from this source may not be used for a broker order, or None if they may."""
    if demo_mode_enabled():
        return "demo mode (DESK_DEMO_MODE=true) has simulated prices"
    if source not in REAL_SOURCES:
        return f"price source is {source or 'unknown'}, not real market data"
    return None


def _alpaca_credentials() -> Optional[Dict[str, str]]:
    key = os.getenv("ALPACA_API_KEY") or os.getenv("ALPACA_KEY_ID")
    secret = os.getenv("ALPACA_SECRET_KEY") or os.getenv("ALPACA_SECRET")
    if not key or not secret:
        return None
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def _alpaca_data_url() -> str:
    return os.getenv("ALPACA_DATA_BASE_URL", "https://data.alpaca.markets").rstrip("/")


def _alpaca_feed() -> str:
    return os.getenv("ALPACA_DATA_FEED", "iex")


def _to_epoch(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, datetime):
        return int(value.timestamp())
    try:
        return int(datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp())
    except ValueError:
        return None


def _quote(symbol: str, source: str, *, last: Optional[float], prev_close: Optional[float] = None,
           bid: Optional[float] = None, ask: Optional[float] = None,
           bid_size: Optional[float] = None, ask_size: Optional[float] = None,
           open_: Optional[float] = None, high: Optional[float] = None,
           low: Optional[float] = None, volume: Optional[float] = None,
           timestamp: Any = None) -> Dict[str, Any]:
    change = change_pct = None
    if last is not None and prev_close:
        change = last - prev_close
        change_pct = change / prev_close * 100
    return {
        "symbol": symbol,
        "last": last,
        "bid": bid,
        "ask": ask,
        "bid_size": bid_size,
        "ask_size": ask_size,
        "open": open_,
        "high": high,
        "low": low,
        "prev_close": prev_close,
        "change": change,
        "change_pct": change_pct,
        "volume": volume,
        "timestamp": _to_epoch(timestamp) or int(time.time()),
        "source": source,
    }


# ----------------------------------------------------------------------
# Alpaca
# ----------------------------------------------------------------------

def _alpaca_snapshots(symbols: List[str], headers: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    resp = requests.get(
        f"{_alpaca_data_url()}/v2/stocks/snapshots",
        headers=headers,
        params={"symbols": ",".join(symbols), "feed": _alpaca_feed()},
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json() or {}
    # The endpoint returns {SYMBOL: snapshot}; older versions nest under "snapshots".
    snapshots = payload.get("snapshots", payload) if isinstance(payload, dict) else {}

    quotes = {}
    for symbol in symbols:
        snap = snapshots.get(symbol)
        if not snap:
            continue
        trade = snap.get("latestTrade") or {}
        nbbo = snap.get("latestQuote") or {}
        daily = snap.get("dailyBar") or {}
        prev = snap.get("prevDailyBar") or {}
        minute = snap.get("minuteBar") or {}
        last = trade.get("p") or minute.get("c") or daily.get("c")
        if last is None:
            continue
        quotes[symbol] = _quote(
            symbol, "alpaca",
            last=float(last),
            prev_close=float(prev["c"]) if prev.get("c") else None,
            bid=nbbo.get("bp") or None,
            ask=nbbo.get("ap") or None,
            bid_size=nbbo.get("bs"),
            ask_size=nbbo.get("as"),
            open_=daily.get("o"),
            high=daily.get("h"),
            low=daily.get("l"),
            volume=daily.get("v"),
            timestamp=trade.get("t") or minute.get("t"),
        )
    return quotes


def _alpaca_bars(symbol: str, timeframe: str, limit: int, headers: Dict[str, str]) -> List[Dict[str, Any]]:
    alpaca_tf, _, lookback_days, _, _ = TIMEFRAMES[timeframe]
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=lookback_days)
    resp = requests.get(
        f"{_alpaca_data_url()}/v2/stocks/{symbol}/bars",
        headers=headers,
        params={
            "timeframe": alpaca_tf,
            "start": start.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "end": end.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "limit": min(limit, 10000),
            # Raw prices show a 10-for-1 split as a 90% crash, which wrecks every indicator.
            "adjustment": "split",
            "feed": _alpaca_feed(),
            "sort": "desc",
        },
        timeout=10,
    )
    resp.raise_for_status()
    bars = (resp.json() or {}).get("bars") or []
    out = [
        {
            "time": _to_epoch(bar.get("t")),
            "open": float(bar["o"]),
            "high": float(bar["h"]),
            "low": float(bar["l"]),
            "close": float(bar["c"]),
            "volume": float(bar.get("v") or 0),
        }
        for bar in bars
        if bar.get("t") and bar.get("c") is not None
    ]
    out.reverse()
    return out


# ----------------------------------------------------------------------
# Yahoo Finance (optional fallback: only when the yfinance package is installed)
# ----------------------------------------------------------------------

def yahoo_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("yfinance") is not None


def _yahoo_quote(symbol: str) -> Optional[Dict[str, Any]]:
    import yfinance as yf

    info = yf.Ticker(symbol).fast_info
    last = getattr(info, "last_price", None)
    if not last:
        return None
    return _quote(
        symbol, "yahoo_finance",
        last=float(last),
        prev_close=float(getattr(info, "previous_close", 0) or 0) or None,
        open_=getattr(info, "open", None),
        high=getattr(info, "day_high", None),
        low=getattr(info, "day_low", None),
        volume=getattr(info, "last_volume", None),
    )


def _yahoo_bars(symbol: str, timeframe: str, limit: int) -> List[Dict[str, Any]]:
    import yfinance as yf

    _, _, _, period, interval = TIMEFRAMES[timeframe]
    hist = yf.Ticker(symbol).history(period=period, interval=interval)
    bars = [
        {
            "time": int(idx.timestamp()),
            "open": float(row["Open"]),
            "high": float(row["High"]),
            "low": float(row["Low"]),
            "close": float(row["Close"]),
            "volume": float(row["Volume"] or 0),
        }
        for idx, row in hist.iterrows()
        if row["Close"] == row["Close"]  # drop NaN rows
    ]
    return bars[-limit:]


# ----------------------------------------------------------------------
# Demo simulator
# ----------------------------------------------------------------------

class DemoMarket:
    """Seeded random-walk market so the desk runs without credentials."""

    BASE_PRICES = {
        "AAPL": 228.0, "MSFT": 431.0, "NVDA": 121.0, "TSLA": 251.0, "AMZN": 187.0,
        "GOOGL": 164.0, "META": 566.0, "SPY": 571.0, "QQQ": 487.0, "AMD": 158.0,
        "JPM": 211.0, "KO": 71.0, "T": 22.0, "O": 63.0, "VZ": 44.0,
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Dict[str, Dict[str, float]] = {}

    def _init_symbol(self, symbol: str) -> Dict[str, float]:
        rng = random.Random(symbol)
        base = self.BASE_PRICES.get(symbol, rng.uniform(20, 400))
        prev_close = base * (1 + rng.uniform(-0.01, 0.01))
        state = {
            "prev_close": prev_close,
            "last": prev_close * (1 + rng.uniform(-0.015, 0.015)),
            "open": prev_close * (1 + rng.uniform(-0.004, 0.004)),
            "volume": rng.uniform(2e6, 3e7),
            "vol": rng.uniform(0.0006, 0.0015),
        }
        state["high"] = max(state["open"], state["last"])
        state["low"] = min(state["open"], state["last"])
        return state

    def quotes(self, symbols: Iterable[str]) -> Dict[str, Dict[str, Any]]:
        out = {}
        with self._lock:
            for symbol in symbols:
                state = self._state.get(symbol) or self._init_symbol(symbol)
                self._state[symbol] = state
                drift = (state["prev_close"] - state["last"]) * 0.002
                state["last"] = max(0.5, state["last"] + drift + random.gauss(0, state["vol"]) * state["last"])
                state["high"] = max(state["high"], state["last"])
                state["low"] = min(state["low"], state["last"])
                state["volume"] += random.uniform(500, 20000)
                spread = max(0.01, state["last"] * 0.0002)
                out[symbol] = _quote(
                    symbol, "demo",
                    last=round(state["last"], 2),
                    prev_close=round(state["prev_close"], 2),
                    bid=round(state["last"] - spread / 2, 2),
                    ask=round(state["last"] + spread / 2, 2),
                    bid_size=random.randint(1, 20) * 100,
                    ask_size=random.randint(1, 20) * 100,
                    open_=round(state["open"], 2),
                    high=round(state["high"], 2),
                    low=round(state["low"], 2),
                    volume=int(state["volume"]),
                )
        return out

    def bars(self, symbol: str, timeframe: str, limit: int) -> List[Dict[str, Any]]:
        seconds = TIMEFRAMES[timeframe][1]
        last = self.quotes([symbol])[symbol]["last"]
        rng = random.Random(f"{symbol}:{timeframe}")
        now = int(time.time()) // seconds * seconds
        vol = 0.0012 * math.sqrt(seconds / 60)
        # Walk backwards from the live price so the chart meets the quote.
        closes = [last]
        for _ in range(limit - 1):
            closes.append(closes[-1] / (1 + rng.gauss(0.00005, vol)))
        closes.reverse()
        bars = []
        prev = closes[0]
        for i, close in enumerate(closes):
            open_ = prev
            wick = abs(rng.gauss(0, vol / 2)) * close
            bars.append({
                "time": now - (limit - 1 - i) * seconds,
                "open": round(open_, 2),
                "high": round(max(open_, close) + wick, 2),
                "low": round(min(open_, close) - wick, 2),
                "close": round(close, 2),
                "volume": int(rng.uniform(0.3, 1.7) * 50000 * math.sqrt(seconds / 60)),
            })
            prev = close
        return bars

    def history(self, symbol: str, timeframe: str, days: int, now: datetime) -> List[Dict[str, Any]]:
        """Regular-session bars going back `days`. A random walk with no drift: any strategy
        that looks good on it is looking at noise."""
        seconds = TIMEFRAMES[timeframe][1]
        rng = random.Random(f"{symbol}:{timeframe}:{days}")
        vol = 0.0012 * math.sqrt(min(seconds, 23400) / 60)
        price = self.BASE_PRICES.get(symbol, 100.0)
        bars: List[Dict[str, Any]] = []
        day = now.astimezone(MARKET_TZ).date() - timedelta(days=days)
        while day <= now.astimezone(MARKET_TZ).date():
            if day.weekday() < 5:
                opened = int(datetime.combine(day, SESSION_OPEN, MARKET_TZ).timestamp())
                price *= math.exp(rng.gauss(0, vol * 2))
                for i in range(1 if seconds >= 86400 else math.ceil(23400 / seconds)):
                    open_ = price
                    price = open_ * math.exp(rng.gauss(0, vol))
                    wick = abs(rng.gauss(0, vol / 2)) * price
                    busy = 1.8 - 1.6 * math.sin(math.pi * (i * seconds % 23400) / 23400)
                    bars.append({"time": opened + i * seconds, "open": round(open_, 2),
                                 "high": round(max(open_, price) + wick, 2), "low": round(min(open_, price) - wick, 2),
                                 "close": round(price, 2),
                                 "volume": int(rng.uniform(0.5, 1.5) * busy * 50000 * math.sqrt(seconds / 60))})
            day += timedelta(days=1)
        return bars


demo_market = DemoMarket()


def demo_candles(symbol: str, intervals: Iterable[str], outputsize: int) -> Dict[str, List[Dict[str, Any]]]:
    """Simulated candles in the pipeline's fetcher format (newest first)."""
    interval_map = {"1min": "1Min", "15min": "15Min", "1h": "1Hour"}
    data = {}
    for interval in intervals:
        timeframe = interval_map.get(interval)
        if not timeframe:
            data[interval] = []
            continue
        bars = demo_market.bars(symbol.upper(), timeframe, max(10, min(outputsize, 1000)))
        data[interval] = [
            {
                "datetime": datetime.fromtimestamp(bar["time"], timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "open": bar["open"],
                "high": bar["high"],
                "low": bar["low"],
                "close": bar["close"],
                "volume": bar["volume"],
            }
            for bar in reversed(bars)
        ]
    return data


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def get_quotes(symbols: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """Return the latest quote for each symbol that any provider could price."""
    symbols = [s.upper() for s in dict.fromkeys(symbols) if s]
    if not symbols:
        return {}
    if demo_mode_enabled():
        return demo_market.quotes(symbols)

    quotes: Dict[str, Dict[str, Any]] = {}
    headers = _alpaca_credentials()
    if headers:
        try:
            quotes.update(_alpaca_snapshots(symbols, headers))
        except Exception as exc:
            logger.warning(f"Alpaca snapshot request failed: {exc}")

    if not yahoo_available():
        return quotes
    for symbol in symbols:
        if symbol in quotes:
            continue
        try:
            quote = _yahoo_quote(symbol)
            if quote:
                quotes[symbol] = quote
        except Exception as exc:
            logger.warning(f"Yahoo quote failed for {symbol}: {exc}")
    return quotes


def get_bars(symbol: str, timeframe: str = DEFAULT_TIMEFRAME, limit: int = 300) -> Dict[str, Any]:
    """Return chart bars (oldest first) and the provider that served them."""
    symbol = symbol.upper()
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Use one of: {', '.join(TIMEFRAMES)}")
    limit = max(10, min(int(limit), 1000))

    if demo_mode_enabled():
        return {"symbol": symbol, "timeframe": timeframe, "source": "demo",
                "bars": demo_market.bars(symbol, timeframe, limit)}

    errors = []
    headers = _alpaca_credentials()
    if headers:
        try:
            bars = _alpaca_bars(symbol, timeframe, limit, headers)
            if bars:
                return {"symbol": symbol, "timeframe": timeframe, "source": "alpaca", "bars": bars}
            errors.append("alpaca: no bars")
        except Exception as exc:
            errors.append(f"alpaca: {exc}")
    if not yahoo_available():
        errors.append("yahoo_finance: not installed (pip install yfinance)")
        return {"symbol": symbol, "timeframe": timeframe, "source": None, "bars": [], "errors": errors}
    try:
        bars = _yahoo_bars(symbol, timeframe, limit)
        if bars:
            return {"symbol": symbol, "timeframe": timeframe, "source": "yahoo_finance", "bars": bars}
        errors.append("yahoo_finance: no bars")
    except Exception as exc:
        errors.append(f"yahoo_finance: {exc}")

    return {"symbol": symbol, "timeframe": timeframe, "source": None, "bars": [], "errors": errors}


# ----------------------------------------------------------------------
# Bars fit to compute a signal on
# ----------------------------------------------------------------------

def _bar_end(bar: Dict[str, Any], seconds: int) -> datetime:
    """When the bar is complete. A daily bar completes at 16:00 ET whatever time it is stamped."""
    start = datetime.fromtimestamp(bar["time"], timezone.utc)
    if seconds < 86400:
        return start + timedelta(seconds=seconds)
    # Alpaca stamps daily bars at midnight ET, Yahoo at midnight in the exchange's zone.
    return datetime.combine(start.astimezone(MARKET_TZ).date(), SESSION_CLOSE, MARKET_TZ)


def closed_bars(bars: List[Dict[str, Any]], timeframe: str, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """The bars without the one still forming.

    A signal read from a half-finished bar can vanish by the time it closes, so what the
    desk acted on would not match what the chart, or a backtest, shows afterwards."""
    now = now or datetime.now(timezone.utc)
    seconds = TIMEFRAMES[timeframe][1]
    end = len(bars)
    while end and _bar_end(bars[end - 1], seconds) > now:
        end -= 1
    return bars[:end]


def regular_session(bars: List[Dict[str, Any]], timeframe: str) -> List[Dict[str, Any]]:
    """Intraday bars that overlap 09:30-16:00 ET. Thin pre-market and evening bars distort
    averages, volume and VWAP."""
    seconds = TIMEFRAMES[timeframe][1]
    if seconds >= 86400:
        return bars
    keep = []
    for bar in bars:
        start = datetime.fromtimestamp(bar["time"], timezone.utc).astimezone(MARKET_TZ)
        end = start + timedelta(seconds=seconds)
        if start.weekday() < 5 and start.time() < SESSION_CLOSE and (
                end.date() > start.date() or end.time() > SESSION_OPEN):
            keep.append(bar)
    return keep


def signal_bars(feed: Dict[str, Any], now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """What signals are computed on: completed bars, regular hours only. The demo market
    trades around the clock, so its sessions are left alone."""
    bars = closed_bars(feed.get("bars") or [], feed["timeframe"], now)
    return bars if feed.get("source") == "demo" else regular_session(bars, feed["timeframe"])


# ----------------------------------------------------------------------
# Many symbols and long histories (scanner, alerts, backtester)
# ----------------------------------------------------------------------

BATCH_SYMBOLS = 100
MAX_PAGES = 60
# Alpaca's free plan serves consolidated (SIP) history once it is 15 minutes old.
SIP_DELAY = timedelta(minutes=16)
YAHOO_MAX_DAYS = {"1Min": 7, "5Min": 59, "15Min": 59, "1Hour": 729, "1Day": 36500}
HISTORY_CACHE_SECONDS = 15 * 60
_history_cache: Dict[Any, Tuple[float, Dict[str, Any]]] = {}
_history_lock = threading.Lock()


def _alpaca_multi_bars(symbols: List[str], timeframe: str, start: datetime, end: datetime, feed: str,
                       headers: Dict[str, str], adjustment: str = "split") -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for i in range(0, len(symbols), BATCH_SYMBOLS):
        params = {
            "symbols": ",".join(symbols[i:i + BATCH_SYMBOLS]), "timeframe": TIMEFRAMES[timeframe][0],
            "start": start.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "end": end.replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "limit": 10000, "adjustment": adjustment, "feed": feed, "sort": "asc",
        }
        for page in range(MAX_PAGES):
            resp = requests.get(f"{_alpaca_data_url()}/v2/stocks/bars", headers=headers, params=params, timeout=20)
            resp.raise_for_status()
            body = resp.json() or {}
            for symbol, rows in (body.get("bars") or {}).items():
                out.setdefault(symbol, []).extend(
                    {"time": _to_epoch(b["t"]), "open": float(b["o"]), "high": float(b["h"]), "low": float(b["l"]),
                     "close": float(b["c"]), "volume": float(b.get("v") or 0)} for b in rows)
            token = body.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        else:
            raise RuntimeError(f"more than {MAX_PAGES} pages of history: ask for fewer days or symbols")
    return out


def _yahoo_multi_bars(symbols: List[str], timeframe: str, days: int) -> Dict[str, List[Dict[str, Any]]]:
    import yfinance as yf

    days = min(days, YAHOO_MAX_DAYS[timeframe])
    start = datetime.now(timezone.utc).date() - timedelta(days=days)
    frame = yf.download(symbols, start=start.isoformat(), interval=TIMEFRAMES[timeframe][4], auto_adjust=timeframe == "1Day",
                        progress=False, group_by="ticker", threads=8)
    out = {}
    for symbol in symbols:
        try:
            rows = frame[symbol].dropna()
        except KeyError:
            continue
        bars = [{"time": int(idx.timestamp()), "open": float(r["Open"]), "high": float(r["High"]),
                 "low": float(r["Low"]), "close": float(r["Close"]), "volume": float(r["Volume"] or 0)}
                for idx, r in rows.iterrows()]
        if bars:
            out[symbol] = bars
    return out


def get_history(symbols: Iterable[str], timeframe: str = "15Min", days: int = 60,
                now: Optional[datetime] = None) -> Dict[str, Any]:
    """Completed regular-hours bars for several symbols: {bars: {symbol: [...]}, source, errors}.

    Prices are adjusted for splits, and daily bars for dividends too, so a holding period
    earns what an owner earned. Alpaca's consolidated tape comes first (its live free feed,
    IEX, sees only a few percent of volume), then Yahoo if yfinance is installed."""
    symbols = [s.upper() for s in dict.fromkeys(symbols) if s]
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe {timeframe!r}. Use one of: {', '.join(TIMEFRAMES)}")
    now = now or datetime.now(timezone.utc)
    days = max(2, int(days))
    demo = demo_mode_enabled()
    key = (tuple(symbols), timeframe, days, demo)
    with _history_lock:
        hit = _history_cache.get(key)
        if hit and time.monotonic() - hit[0] < HISTORY_CACHE_SECONDS:
            return hit[1]
    errors: List[str] = []
    raw: Dict[str, List[Dict[str, Any]]] = {}
    source = None
    headers = _alpaca_credentials()
    if demo:
        raw, source = {s: demo_market.history(s, timeframe, days, now) for s in symbols}, "demo"
    elif headers:
        adjustment = "all" if timeframe == "1Day" else "split"
        for feed in dict.fromkeys(("sip", _alpaca_feed())):
            try:
                raw = _alpaca_multi_bars(symbols, timeframe, now - timedelta(days=days), now - SIP_DELAY, feed,
                                         headers, adjustment)
            except Exception as exc:
                errors.append(f"alpaca {feed}: {exc}")
                continue
            if raw:
                source = f"alpaca_{feed}"
                break
    missing = [s for s in symbols if not raw.get(s)]
    if missing and not demo and not raw:
        if yahoo_available():
            try:
                raw, source = _yahoo_multi_bars(missing, timeframe, days), "yahoo_finance"
            except Exception as exc:
                errors.append(f"yahoo_finance: {exc}")
        else:
            errors.append("no history source: set Alpaca keys, or pip install yfinance")
    bars = {s: regular_session(closed_bars(rows, timeframe, now), timeframe) for s, rows in raw.items() if rows}
    result = {"timeframe": timeframe, "days": days, "source": source if bars else None, "bars": bars,
              "missing": [s for s in symbols if not bars.get(s)], "errors": errors}
    if bars:
        with _history_lock:
            if len(_history_cache) > 20:
                _history_cache.clear()
            _history_cache[key] = (time.monotonic(), result)
    return result


def get_many_bars(symbols: Iterable[str], timeframe: str, limit: int = 300) -> Dict[str, Dict[str, Any]]:
    """Recent bars for many symbols, each in get_bars' format. One request per hundred
    symbols on Alpaca, whose free plan allows 200 requests a minute."""
    symbols = [s.upper() for s in dict.fromkeys(symbols) if s]
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe {timeframe!r}. Use one of: {', '.join(TIMEFRAMES)}")
    out: Dict[str, Dict[str, Any]] = {}
    headers = _alpaca_credentials()
    if headers and not demo_mode_enabled():
        now = datetime.now(timezone.utc)
        try:
            many = _alpaca_multi_bars(symbols, timeframe, now - timedelta(days=TIMEFRAMES[timeframe][2]), now,
                                      _alpaca_feed(), headers)
            out = {s: {"symbol": s, "timeframe": timeframe, "source": "alpaca", "bars": rows[-limit:]}
                   for s, rows in many.items() if rows}
        except Exception as exc:
            logger.warning(f"Alpaca multi-symbol bars failed: {exc}")
    rest = [s for s in symbols if s not in out]
    if rest and headers and out:
        return out  # Alpaca answered: what it left out has no bars
    if rest:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=6) as pool:
            for feed in pool.map(lambda s: get_bars(s, timeframe, limit), rest):
                if feed["bars"]:
                    out[feed["symbol"]] = feed
    return out
