"""
Options: the chain, what a position can make or lose, and paper orders for it.

    python -m trader.options chain AAPL --expiry 2027-01-15
    python -m trader.options build AAPL iron_condor --expiry 2027-01-15

analyze() answers the questions to ask before any options trade: the most it can make, the
most it can lose, where it breaks even, how likely it is to end in profit if the market's
own volatility is right, how it moves with price, time and volatility, and what crossing the
bid-ask spread costs.

Prices come from Alpaca's option chain (delayed "indicative" quotes on the free plan), then
Yahoo if yfinance is installed. Greeks are Black-Scholes, without dividends or early exercise:
close for most contracts, off for deep in-the-money options around an ex-dividend date.

Orders are paper only and must have a known worst case: every short call or put needs a
long one of the same kind behind it.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time as clock_time, timedelta, timezone
from statistics import NormalDist
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests

from trader import alpaca, config, market_feed
from trader.market_feed import MARKET_TZ
from trader.news_sources import alpaca_configured, alpaca_data_url, alpaca_headers

N = NormalDist()
MULTIPLIER = 100
RATE = 0.04                 # risk-free rate; option prices barely depend on it over days or weeks
MAX_LEGS = 4
MAX_CONTRACTS = 100
OCC = re.compile(r"^([A-Z.]{1,6})(\d{6})([CP])(\d{8})$")
YEAR = 365.0
STRATEGIES = ("long_call", "long_put", "call_spread", "put_spread", "call_credit_spread", "put_credit_spread",
              "straddle", "strangle", "iron_condor", "butterfly")


class OptionsError(ValueError):
    pass


# --- pricing ---------------------------------------------------------------------------------


def _d1(spot: float, strike: float, years: float, vol: float, rate: float) -> float:
    return (math.log(spot / strike) + (rate + vol * vol / 2) * years) / (vol * math.sqrt(years))


def price(kind: str, spot: float, strike: float, years: float, vol: float, rate: float = RATE) -> float:
    """Black-Scholes value per share. At expiry, what exercising is worth."""
    sign = 1 if kind == "call" else -1
    if years <= 0 or vol <= 0 or spot <= 0:
        return max(0.0, sign * (spot - strike))
    d1 = _d1(spot, strike, years, vol, rate)
    d2 = d1 - vol * math.sqrt(years)
    return sign * (spot * N.cdf(sign * d1) - strike * math.exp(-rate * years) * N.cdf(sign * d2))


def greeks(kind: str, spot: float, strike: float, years: float, vol: float, rate: float = RATE) -> Dict[str, float]:
    """Per share: theta for one calendar day, vega for one point of volatility."""
    sign = 1 if kind == "call" else -1
    if years <= 0 or vol <= 0 or spot <= 0:
        return {"delta": float(sign) if sign * (spot - strike) > 0 else 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    root = math.sqrt(years)
    d1 = _d1(spot, strike, years, vol, rate)
    d2 = d1 - vol * root
    decay = -spot * N.pdf(d1) * vol / (2 * root) - sign * rate * strike * math.exp(-rate * years) * N.cdf(sign * d2)
    return {"delta": sign * N.cdf(sign * d1), "gamma": N.pdf(d1) / (spot * vol * root), "theta": decay / YEAR,
            "vega": spot * N.pdf(d1) * root / 100}


def implied_vol(kind: str, value: float, spot: float, strike: float, years: float, rate: float = RATE) -> Optional[float]:
    """The volatility that gives this price, by bisection. None if no volatility does."""
    if years <= 0 or value <= 0 or spot <= 0:
        return None
    low, high = 0.005, 6.0
    if not price(kind, spot, strike, years, low, rate) - 1e-6 <= value <= price(kind, spot, strike, years, high, rate):
        return None
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if price(kind, spot, strike, years, mid, rate) < value else (low, mid)
    return (low + high) / 2


def years_to(expiry: date, now: Optional[datetime] = None) -> float:
    """Time to 16:00 ET on the expiry date, in years."""
    now = now or datetime.now(timezone.utc)
    end = datetime.combine(expiry, clock_time(16, 0), MARKET_TZ)
    return max(0.0, (end - now).total_seconds() / 86400 / YEAR)


def parse_symbol(occ: str) -> Dict[str, Any]:
    """AAPL270115C00200000 → underlying, expiry, kind, strike."""
    m = OCC.match(occ.strip().upper())
    if not m:
        raise OptionsError(f"{occ!r} is not an option symbol")
    try:
        expiry = datetime.strptime(m[2], "%y%m%d").date()
    except ValueError:
        raise OptionsError(f"{occ!r} has no valid expiry date") from None
    return {"underlying": m[1], "expiry": expiry, "kind": "call" if m[3] == "C" else "put", "strike": int(m[4]) / 1000}


def occ_symbol(underlying: str, expiry: date, kind: str, strike: float) -> str:
    return f"{underlying.upper()}{expiry:%y%m%d}{'C' if kind == 'call' else 'P'}{round(strike * 1000):08d}"


# --- the chain ------------------------------------------------------------------------------------


def _row(symbol: str, bid: Any, ask: Any, last: Any, iv: Any, spot: float, now: datetime,
         extra: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    try:
        parts = parse_symbol(symbol)
    except OptionsError:
        return None  # adjusted contracts deliver something other than 100 shares

    def number(v: Any) -> Optional[float]:
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v > 0 else None
    bid, ask, last, iv = number(bid) or 0.0, number(ask), number(last), number(iv)
    mid = (bid + ask) / 2 if ask and ask >= bid else last
    years = years_to(parts["expiry"], now)
    vol = (implied_vol(parts["kind"], mid, spot, parts["strike"], years) if mid else None) or iv
    g = greeks(parts["kind"], spot, parts["strike"], years, vol) if vol else {}
    return {"symbol": symbol, "kind": parts["kind"], "strike": parts["strike"], "expiry": parts["expiry"].isoformat(),
            "bid": bid, "ask": ask, "mid": round(mid, 4) if mid else None, "last": last, "iv": round(vol, 4) if vol else None,
            **{k: round(v, 5) for k, v in g.items()}, **(extra or {})}


def _alpaca_snapshots(symbol: str, expiry: Optional[date], low: float, high: float, until: Optional[date]) -> Dict[str, Any]:
    params: Dict[str, Any] = {"limit": 1000, "strike_price_gte": round(low, 2), "strike_price_lte": round(high, 2)}
    feed = config.secret("ALPACA_OPTIONS_FEED")
    if feed:
        params["feed"] = feed
    if expiry:
        params["expiration_date"] = expiry.isoformat()
    elif until:
        params["expiration_date_lte"] = until.isoformat()
    out: Dict[str, Any] = {}
    for _ in range(10):
        resp = requests.get(alpaca_data_url(f"/v1beta1/options/snapshots/{symbol}"), headers=alpaca_headers(),
                            params=params, timeout=15)
        resp.raise_for_status()
        body = resp.json() or {}
        out.update(body.get("snapshots") or {})
        if not body.get("next_page_token"):
            break
        params["page_token"] = body["next_page_token"]
    return out


def _demo_chain(symbol: str, spot: float, expiry: Optional[date], now: datetime) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Black-Scholes prices with a plain volatility skew. For trying the screens, nothing else."""
    today = now.astimezone(MARKET_TZ).date()
    friday = today + timedelta(days=(4 - today.weekday()) % 7 or 7)
    dates = [friday + timedelta(days=7 * i) for i in (0, 1, 2, 3, 7, 11, 24)]
    expiry = expiry if expiry in dates else dates[3]
    step = next(s for s in (0.5, 1, 2.5, 5, 10, 25, 50, 100, 250, 500) if spot * 0.02 <= s or s == 500)
    centre, years = round(spot / step) * step, years_to(expiry, now)
    rows = []
    for i in range(-12, 13):
        strike = centre + i * step
        if strike <= 0:
            continue
        vol = 0.35 - 0.25 * math.log(strike / spot) + 0.6 * math.log(strike / spot) ** 2
        for kind in ("call", "put"):
            mid = price(kind, spot, strike, years, max(vol, 0.1))
            half = max(0.01, mid * 0.015)
            rows.append(_row(occ_symbol(symbol, expiry, kind, strike), round(max(0.0, mid - half), 2),
                             round(mid + half, 2), round(mid, 2), vol, spot, now))
    return [d.isoformat() for d in dates], [r for r in rows if r]


def chain(symbol: str, expiry: Optional[str] = None, now: Optional[datetime] = None, width: float = 0.25) -> Dict[str, Any]:
    """Calls and puts of one expiry within `width` of the price, with implied volatility and Greeks."""
    symbol, now = symbol.strip().upper(), now or datetime.now(timezone.utc)
    if not (1 <= len(symbol) <= 6 and symbol.replace(".", "").isalpha()):
        raise OptionsError("Give one stock symbol, letters only")
    try:
        wanted = date.fromisoformat(expiry) if expiry else None
    except ValueError:
        raise OptionsError("expiry must be a date like 2027-01-15") from None
    quote = market_feed.get_quotes([symbol]).get(symbol) or {}
    spot = quote.get("last")
    if not spot:
        raise OptionsError(f"No price for {symbol}")
    errors: List[str] = []
    rows: List[Dict[str, Any]] = []
    dates: List[str] = []
    source = None
    today = now.astimezone(MARKET_TZ).date()
    low, high = spot * (1 - width), spot * (1 + width)
    if quote.get("source") == "demo":
        dates, rows = _demo_chain(symbol, spot, wanted, now)
        source = "demo"
    elif alpaca_configured():
        try:
            near = _alpaca_snapshots(symbol, None, spot * 0.97, spot * 1.03, today + timedelta(days=200))
            dates = sorted({parse_symbol(s)["expiry"].isoformat() for s in near if OCC.match(s)})
            chosen = wanted or _default_expiry(dates, today)
            if chosen:
                for occ, snap in _alpaca_snapshots(symbol, chosen, low, high, None).items():
                    q, trade = snap.get("latestQuote") or {}, snap.get("latestTrade") or {}
                    rows.append(_row(occ, q.get("bp"), q.get("ap"), trade.get("p"), snap.get("impliedVolatility"), spot, now))
            source = "alpaca"
        except Exception as exc:
            errors.append(f"alpaca: {exc}")
    if not any(rows) and source != "demo" and market_feed.yahoo_available():
        try:
            dates, rows = _yahoo_chain(symbol, wanted, spot, low, high, today, now)
            source = "yahoo_finance"
        except Exception as exc:
            errors.append(f"yahoo_finance: {exc}")
    rows = sorted((r for r in rows if r), key=lambda r: (r["strike"], r["kind"]))
    if not rows:
        raise OptionsError(f"No options found for {symbol}" + (f" ({'; '.join(errors)})" if errors else ""))
    shown = rows[0]["expiry"]
    atm = [r["iv"] for r in sorted(rows, key=lambda r: abs(r["strike"] - spot))[:4] if r["iv"]]
    days = max(0.0, years_to(date.fromisoformat(shown), now) * YEAR)
    vol = sum(atm) / len(atm) if atm else None
    return {"symbol": symbol, "spot": spot, "expiry": shown, "expirations": dates, "days": round(days, 2), "source": source,
            "atm_iv": round(vol, 4) if vol else None,
            "expected_move": round(spot * vol * math.sqrt(days / YEAR), 2) if vol else None,
            "contracts": rows, "errors": errors}


def _default_expiry(dates: Sequence[str], today: date) -> Optional[date]:
    """The expiry nearest to a month away: enough time value to matter, liquid enough to trade."""
    days = [date.fromisoformat(d) for d in dates if date.fromisoformat(d) >= today]
    return min(days, key=lambda d: abs((d - today).days - 30)) if days else None


def _yahoo_chain(symbol: str, wanted: Optional[date], spot: float, low: float, high: float, today: date,
                 now: datetime) -> Tuple[List[str], List[Optional[Dict[str, Any]]]]:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    dates = list(ticker.options)
    chosen = wanted or _default_expiry(dates, today)
    if chosen is None:
        return dates, []
    found = ticker.option_chain(chosen.isoformat())
    rows = []
    for table in (found.calls, found.puts):
        for r in table.to_dict("records"):
            if low <= r["strike"] <= high:
                rows.append(_row(r["contractSymbol"], r.get("bid"), r.get("ask"), r.get("lastPrice"), r.get("impliedVolatility"),
                                 spot, now, {"open_interest": _count(r.get("openInterest")), "volume": _count(r.get("volume"))}))
    return dates, rows


def _count(value: Any) -> Optional[int]:
    return int(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


# --- positions ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Leg:
    kind: str                       # call, put or stock
    side: str                       # buy or sell
    qty: int                        # contracts (or hundreds of shares)
    price: float                    # per share
    strike: float = 0.0
    expiry: Optional[date] = None
    iv: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    symbol: Optional[str] = None

    @property
    def signed(self) -> int:
        return self.qty if self.side == "buy" else -self.qty


def make_legs(raw: Sequence[Dict[str, Any]]) -> List[Leg]:
    """Legs from the browser or an agent, checked."""
    if not 1 <= len(raw) <= MAX_LEGS + 1:
        raise OptionsError(f"A position has 1 to {MAX_LEGS} option legs")
    legs = []
    for r in raw:
        kind, side, qty = str(r.get("kind") or "").lower(), str(r.get("side") or "").lower(), r.get("qty", 1)
        if side not in ("buy", "sell"):
            raise OptionsError("Each leg is a buy or a sell")
        if isinstance(qty, bool) or not isinstance(qty, int) or not 1 <= qty <= MAX_CONTRACTS:
            raise OptionsError(f"Each leg needs a whole quantity from 1 to {MAX_CONTRACTS}")

        def number(name: str, least: float = 0.0) -> Optional[float]:
            v = r.get(name)
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < least:
                raise OptionsError(f"{name} must be a number, {least:g} or more")
            return float(v)
        premium = number("price")
        if premium is None:
            raise OptionsError("Each leg needs a price")
        if kind == "stock":
            legs.append(Leg("stock", side, qty, premium))
            continue
        parts = parse_symbol(str(r["symbol"])) if r.get("symbol") else None
        if parts is None:
            try:
                parts = {"kind": kind, "strike": number("strike") or 0.0, "expiry": date.fromisoformat(str(r.get("expiry")))}
            except ValueError:
                raise OptionsError("Each option leg needs an expiry date") from None
        if parts["kind"] not in ("call", "put") or parts["strike"] <= 0:
            raise OptionsError("Each option leg needs a kind (call or put) and a strike")
        legs.append(Leg(parts["kind"], side, qty, premium, parts["strike"], parts["expiry"], number("iv"), number("bid"),
                        number("ask"), str(r["symbol"]).upper() if r.get("symbol") else None))
    return legs


def _value(legs: Sequence[Leg], spot: float, now: datetime, vol: float) -> float:
    """The position's value in dollars at this price and time."""
    total = 0.0
    for leg in legs:
        each = spot if leg.kind == "stock" else price(leg.kind, spot, leg.strike, years_to(leg.expiry, now), leg.iv or vol)
        total += leg.signed * each * MULTIPLIER
    return total


def analyze(legs: Sequence[Leg], spot: float, now: Optional[datetime] = None, vol: Optional[float] = None) -> Dict[str, Any]:
    """Risk and reward of the whole position. Dollars, for the quantities given."""
    now = now or datetime.now(timezone.utc)
    options = [leg for leg in legs if leg.kind != "stock"]
    if not options:
        raise OptionsError("Add at least one option")
    if not (math.isfinite(spot) and spot > 0):
        raise OptionsError("The stock price must be positive")
    if any(leg.expiry < now.astimezone(MARKET_TZ).date() for leg in options):
        raise OptionsError("One of these options has already expired")
    ivs = [(abs(leg.strike - spot), leg.iv) for leg in options if leg.iv]
    vol = vol or (min(ivs)[1] if ivs else 0.4)
    first = min(leg.expiry for leg in options)
    one_expiry = all(leg.expiry == first for leg in options)
    end = datetime.combine(first, clock_time(16, 0), MARKET_TZ).astimezone(timezone.utc)
    cost = sum(leg.signed * leg.price for leg in legs) * MULTIPLIER
    years = years_to(first, now)
    sd = vol * math.sqrt(max(years, 1 / YEAR))

    def pnl(s: float) -> float:
        return _value(legs, s, end, vol) - cost

    strikes = sorted({leg.strike for leg in options})
    if one_expiry:
        # Straight lines between strikes: the extremes are at the strikes, at zero, or run off to infinity.
        corners = [0.0, *strikes]
        slope = sum(leg.signed for leg in legs if leg.kind in ("call", "stock")) * MULTIPLIER
        top = strikes[-1]
    else:
        corners = [spot * math.exp(sd * k / 10) for k in range(-60, 61)] + strikes
        slope = sum(leg.signed for leg in legs if leg.kind == "stock" or (leg.kind == "call")) * MULTIPLIER
        top = max(corners)
        corners.sort()
    values = [pnl(s) for s in corners]
    max_profit = None if slope > 0 else max(values)          # None: no limit
    max_loss = None if slope < 0 else min(values)
    breakevens = []
    points = list(zip(corners, values)) + [(top * 2 + 1000, values[-1] + slope * (top + 1000) if one_expiry else pnl(top * 2 + 1000))]
    for (a, fa), (b, fb) in zip(points, points[1:]):
        if fa * fb < 0:
            breakevens.append(a + (b - a) * fa / (fa - fb))
        elif fb == 0 and b < points[-1][0]:
            breakevens.append(b)
    breakevens = sorted({round(x, 2) for x in breakevens})

    def below(s: float) -> float:
        """Chance the stock ends below s, if it moves as the options market expects."""
        return N.cdf((math.log(s / spot) - (RATE - vol * vol / 2) * years) / (vol * math.sqrt(years))) if s > 0 and years > 0 else float(s > spot)
    edges = [0.0, *breakevens, top * 4 + 1000]
    chance = sum(below(b) - below(a) if b != edges[-1] else 1 - below(a)
                 for a, b in zip(edges, edges[1:]) if pnl((a + b) / 2) > 0)
    total = {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    crossing: Optional[float] = 0.0
    for leg in legs:
        if leg.kind == "stock":
            total["delta"] += leg.signed * MULTIPLIER
            continue
        for k, v in greeks(leg.kind, spot, leg.strike, years_to(leg.expiry, now), leg.iv or vol).items():
            total[k] += leg.signed * MULTIPLIER * v
        crossing = crossing + leg.qty * (leg.ask - leg.bid) / 2 * MULTIPLIER if crossing is not None and leg.ask and leg.bid is not None else None
    lo, hi = max(0.01, min(spot * math.exp(-3 * sd), strikes[0] * 0.95)), max(spot * math.exp(3 * sd), strikes[-1] * 1.05)
    grid = sorted({round(lo + (hi - lo) * i / 80, 4) for i in range(81)} | {s for s in strikes if lo < s < hi})
    warnings = []
    if max_loss is None:
        warnings.append("The loss has no limit: a sharp move up can cost far more than the account.")
    if crossing is not None and crossing > 0 and abs(cost) and crossing / abs(cost) > 0.1:
        warnings.append(f"Wide quotes: getting in at the bid and ask costs about ${crossing:,.0f}, and again to get out.")
    if any(leg.side == "sell" for leg in options):
        warnings.append("Short options can be exercised against you any day, most often just before an ex-dividend date.")
    if years * YEAR < 1:
        warnings.append("Expires within a day: prices move very fast now.")
    if not one_expiry:
        warnings.append("Different expiries: profit and loss are estimates at the first one, at today's volatility.")
    r = lambda v: None if v is None else round(v, 2)
    return {"cost": r(cost), "kind": "debit" if cost > 0 else "credit" if cost < 0 else "even",
            "max_profit": r(max_profit), "max_loss": r(max_loss), "defined_risk": max_loss is not None,
            "breakevens": breakevens, "chance_of_profit": round(min(max(chance, 0.0), 1.0), 4),
            "greeks": {k: round(v, 3) for k, v in total.items()}, "spread_cost": r(crossing), "volatility": round(vol, 4),
            "expiry": first.isoformat(), "days": round(years * YEAR, 2), "spot": spot,
            "curve": [{"price": s, "expiry": r(pnl(s)), "today": r(_value(legs, s, now, vol) - cost)} for s in grid],
            "warnings": warnings}


# --- ready-made strategies --------------------------------------------------------------------------------------


def build(strategy: str, found: Dict[str, Any], qty: int = 1, delta: float = 0.30, width: int = 1) -> List[Dict[str, Any]]:
    """Legs for a named strategy from one chain: short strikes near `delta`, wings `width` strikes out."""
    if strategy not in STRATEGIES:
        raise OptionsError(f"strategy must be one of {', '.join(STRATEGIES)}")
    spot = found["spot"]
    sides = {k: [r for r in found["contracts"] if r["kind"] == k and r["mid"] and r.get("delta") is not None] for k in ("call", "put")}
    if not sides["call"] or not sides["put"]:
        raise OptionsError("This chain has too few priced contracts")

    def atm(kind: str) -> int:
        return min(range(len(sides[kind])), key=lambda i: abs(sides[kind][i]["strike"] - spot))

    def by_delta(kind: str) -> int:
        return min(range(len(sides[kind])), key=lambda i: abs(abs(sides[kind][i]["delta"]) - delta))

    def leg(kind: str, i: int, side: str, n: int = 1) -> Dict[str, Any]:
        if not 0 <= i < len(sides[kind]):
            raise OptionsError("Not enough strikes for this width")
        c = sides[kind][i]
        return {"symbol": c["symbol"], "kind": kind, "strike": c["strike"], "expiry": c["expiry"], "side": side,
                "qty": qty * n, "price": c["mid"], "bid": c["bid"], "ask": c["ask"], "iv": c["iv"]}
    c, p, cd, pd = atm("call"), atm("put"), by_delta("call"), by_delta("put")
    return {
        "long_call": lambda: [leg("call", c, "buy")],
        "long_put": lambda: [leg("put", p, "buy")],
        "call_spread": lambda: [leg("call", c, "buy"), leg("call", c + width, "sell")],
        "put_spread": lambda: [leg("put", p, "buy"), leg("put", p - width, "sell")],
        "call_credit_spread": lambda: [leg("call", cd, "sell"), leg("call", cd + width, "buy")],
        "put_credit_spread": lambda: [leg("put", pd, "sell"), leg("put", pd - width, "buy")],
        "straddle": lambda: [leg("call", c, "buy"), leg("put", p, "buy")],
        "strangle": lambda: [leg("call", cd, "buy"), leg("put", pd, "buy")],
        "iron_condor": lambda: [leg("put", pd - width, "buy"), leg("put", pd, "sell"), leg("call", cd, "sell"),
                                leg("call", cd + width, "buy")],
        "butterfly": lambda: [leg("call", c - width, "buy"), leg("call", c, "sell", 2), leg("call", c + width, "buy")],
    }[strategy]()


# --- paper orders ----------------------------------------------------------------------------------------------------


def order_payload(legs: Sequence[Leg], limit: float) -> Dict[str, Any]:
    """One limit order for the whole position. limit is per share for one unit of it: positive
    is what you pay, negative what you receive, as Alpaca's API defines it for multi-leg orders."""
    if any(leg.kind == "stock" for leg in legs):
        raise OptionsError("Alpaca takes option legs only in one order: place the stock separately")
    if not 1 <= len(legs) <= MAX_LEGS or any(not leg.symbol for leg in legs):
        raise OptionsError(f"An order has 1 to {MAX_LEGS} legs, each with its option symbol")
    if len({parse_symbol(leg.symbol)["underlying"] for leg in legs}) != 1:
        raise OptionsError("All legs must be on the same stock")
    if len({leg.symbol for leg in legs}) != len(legs):
        raise OptionsError("The same contract is in two legs: combine them")
    if not math.isfinite(limit) or limit == 0:
        raise OptionsError("Give a limit price: positive to pay, negative to receive")
    units = math.gcd(*[leg.qty for leg in legs])
    limit = round(limit, 2)
    order_id = f"options-{uuid.uuid4()}"
    if len(legs) == 1:
        if legs[0].side != "buy" or limit < 0:
            raise OptionsError("A single option can only be bought: selling one alone has no protection")
        return {"symbol": legs[0].symbol, "qty": str(units), "side": "buy", "type": "limit", "limit_price": str(limit),
                "time_in_force": "day", "position_intent": "buy_to_open", "client_order_id": order_id}
    return {"order_class": "mleg", "qty": str(units), "type": "limit", "limit_price": str(limit), "time_in_force": "day",
            "legs": [{"symbol": leg.symbol, "ratio_qty": str(leg.qty // units), "side": leg.side,
                      "position_intent": f"{leg.side}_to_open"} for leg in legs], "client_order_id": order_id}


def uncovered(legs: Sequence[Leg]) -> Optional[str]:
    """Why a short leg has no long leg behind it, or None. A long that expires first covers nothing."""
    for kind in ("call", "put"):
        shorts = sorted((leg for leg in legs if leg.kind == kind and leg.side == "sell"), key=lambda leg: leg.expiry, reverse=True)
        longs = [[leg.expiry, leg.qty] for leg in legs if leg.kind == kind and leg.side == "buy"]
        for short in shorts:
            need = short.qty
            for cover in sorted((x for x in longs if x[0] >= short.expiry), key=lambda x: x[0]):
                take = min(need, cover[1])
                cover[1] -= take
                need -= take
            if need:
                return f"{need} short {kind}{'s' if need > 1 else ''} at {short.strike:g} without a long {kind} behind"
    return None


def place(raw_legs: Sequence[Dict[str, Any]], limit: float, max_loss_usd: Optional[float] = None) -> Dict[str, Any]:
    """Send a defined-risk position to the paper account."""
    alpaca.require_mode("paper", who="Options trading")
    legs = make_legs(raw_legs)
    problem = uncovered(legs)
    if problem:
        raise OptionsError(f"Refused: {problem}. Only positions with a known worst case are sent.")
    underlying = parse_symbol(legs[0].symbol or "")["underlying"]
    payload = order_payload(legs, limit)
    spot = alpaca.latest_price(underlying)
    risk = analyze(legs, spot)
    # At this limit, not at the midpoint the screen used.
    units = math.gcd(*[leg.qty for leg in legs])
    shift = risk["cost"] - limit * MULTIPLIER * units
    if risk["max_loss"] is None:
        raise OptionsError("Refused: the loss on this position has no limit")
    worst = risk["max_loss"] + shift
    if worst >= 0:
        raise OptionsError("At this price the position cannot lose, so the price is wrong. Check the sign: "
                           "positive to pay, negative to receive")
    if risk["max_profit"] is not None and risk["max_profit"] + shift <= 0:
        raise OptionsError("At this price the position cannot make money")
    if max_loss_usd is not None and -worst > max_loss_usd:
        raise OptionsError(f"It can lose ${-worst:,.0f}, more than the ${max_loss_usd:,.0f} allowed")
    equity = float(alpaca.account().get("equity") or 0)
    if equity and -worst > equity * 0.05:
        raise OptionsError(f"It can lose ${-worst:,.0f}, more than 5% of the account")
    return {"order": alpaca.submit_order(payload), "max_loss": round(worst, 2), "request": payload}


def main(argv: Optional[List[str]] = None) -> int:
    config.load_env()
    parser = argparse.ArgumentParser(prog="python -m trader.options")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("chain", "build"):
        p = sub.add_parser(name)
        p.add_argument("symbol")
        if name == "build":
            p.add_argument("strategy", choices=STRATEGIES)
            p.add_argument("--delta", type=float, default=0.30)
            p.add_argument("--width", type=int, default=1)
        p.add_argument("--expiry", help="YYYY-MM-DD (default: about a month out)")
    args = parser.parse_args(argv)
    try:
        found = chain(args.symbol, args.expiry)
        if args.command == "chain":
            print(json.dumps(found, indent=2))
        else:
            legs = build(args.strategy, found, delta=args.delta, width=args.width)
            result = analyze(make_legs(legs), found["spot"])
            result.pop("curve")
            print(json.dumps({"legs": legs, **result}, indent=2))
    except OptionsError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
