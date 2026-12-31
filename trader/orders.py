"""
The desk ticket: every stock order type, checked and priced before it is sent.

Types: market, limit, stop, stop_limit, trailing_stop. A buy can carry a take-profit and a
stop-loss (bracket, or one of the two); a sell can be an OCO exit, a target and a stop
where one fill cancels the other.

preview() returns the exact order with what it costs, what it risks, its share of equity
and plain warnings. problems block the order, warnings do not. place() previews again and
sends it only if nothing blocks. The rules in trader.alpaca (live limits, the kill
switch) apply on top, whatever this file says.

Long only: a sell may not exceed the shares held and not already offered for sale.
"""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from trader import alpaca, halt

logger = logging.getLogger("trader.orders")

TYPES = ("market", "limit", "stop", "stop_limit", "trailing_stop")
TIFS = ("day", "gtc", "opg", "cls", "ioc", "fok")
FAR_FROM_MARKET = 0.05
MAX_QTY = 100_000


class OrderError(ValueError):
    """The ticket cannot be sent as written."""


@dataclass(frozen=True)
class Ticket:
    symbol: str
    side: str
    qty: int
    type: str = "market"
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    trail_percent: Optional[float] = None
    trail_price: Optional[float] = None
    take_profit: Optional[float] = None
    stop_loss: Optional[float] = None
    time_in_force: str = "day"
    extended_hours: bool = False

    @property
    def is_buy(self) -> bool:
        return self.side == "buy"


def normalize(raw: Dict[str, Any]) -> Ticket:
    """Check types and ranges. Prices are rounded to what the exchange accepts."""
    symbol = str(raw.get("symbol") or "").strip().upper()
    if not (1 <= len(symbol) <= 10 and symbol.replace(".", "").isalpha()):
        raise OrderError("Give one stock symbol, letters only")
    side, kind = str(raw.get("side") or "").lower(), str(raw.get("type") or "market").lower()
    tif = str(raw.get("time_in_force") or "day").lower()
    if side not in ("buy", "sell"):
        raise OrderError("side must be buy or sell")
    if kind not in TYPES:
        raise OrderError(f"type must be one of {', '.join(TYPES)}")
    if tif not in TIFS:
        raise OrderError(f"time_in_force must be one of {', '.join(TIFS)}")
    qty = raw.get("qty")
    if isinstance(qty, bool) or not isinstance(qty, (int, float)) or qty != qty or int(qty) != qty or not 1 <= qty <= MAX_QTY:
        raise OrderError(f"qty must be a whole number of shares from 1 to {MAX_QTY:,}")
    prices: Dict[str, Optional[float]] = {}
    for name in ("limit_price", "stop_price", "trail_percent", "trail_price", "take_profit", "stop_loss"):
        value = raw.get(name)
        if value in (None, ""):
            prices[name] = None
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise OrderError(f"{name} must be a positive number")
        prices[name] = float(value) if name == "trail_percent" else alpaca._price(float(value))
    return Ticket(symbol, side, int(qty), kind, time_in_force=tif, extended_hours=bool(raw.get("extended_hours")), **prices)


def _shape_problems(t: Ticket) -> List[str]:
    """What the exchange or Alpaca would refuse, whatever the price."""
    out = []
    needs = {"market": (), "limit": ("limit_price",), "stop": ("stop_price",), "stop_limit": ("limit_price", "stop_price"),
             "trailing_stop": ()}[t.type]
    oco = not t.is_buy and t.take_profit and t.stop_loss
    for name in ("limit_price", "stop_price"):
        if name in needs and getattr(t, name) is None:
            out.append(f"A {t.type.replace('_', '-')} order needs a {name.replace('_', ' ')}")
        if name not in needs and getattr(t, name) is not None:
            out.append(f"A {t.type.replace('_', '-')} order takes no {name.replace('_', ' ')}")
    trails = sum(v is not None for v in (t.trail_percent, t.trail_price))
    if t.type == "trailing_stop" and trails != 1:
        out.append("A trailing stop needs a trail in percent or in dollars, one of them")
    if t.type != "trailing_stop" and trails:
        out.append("Only a trailing stop takes a trail")
    if t.trail_percent and t.trail_percent > 50:
        out.append("The trail must be 50% or less")
    if t.type in ("stop", "stop_limit", "trailing_stop") and t.time_in_force not in ("day", "gtc"):
        out.append("Stops can be day or GTC orders only")
    if t.time_in_force in ("opg", "cls") and t.type not in ("market", "limit"):
        out.append("Auction orders must be market or limit orders")
    if t.extended_hours and (t.type != "limit" or t.time_in_force not in ("day", "gtc") or t.take_profit or t.stop_loss):
        out.append("Outside regular hours only plain limit orders (day or GTC) are accepted")
    if t.take_profit or t.stop_loss:
        if t.time_in_force not in ("day", "gtc"):
            out.append("Orders with a target or stop attached must be day or GTC")
        if t.is_buy and t.type not in ("market", "limit"):
            out.append("A target or stop can be attached to a market or limit buy")
        if not t.is_buy and not oco:
            out.append("An exit needs both a target and a stop; for one of them use a limit or a stop order")
        if oco and t.type != "market":
            out.append("An OCO exit takes its prices from the target and the stop; leave the type on market")
    return out


def payload(t: Ticket) -> Dict[str, Any]:
    """The order as Alpaca's POST /v2/orders expects it."""
    body: Dict[str, Any] = {"symbol": t.symbol, "qty": str(t.qty), "side": t.side, "type": t.type,
                            "time_in_force": t.time_in_force, "client_order_id": f"desk-{uuid.uuid4()}"}
    if not t.is_buy and t.take_profit and t.stop_loss:
        return {**body, "type": "limit", "order_class": "oco", "take_profit": {"limit_price": str(t.take_profit)},
                "stop_loss": {"stop_price": str(t.stop_loss)}}
    for name in ("limit_price", "stop_price", "trail_percent", "trail_price"):
        if getattr(t, name) is not None:
            body[name] = str(getattr(t, name))
    if t.take_profit:
        body["take_profit"] = {"limit_price": str(t.take_profit)}
    if t.stop_loss:
        body["stop_loss"] = {"stop_price": str(t.stop_loss)}
    if t.take_profit or t.stop_loss:
        body["order_class"] = "bracket" if t.take_profit and t.stop_loss else "oto"
    if t.extended_hours:
        body["extended_hours"] = True
    return body


def assess(t: Ticket, *, last: Optional[float], held: float = 0.0, offered: float = 0.0, equity: Optional[float] = None,
           cash: Optional[float] = None, mode: str = "paper", market_open: Optional[bool] = None,
           quote: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Everything preview() says, from facts already fetched. Pure, so it is easy to test."""
    problems, warnings = _shape_problems(t), []
    if not last:
        # A missing price must not keep anyone in a position.
        (problems if t.is_buy else warnings).append(f"No current price for {t.symbol}")
        last = None
    # The price it most likely fills at, and the worst price it can cost.
    entry = {"limit": t.limit_price, "stop": t.stop_price, "stop_limit": t.limit_price}.get(t.type) or last
    if t.is_buy and t.type == "limit" and last and t.limit_price and t.limit_price > last:
        entry = last
    worst = max(x for x in (entry, t.limit_price, t.stop_price if t.type == "stop" else None, 0.0) if x is not None)
    notional = worst * t.qty if worst else None
    if last:
        if t.is_buy:
            if t.type in ("stop", "stop_limit") and t.stop_price and t.stop_price <= last:
                problems.append(f"A buy stop must be above the price ({last:g}); it would trigger at once")
            if t.type == "limit" and t.limit_price and t.limit_price > last * (1 + FAR_FROM_MARKET):
                warnings.append(f"The limit is {t.limit_price / last - 1:.0%} above the market: it fills at once, up to that price")
        else:
            if t.type in ("stop", "stop_limit") and t.stop_price and t.stop_price >= last:
                problems.append(f"A sell stop must be below the price ({last:g}); it would trigger at once")
            if t.type == "limit" and t.limit_price and t.limit_price < last * (1 - FAR_FROM_MARKET):
                warnings.append(f"The limit is {1 - t.limit_price / last:.0%} below the market: it can fill that low")
            if t.take_profit and t.stop_loss and not t.stop_loss < last < t.take_profit:
                problems.append(f"The stop must be below the price ({last:g}) and the target above it")
    if t.is_buy and entry:
        if t.stop_loss and t.stop_loss >= min(entry, last or entry) - 0.01 + 1e-9:
            problems.append("The stop-loss must be at least a cent below the entry and the market")
        if t.take_profit and t.take_profit <= entry:
            problems.append("The take-profit must be above the entry")
    risk = (entry - t.stop_loss) * t.qty if t.is_buy and entry and t.stop_loss else None
    reward = (t.take_profit - entry) * t.qty if t.is_buy and entry and t.take_profit else None
    if not t.is_buy:
        free = max(0.0, held - offered)
        if t.qty > held + 1e-9:
            problems.append(f"You hold {held:g} {t.symbol}. Selling {t.qty} would open a short position")
        elif t.qty > free + 1e-9:
            problems.append(f"{offered:g} of your {held:g} {t.symbol} are already in open sell orders; cancel those first")
    if t.is_buy:
        halted = halt.status()
        if halted["halted"]:
            problems.append(f"Trading is halted: {halted['reason']}")
        if cash is not None and notional and notional > cash:
            warnings.append(f"Costs ${notional:,.0f} but only ${max(cash, 0):,.0f} is cash: the rest would be borrowed (margin)")
        if equity and notional and notional > equity * 0.25:
            warnings.append(f"That is {notional / equity:.0%} of your account in one stock")
        if equity and risk and risk > equity * 0.02:
            warnings.append(f"The stop loses {risk / equity:.1%} of your account; 1% or less is the usual rule")
        if not t.stop_loss:
            warnings.append("No stop-loss: nothing limits the loss if it falls")
    spread = None
    if quote and quote.get("bid") and quote.get("ask") and quote["ask"] >= quote["bid"] > 0:
        spread = (quote["ask"] / quote["bid"] - 1) * 1e4
        if t.type == "market" and spread > 20:
            warnings.append(f"The spread is {spread:.0f} bps: a market order pays it. A limit order would not")
    if market_open is False and not t.extended_hours and t.time_in_force not in ("opg",):
        warnings.append("The market is closed: this waits for the next open")
    if mode == "live":
        if t.is_buy and t.time_in_force not in ("day", "ioc", "fok"):
            problems.append("Real-money buys must be day orders, so the daily limits cover them")
        if t.is_buy and t.type == "trailing_stop":
            problems.append("Real-money trailing buys are not allowed: their cost is not known")
        limit = alpaca.LiveLimits.from_env().max_order_usd
        if t.is_buy and notional and notional > limit:
            problems.append(f"Costs ${notional:,.2f}, above ALPACA_LIVE_MAX_ORDER_USD ${limit:,.2f}")
    return {
        "ticket": {k: v for k, v in t.__dict__.items() if v is not None}, "mode": mode, "last": last,
        "entry": entry, "notional": round(notional, 2) if notional else None,
        "equity_pct": round(notional / equity * 100, 2) if equity and notional else None,
        "risk": round(risk, 2) if risk is not None else None,
        "risk_pct": round(risk / equity * 100, 2) if equity and risk else None,
        "reward": round(reward, 2) if reward is not None else None,
        "reward_risk": round(reward / risk, 2) if risk and reward and risk > 0 else None,
        "spread_bps": round(spread, 1) if spread is not None else None, "held": held,
        "problems": problems, "warnings": warnings, "ok": not problems,
    }


def _offered(symbol: str) -> float:
    """Shares of the symbol already tied up in open sell orders."""
    total = 0.0
    for o in alpaca.orders(limit=500, status="open", nested=True):
        if o.get("symbol") != symbol:
            continue
        # The two halves of an OCO exit share the same shares, so count the parent only.
        sells = [o] if o.get("side") == "sell" else (o.get("legs") or [])[:1] if float(o.get("filled_qty") or 0) else []
        total += sum(float(x.get("qty") or 0) - float(x.get("filled_qty") or 0) for x in sells if x.get("side") == "sell")
    return total


def preview(raw: Dict[str, Any], quote: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Price the ticket against the account as it is now. Sends nothing."""
    t = normalize(raw)
    mode = alpaca.account_mode()
    account = alpaca.account()
    held = max(0.0, alpaca._held_qty(t.symbol))
    try:
        last: Optional[float] = alpaca.latest_price(t.symbol)
    except Exception as exc:
        logger.warning("No price for %s: %s", t.symbol, exc)
        last = None
    return assess(
        t, last=last, held=held, offered=_offered(t.symbol) if not t.is_buy and held else 0.0,
        equity=float(account.get("equity") or 0) or None, cash=float(account["cash"]) if account.get("cash") else None,
        mode=mode, market_open=bool(alpaca.market_clock().get("is_open")), quote=quote)


def place(raw: Dict[str, Any], quote: Optional[Dict[str, Any]] = None, client_order_id: Optional[str] = None) -> Dict[str, Any]:
    """Check once more and send. Raises OrderError with every reason if anything blocks it."""
    checked = preview(raw, quote)
    if checked["problems"]:
        raise OrderError("; ".join(checked["problems"]))
    body = payload(normalize(raw))
    if client_order_id:
        body["client_order_id"] = client_order_id
    order = alpaca.submit_order(body)
    return {"order": order, "preview": checked}
