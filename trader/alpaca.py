"""
Small Alpaca REST client for the news bot, the desk autopilot and the desk:
market clock, latest price, account views and order entry.

Paper is the default. Real money is opt-in and needs both
    ALPACA_TRADING_BASE_URL=https://api.alpaca.markets
    ALPACA_LIVE_TRADING=true
Any other host, or the live host without the flag, makes every account and
order function raise (fail closed).

On the live account every buy is checked here, whichever agent sends it,
against ALPACA_LIVE_MAX_ORDER_USD, ALPACA_LIVE_MAX_ORDERS_PER_DAY and
ALPACA_LIVE_MAX_DAILY_LOSS_USD. The daily count holds across processes: each
buy reserves its place in data/live_orders.db before it is sent. Sells are never
blocked, so positions can always be exited. Orders those limits cannot measure (options,
anything that may fill on a later day) are refused on the live account.

While trading is halted (trader.halt) every order that opens or adds to a position is
refused, on paper too. close_all_positions() is paper only: on a live account the agents
close only what they opened (flatten_owned), never your own holdings.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests

from trader import config, halt
from trader.config import secret
from trader.news_sources import alpaca_data_url, alpaca_headers

PAPER_HOST = "paper-api.alpaca.markets"
LIVE_HOST = "api.alpaca.markets"
DEFAULT_TRADING_URL = f"https://{PAPER_HOST}"
LIVE_TRADING_URL = f"https://{LIVE_HOST}"
MARKET_TZ = ZoneInfo("America/New_York")
# Statuses in which an order can no longer fill today.
FINISHED_ORDER_STATUSES = ("filled", "canceled", "expired", "rejected", "replaced", "done_for_day", "calculated")
DEFAULT_DATA_FEED = "iex"
TIMEOUT_SECONDS = 10
OPTION_SYMBOL = re.compile(r"[A-Z.]{1,6}\d{6}[CP]\d{8}")
CLIENT_ORDER_ID_NAMESPACE = uuid.UUID("5b0f3a3e-2f6c-4a4e-9a51-6f1f3e2b7c10")


class AccountError(RuntimeError):
    """The trading host is not a usable Alpaca account (unknown host, or live without opt-in)."""


# Older name, kept for callers that catch it.
NotPaperError = AccountError


class LiveLimitError(RuntimeError):
    """A live buy was refused by the ALPACA_LIVE_* limits."""


class AlpacaAPIError(requests.HTTPError):
    """An Alpaca error response, with the reason Alpaca gave instead of only the HTTP status."""


class FlattenError(RuntimeError):
    """Some positions could not be closed; callers retry."""


def trading_base_url() -> str:
    base = (secret("ALPACA_TRADING_BASE_URL") or DEFAULT_TRADING_URL).rstrip("/")
    if base.endswith("/v2"):
        base = base[: -len("/v2")]
    return base


def live_opt_in() -> bool:
    return (secret("ALPACA_LIVE_TRADING") or "").strip().lower() == "true"


def account_mode() -> str:
    """'paper' or 'live' (real money). Raises AccountError for anything else."""
    parsed = urlparse(trading_base_url())
    if parsed.scheme == "https" and parsed.hostname == PAPER_HOST and not parsed.port:
        return "paper"
    if parsed.scheme == "https" and parsed.hostname == LIVE_HOST and not parsed.port:
        if live_opt_in():
            return "live"
        raise AccountError(
            f"Refusing to trade: ALPACA_TRADING_BASE_URL is the LIVE (real money) host but "
            f"ALPACA_LIVE_TRADING is not true. Set it to true to trade real money, or use {DEFAULT_TRADING_URL}.")
    raise AccountError(
        f"Refusing to trade: ALPACA_TRADING_BASE_URL is {trading_base_url()!r}; "
        f"use {DEFAULT_TRADING_URL} (paper) or {LIVE_TRADING_URL} (live, with ALPACA_LIVE_TRADING=true).")


def _mode_or_none() -> Optional[str]:
    try:
        return account_mode()
    except AccountError:
        return None


def is_paper() -> bool:
    return _mode_or_none() == "paper"


def is_live() -> bool:
    return _mode_or_none() == "live"


def require_mode(expected: str, who: str = "This agent") -> None:
    """Fail closed unless the configured account is the one the caller was set up for."""
    mode = account_mode()
    if mode != expected:
        raise AccountError(f"{who} is set to trade {expected.upper()} but the Alpaca account is "
                           f"{mode.upper()} (ALPACA_TRADING_BASE_URL / ALPACA_LIVE_TRADING).")


def _require_account() -> None:
    account_mode()  # any usable account; order entry adds the live limits


# --- real-money limits ---------------------------------------------------------------


def _env_float(name: str, default: float) -> float:
    # Delegates so one validator rejects non-finite limits everywhere
    # (trader.config.env_float); a NaN limit silently stops being enforced.
    return config.env_float(name, default)


@dataclass(frozen=True)
class LiveLimits:
    max_order_usd: float = 500.0
    max_orders_per_day: int = 3
    max_daily_loss_usd: float = 200.0

    @classmethod
    def from_env(cls) -> "LiveLimits":
        return cls(
            max_order_usd=_env_float("ALPACA_LIVE_MAX_ORDER_USD", 500.0),
            max_orders_per_day=int(_env_float("ALPACA_LIVE_MAX_ORDERS_PER_DAY", 3)),
            max_daily_loss_usd=_env_float("ALPACA_LIVE_MAX_DAILY_LOSS_USD", 200.0),
        )


def market_day_start(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    local = now.astimezone(MARKET_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    return local.isoformat()


def max_live_qty(price: float, limits: Optional[LiveLimits] = None) -> int:
    """Whole shares that fit under ALPACA_LIVE_MAX_ORDER_USD at this price."""
    limits = limits or LiveLimits.from_env()
    return math.floor(limits.max_order_usd / price) if price > 0 else 0


def check_live_buy(payload: Dict[str, Any], limits: Optional[LiveLimits] = None,
                   now: Optional[datetime] = None, reserved: Iterable[str] = ()) -> None:
    """Raise LiveLimitError if this live buy breaks a limit. Sells always pass.

    reserved: client_order_ids of today's live buys sent from this machine. One that
    Alpaca does not list (yet) still counts against the daily limit."""
    if str(payload.get("side", "")).lower() != "buy":
        return
    limits = limits or LiveLimits.from_env()
    symbol, qty = str(payload["symbol"]).upper(), float(payload["qty"])
    # A limit or stop above the market can fill there, so size on the highest price.
    price = max([latest_price(symbol)] + [float(payload[k]) for k in ("limit_price", "stop_price") if payload.get(k)])
    if not math.isfinite(price * qty) or price * qty <= 0:
        raise LiveLimitError(f"LIVE buy of {symbol} refused: its size cannot be worked out")
    notional = qty * price
    if notional > limits.max_order_usd + 1e-6:
        raise LiveLimitError(f"LIVE buy {qty:g} {symbol} ~${notional:,.2f} exceeds ALPACA_LIVE_MAX_ORDER_USD "
                             f"${limits.max_order_usd:,.2f}")
    acct = account()
    day_pl = float(acct.get("equity") or 0) - float(acct.get("last_equity") or 0)
    if day_pl <= -limits.max_daily_loss_usd:
        raise LiveLimitError(f"LIVE buys stopped for today: day P&L ${day_pl:,.2f} hit ALPACA_LIVE_MAX_DAILY_LOSS_USD "
                             f"-${limits.max_daily_loss_usd:,.2f}")
    todays = orders(limit=500, status="all", after=market_day_start(now))
    # A canceled buy counts if part of it filled: that was real money.
    buys = [o for o in todays if o.get("side") == "buy" and (
        o.get("status") not in ("rejected", "canceled") or float(o.get("filled_qty") or 0) > 0)]
    unlisted = set(reserved) - {o.get("client_order_id") for o in todays}
    used = len(buys) + len(unlisted)
    if used >= limits.max_orders_per_day:
        raise LiveLimitError(f"LIVE daily buy limit reached ({used}/{limits.max_orders_per_day}, "
                             f"ALPACA_LIVE_MAX_ORDERS_PER_DAY)"
                             + (f"; {len(unlisted)} sent but not listed by Alpaca" if unlisted else ""))


RESERVATIONS = """CREATE TABLE IF NOT EXISTS live_buys (
    client_order_id TEXT PRIMARY KEY, day TEXT NOT NULL, ts TEXT NOT NULL)"""
RESERVATION_WAIT_SECONDS = 60  # another agent may be holding the lock while Alpaca answers


def _reservations() -> sqlite3.Connection:
    path = config.journal_path().with_name("live_orders.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=RESERVATION_WAIT_SECONDS)
    conn.execute(RESERVATIONS)
    return conn


def _reserve_live_buy(payload: Dict[str, Any]) -> bool:
    """Check the live limits and take one of today's buys, as one step across processes.

    The news bot, the autopilot and the desk ticket run in different processes; without a
    shared record each could see the last free place and use it. Returns False if this
    client_order_id was already reserved. Raises LiveLimitError, also if the record
    cannot be used: no reservation, no order."""
    now = datetime.now(timezone.utc)
    day = market_day_start(now)[:10]
    try:
        with closing(_reservations()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM live_buys WHERE day != ?", (day,))
            reserved = {row[0] for row in conn.execute("SELECT client_order_id FROM live_buys")}
            check_live_buy(payload, now=now, reserved=reserved)
            conn.execute("INSERT OR IGNORE INTO live_buys VALUES (?, ?, ?)",
                         (payload["client_order_id"], day, now.isoformat(timespec="seconds")))
            return payload["client_order_id"] not in reserved
    except (sqlite3.Error, OSError) as exc:
        if isinstance(exc, requests.RequestException):
            raise  # Alpaca could not be asked, which is an OSError too
        raise LiveLimitError(f"LIVE buy refused: the daily buy record is unavailable ({exc})") from exc


def _release_live_buy(client_order_id: str) -> None:
    try:
        with closing(_reservations()) as conn, conn:
            conn.execute("DELETE FROM live_buys WHERE client_order_id = ?", (client_order_id,))
    except (sqlite3.Error, OSError):
        pass  # it stays reserved: one buy fewer today


def _definitely_refused(exc: Exception) -> bool:
    """Alpaca answered that it did not take the order. After a timeout or a 5xx it may have."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status is not None and 400 <= status < 500 and status != 408


def may_have_arrived(exc: Exception) -> bool:
    """Sending an order failed without a clear no: it can be at Alpaca all the same."""
    return isinstance(exc, requests.RequestException) and not _definitely_refused(exc)


def _request(method: str, url: str, **kwargs: Any) -> Any:
    resp = requests.request(method, url, headers=alpaca_headers(), timeout=TIMEOUT_SECONDS, **kwargs)
    try:
        resp.raise_for_status()
    except requests.HTTPError as exc:
        raise AlpacaAPIError(_error_message(resp), response=resp) from exc
    return resp.json() if resp.content else None


def _error_message(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        body = None
    reason = (body.get("message") if isinstance(body, dict) else None) or resp.reason or "no reason given"
    code = body.get("code") if isinstance(body, dict) else None
    # Alpaca support asks for the request id.
    request_id = resp.headers.get("X-Request-ID")
    return (f"Alpaca HTTP {resp.status_code}: {reason}" + (f" (code {code})" if code else "")
            + (f" [request {request_id}]" if request_id else ""))


def market_clock() -> Dict[str, Any]:
    """Alpaca's market clock: {is_open, next_open, next_close, timestamp}. Raises on failure.

    Gated like every other function that sends credentials to the trading host:
    _request attaches APCA-API-KEY-ID and APCA-API-SECRET-KEY, so without this
    check a mistyped or pasted ALPACA_TRADING_BASE_URL would ship the live
    trading keys to an arbitrary host (over plain HTTP, if that is what it says).
    Callers all fail closed on the raise: the news bot and the desk autopilot
    report "market clock unavailable" and place no order, trader.autopilot falls
    back to its weekday heuristic, and the desk reports the account as
    unavailable.
    """
    _require_account()
    return _request("GET", trading_base_url() + "/v2/clock")


def latest_price(symbol: str) -> float:
    feed = secret("ALPACA_DATA_FEED") or DEFAULT_DATA_FEED
    data = _request("GET", alpaca_data_url(f"/v2/stocks/{symbol}/trades/latest"), params={"feed": feed})
    return float(data["trade"]["p"])


def _price(value: float) -> float:
    # Alpaca rejects sub-penny prices at or above $1 and more than 4 decimals below.
    return round(value, 2 if value >= 1 else 4)


def client_order_id(key: Optional[str] = None) -> str:
    """newsbot-<uuid>. With a key (news id and symbol) the id is deterministic, so a
    re-delivered headline cannot open a second order: Alpaca rejects duplicate ids."""
    value = uuid.uuid5(CLIENT_ORDER_ID_NAMESPACE, key) if key else uuid.uuid4()
    return f"newsbot-{value}"


def bracket_order_payload(
    symbol: str,
    qty: int,
    entry_price: float,
    take_profit_pct: float,
    stop_loss_pct: float,
    key: Optional[str] = None,
) -> Dict[str, Any]:
    """Market buy with a take-profit limit and a stop-loss, both relative to entry_price."""
    if qty < 1 or int(qty) != qty:
        raise ValueError("bracket orders need a whole number of shares, at least 1")
    if entry_price <= 0 or take_profit_pct <= 0 or stop_loss_pct <= 0:
        raise ValueError("entry price, take-profit and stop-loss must be positive")
    return {
        "symbol": symbol.upper(),
        "qty": str(int(qty)),
        "side": "buy",
        "type": "market",
        "time_in_force": "day",
        "order_class": "bracket",
        "take_profit": {"limit_price": str(_price(entry_price * (1 + take_profit_pct / 100)))},
        "stop_loss": {"stop_price": str(_price(entry_price * (1 - stop_loss_pct / 100)))},
        "client_order_id": client_order_id(key),
    }


def opens_risk(payload: Dict[str, Any]) -> bool:
    """Whether the order opens or adds to a position. Unclear counts as yes."""
    legs = payload.get("legs")
    if legs or payload.get("order_class") == "mleg":
        return not legs or any(not str(leg.get("position_intent") or "").endswith("_to_close") for leg in legs)
    if payload.get("position_intent"):
        return not str(payload["position_intent"]).endswith("_to_close")
    return str(payload.get("side", "")).lower() != "sell"


def _refuse_unmeasured_live(payload: Dict[str, Any]) -> None:
    """The live limits count stock buys by dollars and by day. Refuse what they cannot see."""
    symbol = str(payload.get("symbol") or "")
    if payload.get("legs") or payload.get("order_class") == "mleg" or OPTION_SYMBOL.fullmatch(symbol):
        raise LiveLimitError("Options orders are paper only: the ALPACA_LIVE_* limits do not cover them")
    if str(payload.get("side", "")).lower() == "buy":
        if payload.get("time_in_force") not in (None, "day", "ioc", "fok"):
            raise LiveLimitError("LIVE buys must be day orders: one that fills on a later day would escape "
                                 "the daily limits")
        if payload.get("type") == "trailing_stop" or payload.get("order_class") == "oco":
            raise LiveLimitError("This buy has no known price, so ALPACA_LIVE_MAX_ORDER_USD cannot be checked")
        if not payload.get("qty"):
            raise LiveLimitError("LIVE buys need a number of shares")


def submit_order(payload: Dict[str, Any]) -> Dict[str, Any]:
    if opens_risk(payload):
        halt.check()
    live = account_mode() == "live"
    if live:
        _refuse_unmeasured_live(payload)
    if not live or str(payload.get("side", "")).lower() != "buy":
        return _request("POST", trading_base_url() + "/v2/orders", json=payload)
    payload = {**payload, "client_order_id": payload.get("client_order_id") or f"order-{uuid.uuid4()}"}
    new = _reserve_live_buy(payload)
    try:
        return _request("POST", trading_base_url() + "/v2/orders", json=payload)
    except requests.RequestException as exc:
        if new and _definitely_refused(exc):
            _release_live_buy(payload["client_order_id"])
        raise


def close_all_positions() -> List[Dict[str, Any]]:
    """Paper only: cancel open orders (including bracket legs) and close every position.

    Alpaca answers 207 with one result per position; raises FlattenError if any was refused."""
    if account_mode() != "paper":
        raise AccountError("close_all_positions is paper only; on a live account agents close "
                           "only the positions they opened (flatten_owned)")
    results = _request("DELETE", trading_base_url() + "/v2/positions", params={"cancel_orders": "true"}) or []
    failed = [r for r in results if int(r.get("status") or 200) >= 400]
    if failed:
        raise FlattenError(f"{len(failed)} of {len(results)} positions not closed: " + "; ".join(
            f"{r.get('symbol')}: {(r.get('body') or {}).get('message') or r.get('status')}" for r in failed))
    return results


# --- positions an agent opened today (live-safe exits) ----------------------------------


def _is_working(order: Dict[str, Any]) -> bool:
    """Whether the order may still fill. A cancel is only a request: an order can sit in
    pending_cancel and fill anyway, so anything not known to be finished counts."""
    return order.get("status") not in FINISHED_ORDER_STATUSES


def _agent_orders(prefix: str, now: Optional[datetime] = None) -> Dict[str, List[Dict[str, Any]]]:
    """Today's orders whose client_order_id starts with prefix, by symbol, with their legs."""
    found: Dict[str, List[Dict[str, Any]]] = {}
    for o in orders(limit=500, status="all", after=market_day_start(now), nested=True):
        if str(o.get("client_order_id") or "").startswith(prefix):
            found.setdefault(o["symbol"], []).append(o)
    return found


def _tally(agent_orders: List[Dict[str, Any]]) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"qty": 0.0, "open_order_ids": []}
    for o in agent_orders:
        entry["qty"] += (1 if o.get("side") == "buy" else -1) * float(o.get("filled_qty") or 0)
        entry["qty"] -= sum(float(leg.get("filled_qty") or 0) for leg in o.get("legs") or [])
        entry["open_order_ids"] += [x["id"] for x in [o, *(o.get("legs") or [])] if _is_working(x)]
    return entry


def owned_positions(prefix: str, now: Optional[datetime] = None) -> Dict[str, Dict[str, Any]]:
    """Shares still held from today's orders whose client_order_id starts with prefix
    ("newsbot-", "autopilot-"), with all their open orders: exits, and entries that may
    still fill. Your own holdings of the same symbol are not counted."""
    owned = {symbol: _tally(found) for symbol, found in _agent_orders(prefix, now).items()}
    return {sym: e for sym, e in owned.items() if e["qty"] > 1e-9 or e["open_order_ids"]}


def owned_qty(prefix: str, symbol: str) -> float:
    return max(0.0, owned_positions(prefix).get(symbol.upper(), {}).get("qty", 0.0))


def _held_qty(symbol: str) -> float:
    """Shares of the symbol in the whole account (0 when none, negative when short)."""
    return next((float(p.get("qty") or 0) for p in positions() if p.get("symbol") == symbol), 0.0)


def _close_order_id(prefix: str, symbol: str, agent_orders: List[Dict[str, Any]]) -> str:
    """The same id for the same state of the agent's orders, a new one once that changes.

    Alpaca accepts an id once. So a retry after a lost answer, or a second process closing
    at the same time (the cron backup), cannot sell the same shares again."""
    state = sorted((o["id"], str(o.get("filled_qty") or 0)) for parent in agent_orders
                   for o in [parent, *(parent.get("legs") or [])])
    return f"{prefix}flat-{uuid.uuid5(CLIENT_ORDER_ID_NAMESPACE, f'{symbol}:{state}')}"[:48]


def close_owned(prefix: str, symbol: str, wait_seconds: float = 5.0) -> Optional[Dict[str, Any]]:
    """Cancel the agent's open orders in a symbol, then sell what it still holds at market.

    Sells only once every one of those orders has finished, on the quantity left after
    their last fills, and never more than the account holds. Returns the closing order, or
    None if there was nothing left to sell. Raises FlattenError if it could not finish in
    time; calling it again is safe."""
    symbol = symbol.upper()
    flat_prefix = f"{prefix}flat-"
    deadline = time.monotonic() + wait_seconds
    canceled: set = set()
    sent_id = problem = None
    last_look = False  # after the deadline, one more read: did the last request go through?
    while True:
        try:
            mine = _agent_orders(prefix).get(symbol, [])
            closing = [o for o in mine if str(o["client_order_id"]).startswith(flat_prefix)]
            sent = next((o for o in closing if o["client_order_id"] == sent_id), None)
            if sent and (_is_working(sent) or sent.get("status") == "filled"):
                return sent  # the answer was lost, but the order arrived
            working = [x for o in mine if o not in closing
                       for x in [o, *(o.get("legs") or [])] if _is_working(x)]
            for order in working:
                if order["id"] not in canceled:
                    try:
                        cancel_order(order["id"])
                        canceled.add(order["id"])
                    except requests.RequestException:
                        pass  # it may just have filled: the next read shows
            if working:
                problem = f"{len(working)} open orders not canceled yet"
            else:
                pending = next((o for o in closing if _is_working(o)), None)
                if pending:
                    return pending  # already being sold
                qty = math.floor(min(_tally(mine)["qty"], _held_qty(symbol)) + 1e-9)
                if qty < 1:
                    return None
                payload = market_order_payload(symbol, "sell", qty)
                sent_id = payload["client_order_id"] = _close_order_id(prefix, symbol, mine)
                return submit_order(payload)
        except requests.RequestException as exc:
            problem = str(exc)
        if last_look:
            raise FlattenError(f"{symbol}: {problem}" + (
                " (its stop or target may already be canceled: check the position)" if canceled else ""))
        last_look = time.monotonic() > deadline
        if not last_look:
            time.sleep(0.5)


def flatten_owned(prefix: str, wait_seconds: float = 5.0) -> List[Dict[str, Any]]:
    """close_owned for every symbol the agent holds or has open orders in today.

    One refused symbol does not stop the others; FlattenError is raised at the end."""
    results, failed = [], []
    for symbol in owned_positions(prefix):
        try:
            order = close_owned(prefix, symbol, wait_seconds)
            if order is not None:
                results.append(order)
        except FlattenError as exc:
            failed.append(str(exc))
    if failed:
        raise FlattenError(f"{len(failed)} positions not closed: " + "; ".join(failed))
    return results


def positions() -> List[Dict[str, Any]]:
    _require_account()
    return _request("GET", trading_base_url() + "/v2/positions") or []



# --- account views for the desk -------------------------------------------------


def account() -> Dict[str, Any]:
    _require_account()
    return _request("GET", trading_base_url() + "/v2/account")


def orders(limit: int = 25, status: str = "all", after: Optional[str] = None,
           nested: bool = False) -> List[Dict[str, Any]]:
    _require_account()
    params: Dict[str, Any] = {"status": status, "limit": max(1, min(int(limit), 500)), "direction": "desc"}
    if after:
        params["after"] = after
    if nested:
        params["nested"] = "true"
    return _request("GET", trading_base_url() + "/v2/orders", params=params) or []


# --- the desk's manual ticket -------------------------------------------------


def cancel_order(order_id: str) -> None:
    _require_account()
    _request("DELETE", trading_base_url() + f"/v2/orders/{order_id}")


def market_order_payload(symbol: str, side: str, qty: int) -> Dict[str, Any]:
    """Plain day market order for the desk's manual paper ticket."""
    side = side.lower()
    if side not in ("buy", "sell"):
        raise ValueError("side must be buy or sell")
    if qty < 1 or int(qty) != qty:
        raise ValueError("orders need a whole number of shares, at least 1")
    return {
        "symbol": symbol.upper(),
        "qty": str(int(qty)),
        "side": side,
        "type": "market",
        "time_in_force": "day",
        "client_order_id": f"desk-{uuid.uuid4()}",
    }
