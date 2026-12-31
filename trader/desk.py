"""
Live trading desk: charts, scanner, backtester, options, alerts, results, a copilot and an
order ticket in the browser, and a window onto the agents.

    python -m trader.desk            # http://127.0.0.1:8000/desk

What it shows, live over /ws/desk:
  * quotes and chart bars (trader.market_feed: Alpaca, optional Yahoo, or DESK_DEMO_MODE)
  * the agents' activity from the journal: every news bot signal with Jev's numbers
    and latency, its orders and end-of-day flatten, Claude's decisions and the order
    guard's reviews, plus manual desk orders
  * the Alpaca account (paper, or live when opted in): equity, positions, orders, clock
  * the news bot's status: mode, universe, today's trades against the cap, latency

ANALYZE runs the multi-strategy analysis (technical + Jev sentiment + dividend) with
sizing, stop/target and risk. JUDGE runs Jev on a symbol's recent headlines with the
news bot's own rules. The AUTOPILOT panel starts and stops the desk autopilot
(trader.autotrader: signals, record to a local portfolio, Alpaca paper orders, or
live orders on an opted-in live account, which must be confirmed by typing LIVE),
and the NEWS BOT tab pauses or resumes the news bot's trading. Local paper
portfolios (trader.portfolios) can be created, viewed and traded from the desk.
The ticket previews and sends every order type (trader.orders), or records a fill in a
local portfolio; manual orders are journaled as desk orders. When the configured
Alpaca account is LIVE (trader.alpaca), each ticket order must be confirmed
by typing LIVE, and the ALPACA_LIVE_* limits apply to buys.

The other workspaces and the copilot are in trader.workbench. The copilot can only file
proposals; nothing it suggests is sent until you approve it here.

The desk starts the news bot (DESK_START_NEWSBOT, on by default) and restarts it if it
stops, and can pause its trading. Its rules live in .env. Demo mode uses a journal of its
own, so simulated trades never mix with real results.

Access: binds to 127.0.0.1 by default. Without DESK_TOKEN it answers only its own
page on this machine: other websites open in your browser are refused (see
DeskAccess). Set DESK_TOKEN to require a token (needed if you bind to another
interface with DESK_HOST, or open the desk under another host name).
"""

from __future__ import annotations

import asyncio
import dataclasses
import hmac
import json
import logging
import os
import platform
import statistics
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

from trader import (alpaca, analysis, autotrader, config, day_end, halt, jev_news, logs, market_feed, newsbot, options,
                    orders, price_stream, tools, workbench)
from trader.journal import Journal
from trader.news_sources import alpaca_configured, get_news_articles
from trader.portfolios import PortfolioError, Portfolios
from trader.supervisor import NewsbotProcess

logger = logging.getLogger("trader.desk")
activity = logging.getLogger("trader.activity")

STATIC_DIR = config.PROJECT_ROOT / "static"
DEFAULT_WATCHLIST = "SPY,QQQ,AAPL,MSFT,NVDA,TSLA,AMZN,META,GOOGL,AMD"
MAX_WATCH = 40
HISTORY_EVENTS = 200
JUDGE_MAX_ARTICLES = 10
JUDGE_MAX_AGE_HOURS = 24
JOURNAL_POLL_SECONDS = 2.0
NEWSBOT_STATUS_SECONDS = 15.0
MAX_QUOTE_AGE_SECONDS = 15.0
DESK_ORDER_EVENT = "desk_order"
DESK_CANCEL_EVENT = "desk_cancel"
GUARD_EVENTS = {"review", "order_allowed", "order_blocked", "order_submitted"}


# --- settings -------------------------------------------------------------------


def desk_token() -> Optional[str]:
    return config.secret("DESK_TOKEN")


def token_ok(token: Optional[str]) -> bool:
    expected = desk_token()
    return expected is None or (token is not None and hmac.compare_digest(token, expected))


LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def browser_refusal(path: str, headers: Headers) -> "Optional[Tuple[int, str]]":
    """(status, reason) if a request to a desk without a token must be refused, else None.

    Binding to 127.0.0.1 keeps other machines out, not other websites: a page open in
    this machine's browser can send requests here too. Three things give it away:
      * Host: a site that re-points its own name at 127.0.0.1 (DNS rebinding) still
        sends that name.
      * Origin: set by the browser on every WebSocket and every cross-origin POST.
      * Sec-Fetch-Site: covers cross-site GETs, which carry no Origin.
    Pages cannot forge any of them. Tools like curl send none but Host, and still work.
    """
    host = headers.get("host", "")
    try:
        name = urlsplit(f"//{host}").hostname
    except ValueError:
        name = None
    if name not in LOCAL_HOSTS:
        return 400, ("Without DESK_TOKEN the desk only answers on localhost or 127.0.0.1. "
                     "Open it there, or set DESK_TOKEN to use another address")
    origin = headers.get("origin")
    if origin is not None and origin.lower().partition("://")[2] != host.lower():
        return 403, "Refused: this request came from another website"
    if path.startswith(("/api/", "/ws/")) and headers.get("sec-fetch-site") in ("cross-site", "same-site"):
        return 403, "Refused: this request came from another website"
    return None


class DeskAccess:
    """ASGI middleware: refuses other websites when there is no DESK_TOKEN, and never lets
    a page put the desk in a frame. With a token these checks are not needed, since another
    site cannot know it, and they would break desks behind a reverse proxy.

    Browsers must also ask before they reuse a saved file. Otherwise, after an update, they
    show the new page with old styles and scripts, and buttons such as HALT do nothing."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        refusal = browser_refusal(scope["path"], Headers(scope=scope)) if desk_token() is None else None
        if refusal and scope["type"] == "websocket":
            return await send({"type": "websocket.close", "code": 4403, "reason": refusal[1]})
        if refusal:
            return await JSONResponse({"detail": refusal[1]}, status_code=refusal[0])(scope, receive, send)

        async def send_with_headers(message: Any) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers["X-Frame-Options"] = "DENY"
                headers["Content-Security-Policy"] = "frame-ancestors 'none'"
                headers.setdefault("Cache-Control", "no-cache")
            await send(message)

        await self.app(scope, receive, send_with_headers)


def default_watchlist() -> List[str]:
    raw = os.getenv("DESK_WATCHLIST") or os.getenv("TRADER_WATCHLIST") or DEFAULT_WATCHLIST
    return clean_symbols(raw.split(","))


def clean_symbols(symbols: Any) -> List[str]:
    cleaned: List[str] = []
    for symbol in symbols or []:
        symbol = str(symbol).strip().upper()
        if symbol and len(symbol) <= 10 and symbol.replace(".", "").isalpha() and symbol not in cleaned:
            cleaned.append(symbol)
    return cleaned[:MAX_WATCH]


def _seconds(name: str, default: float, lowest: float) -> float:
    """A polling interval. A value that cannot be used must not stop the polling."""
    try:
        return max(lowest, config.env_float(name, default))
    except ValueError:
        return default


def quote_interval_seconds() -> float:
    default = 1.0 if market_feed.demo_mode_enabled() else 2.0 if alpaca_configured() else 10.0
    return _seconds("DESK_QUOTE_INTERVAL", default, 1.0)


def account_interval_seconds() -> float:
    return _seconds("DESK_ACCOUNT_INTERVAL", 10.0, 3.0)


_settings_problem: Optional[str] = None


def bot_settings() -> Optional[newsbot.Settings]:
    global _settings_problem
    try:
        settings, problem = newsbot.load_settings(), None
    except ValueError as exc:
        settings, problem = None, str(exc)
    if problem and problem != _settings_problem:    # asked every few seconds, so said once
        logger.warning(f"News bot settings invalid: {problem}")
    _settings_problem = problem
    return settings


def _jsonable(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def desk_config() -> Dict[str, Any]:
    settings = bot_settings()
    return {
        "demo_mode": market_feed.demo_mode_enabled(),
        "alpaca_configured": alpaca_configured(),
        "paper": alpaca.is_paper(),
        # "paper", "live" (real money) or None when ALPACA_TRADING_BASE_URL is unusable.
        "account_mode": alpaca._mode_or_none(),
        "live_limits": dataclasses.asdict(alpaca.LiveLimits.from_env()) if alpaca.is_live() else None,
        "jev_configured": jev_news.is_configured(),
        "auth_required": desk_token() is not None,
        "watchlist": default_watchlist(),
        "timeframes": list(market_feed.TIMEFRAMES),
        "default_timeframe": market_feed.DEFAULT_TIMEFRAME,
        "quote_interval_seconds": quote_interval_seconds(),
        "newsbot": _jsonable(dataclasses.asdict(settings)) if settings else None,
        "agents": _jsonable(dataclasses.asdict(agent_settings())),
    }


# --- agents the desk starts on its own ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class AgentSettings:
    """What `python -m trader.desk` starts by itself, so the agents run without you."""
    start_newsbot: bool = True
    autopilot_mode: str = "signals"          # off, or an autotrader mode
    autopilot_symbols: Tuple[str, ...] = (autotrader.AUTO,)
    autopilot_interval_seconds: int = 300
    autopilot_portfolio: str = "default"


def agent_settings() -> AgentSettings:
    mode = (os.getenv("DESK_AUTOPILOT_MODE") or "signals").strip().lower()
    if mode not in ("off",) + autotrader.MODES:
        logger.error(f"DESK_AUTOPILOT_MODE={mode!r} is not off/{'/'.join(autotrader.MODES)}; autopilot stays off")
        mode = "off"
    symbols = tuple(s.strip().upper() for s in (os.getenv("DESK_AUTOPILOT_SYMBOLS") or "auto").split(",")
                    if s.strip())
    try:
        interval = int(os.getenv("DESK_AUTOPILOT_INTERVAL_SECONDS") or 300)
    except ValueError:
        interval = 300
    return AgentSettings(
        start_newsbot=(os.getenv("DESK_START_NEWSBOT") or "true").strip().lower() == "true",
        autopilot_mode=mode,
        autopilot_symbols=symbols or (autotrader.AUTO,),
        autopilot_interval_seconds=interval,
        autopilot_portfolio=(os.getenv("DESK_AUTOPILOT_PORTFOLIO") or "default").strip(),
    )


def newsbot_start_blocker() -> Optional[str]:
    """Why the desk cannot start the news bot, or None."""
    if market_feed.demo_mode_enabled():
        return "demo mode (DESK_DEMO_MODE=true) has no real news stream"
    if not alpaca_configured():
        return "ALPACA_API_KEY / ALPACA_SECRET_KEY are not set"
    if not jev_news.is_configured():
        return "TYPESAFE_API_KEY is not set (Jev judges every headline)"
    return None


# --- journal rows -> desk events ------------------------------------------------


def _payload(row: Any) -> Dict[str, Any]:
    try:
        return json.loads(row["payload"]) if row["payload"] else {}
    except (TypeError, ValueError):
        return {}


def _exits(settings: Optional[newsbot.Settings], price: Optional[float]) -> Dict[str, Optional[float]]:
    if not settings or not price:
        return {"stop": None, "target": None}
    return {"stop": round(price * (1 - settings.stop_loss_pct / 100), 2),
            "target": round(price * (1 + settings.take_profit_pct / 100), 2)}


def signal_from_record(symbol: str, record: Dict[str, Any], timestamp: str, source: str,
                       settings: Optional[newsbot.Settings]) -> Dict[str, Any]:
    """The signal panel's view of one judged headline."""
    action = record.get("signal") or record.get("action") or "none"
    price = record.get("price")
    headline = {k: record.get(k) for k in (
        "headline", "published_at", "url", "relevance", "materiality", "p_bullish", "p_bearish",
        "event_type", "reason", "blocked")}
    headline["action"] = action
    return {
        "symbol": symbol,
        "timestamp": timestamp,
        "source": source,
        "call": {"buy": "BUY", "bearish": "BEARISH"}.get(action, "NONE"),
        "probability": record.get("probability"),
        "reason": record.get("blocked") or record.get("reason") or "",
        "headline": record.get("headline"),
        "price": price,
        **(_exits(settings, price) if action == "buy" else {"stop": None, "target": None}),
        "execution": record.get("execution"),
        "order_id": record.get("order_id"),
        "jev_ms": record.get("jev_ms"),
        "headlines": [headline],
    }


def journal_event(row: Any, settings: Optional[newsbot.Settings] = None) -> Optional[Dict[str, Any]]:
    kind, symbol = row["kind"], row["symbol"]
    payload = _payload(row)
    event: Dict[str, Any] = {"id": f"e{row['id']}", "timestamp": row["ts"], "symbol": symbol,
                             "level": "info", "data": payload}
    if kind in (newsbot.SIGNAL_EVENT, newsbot.ORDER_EVENT):
        action = payload.get("signal", "none")
        prob = payload.get("probability")
        head = (payload.get("headline") or "")[:110]
        timing = f" · Jev {payload['jev_ms']}ms" if payload.get("jev_ms") is not None else ""
        if payload.get("no_answer"):
            event.update(type="order_failed", level="error", message=(
                f"BOT BUY {payload.get('qty')} @ {payload.get('price')}: no answer from Alpaca, it may have gone through. "
                f"Check the order list · {payload['no_answer']}"))
        elif kind == newsbot.ORDER_EVENT:
            event.update(type="order_submitted", level="success", message=(
                f"BOT BUY {payload.get('qty')} @ {payload.get('price')} bracket"
                f" · p={prob:.2f}{timing} · {head}" if prob is not None else f"BOT BUY {head}"))
        elif payload.get("jev_failed"):
            event.update(type="news_skip", level="warning",
                         message=f"NOT JUDGED: Jev did not answer (the reason is in logs/newsbot.log) · {head}")
        elif action == "none":
            event.update(type="news_skip", level="debug", message=f"{payload.get('reason', '')}{timing} · {head}")
        else:
            blocked = payload.get("blocked")
            event.update(type="news_signal", level="warning" if blocked else "info", message=(
                f"{action.upper()} p={prob:.2f}{timing}" if prob is not None else action.upper())
                + (f" · {blocked}" if blocked else "") + f" · {head}")
        event["data"] = {"record": payload,
                         "signal": signal_from_record(symbol, payload, row["ts"], "newsbot", settings)}
        return event
    if kind == newsbot.FLATTEN_EVENT:
        event.update(type="flatten", level="system", message=f"Flatten: {row['detail']}")
        return event
    if kind == day_end.EVENT:
        event.update(type="flatten", level="system", message=f"DESK {row['detail']}")
        return event
    if kind == autotrader.FLATTEN_EVENT:
        event.update(type="flatten", level="system", message=f"AUTO {row['detail']}")
        return event
    if kind == autotrader.ORDER_EVENT:
        lost = payload.get("status") == "unknown"
        event.update(type="order_failed" if lost else "order_submitted", level="error" if lost else "success",
                     message=f"AUTO {row['detail']}")
        return event
    if kind == DESK_ORDER_EVENT:
        ok = payload.get("submitted")
        event.update(type="order_submitted" if ok else "order_failed", level="success" if ok else "error",
                     message=f"MANUAL {(row['side'] or '').upper()} {row['quantity'] or ''} · {row['detail']}")
        return event
    if kind in (workbench.ALERT_EVENT, workbench.HALT_EVENT, workbench.PROPOSAL_EVENT):
        style = {workbench.ALERT_EVENT: ("alert", "warning"), workbench.HALT_EVENT: ("halt", "warning"),
                 workbench.PROPOSAL_EVENT: ("order_submitted", "success")}[kind]
        event.update(type=style[0], level=style[1], message=f"{kind.upper()} {row['detail']}")
        return event
    if kind == DESK_CANCEL_EVENT:
        event.update(type="order_cancelled", level="system", message=f"MANUAL cancel · {row['detail']}")
        return event
    if kind in GUARD_EVENTS:
        event.update(type="guard", level="error" if kind == "order_blocked" else "info",
                     message=f"Guard {kind.replace('_', ' ')} · {(row['side'] or '').upper()} "
                             f"{row['detail'] or ''}".strip())
        return event
    return None


def decision_event(row: Any) -> Dict[str, Any]:
    thesis = row["thesis"] or ""
    prefixes = {"[newsbot]": "BOT", autotrader.THESIS_PREFIX: "AUTO", tools.THESIS_PREFIX: "COPILOT"}
    prefix = next((p for p in prefixes if thesis.startswith(p)), "")
    source = prefixes.get(prefix, "CLAUDE")
    conf = f" conf {row['confidence']:.2f}" if row["confidence"] is not None else ""
    return {
        "id": f"d{row['id']}", "type": "decision", "timestamp": row["ts"], "symbol": row["symbol"],
        "level": "info",
        "message": f"{source} {row['action'].upper()} @ {row['price']}{conf} · "
                   f"{thesis[len(prefix):].strip()[:110]}",
        "data": {k: row[k] for k in row.keys()},
    }


def is_autopilot_row(row: Any) -> bool:
    """An event or decision the autopilot journaled; it also streams each one live."""
    if "kind" in row.keys():
        return row["kind"] in (autotrader.ORDER_EVENT, autotrader.FLATTEN_EVENT)
    return (row["thesis"] or "").startswith(autotrader.THESIS_PREFIX)


def recent_events(journal: Journal, limit: int = HISTORY_EVENTS,
                  live: Iterable[Dict[str, Any]] = ()) -> List[Dict[str, Any]]:
    """Journal history, newest first. Autopilot rows since the oldest of the live events
    are left out: those are already among them."""
    settings = bot_settings()
    since = min((datetime.fromisoformat(e["timestamp"]) for e in live), default=None)

    def streamed(row: Any) -> bool:
        return since is not None and is_autopilot_row(row) and datetime.fromisoformat(row["ts"]) >= since

    events = [e for e in (journal_event(r, settings) for r in journal.events(limit) if not streamed(r)) if e]
    events += [decision_event(r) for r in journal.decisions(limit) if not streamed(r)]
    events.sort(key=lambda e: e["timestamp"], reverse=True)
    return events[:limit]


# --- news bot status --------------------------------------------------------------


def newsbot_status(journal: Journal) -> Dict[str, Any]:
    settings = bot_settings()
    rows = [r for r in journal.events(300)
            if r["kind"] in (newsbot.SIGNAL_EVENT, newsbot.ORDER_EVENT, newsbot.FLATTEN_EVENT)]
    jev_ms = [p["jev_ms"] for p in (_payload(r) for r in rows[:100]) if isinstance(p.get("jev_ms"), (int, float))]
    return {
        "settings": _jsonable(dataclasses.asdict(settings)) if settings else None,
        "execution": settings.execution if settings else None,
        "universe": ("auto" if settings.auto_symbols else sorted(settings.symbols) or "all") if settings else None,
        "orders_today": journal.count_events_today(newsbot.ORDER_EVENT),
        "signals_today": journal.count_events_today(newsbot.SIGNAL_EVENT),
        "max_trades_per_day": settings.max_trades_per_day if settings else None,
        "last_activity": rows[0]["ts"] if rows else None,
        "last_detail": rows[0]["detail"] if rows else None,
        "median_jev_ms": round(statistics.median(jev_ms)) if jev_ms else None,
        "max_jev_ms": max(jev_ms) if jev_ms else None,
        "paused": newsbot.is_paused(),
    }


# --- JUDGE: Jev on recent headlines, with the bot's rules --------------------------


def judge_symbol(symbol: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Judge a symbol's recent headlines with the news bot's rules.

    `now` is injectable so the headline-age rule can be tested against a fixed
    clock, as trader.newsbot.decide and trader.dividends.dividend_signal already allow.
    """
    if not jev_news.is_configured():
        raise HTTPException(400, "TYPESAFE_API_KEY is not set: Jev is needed to judge headlines.")
    settings = bot_settings() or newsbot.Settings()
    relaxed = dataclasses.replace(settings, max_headline_age_seconds=JUDGE_MAX_AGE_HOURS * 3600)
    now = now or datetime.now(timezone.utc)
    articles = [a for a in get_news_articles(symbol) if a.get("title")][:JUDGE_MAX_ARTICLES]
    headlines = []
    for article in articles:
        judgment = jev_news.judge_headline(symbol, article)
        signal = newsbot.decide(symbol, article, judgment, relaxed, now)
        headlines.append({
            "headline": article.get("title"), "published_at": article.get("publishedAt"),
            "url": article.get("url"), "action": signal.action, "reason": signal.reason,
            "probability": signal.probability,
            **{k: (judgment or {}).get(k) for k in (
                "relevance", "materiality", "p_bullish", "p_bearish", "event_type")},
        })
    buys = sorted((h for h in headlines if h["action"] == "buy"), key=lambda h: -(h["probability"] or 0))
    bears = sorted((h for h in headlines if h["action"] == "bearish"), key=lambda h: -(h["probability"] or 0))
    best = (buys or bears or [None])[0]
    quote = market_feed.get_quotes([symbol]).get(symbol) or {}
    price = quote.get("last")
    call = {"buy": "BUY", "bearish": "BEARISH"}.get(best["action"], "NONE") if best else "NONE"
    return {
        "symbol": symbol,
        "timestamp": now.isoformat(timespec="seconds"),
        "source": "judge",
        "call": call,
        "probability": best["probability"] if best else None,
        "reason": best["reason"] if best else (
            "no headlines in the last 24h" if not headlines else "no headline passes the bot's rules"),
        "headline": best["headline"] if best else None,
        "price": price,
        **(_exits(settings, price) if call == "BUY" else {"stop": None, "target": None}),
        "execution": settings.execution,
        "note": (f"Headlines up to {JUDGE_MAX_AGE_HOURS}h old are judged here; the bot only acts on "
                 f"headlines under {settings.max_headline_age_seconds}s old."),
        "headlines": headlines,
    }


# --- Alpaca account ------------------------------------------------------------


def _f(value: Any) -> Optional[float]:
    try:
        return None if value is None else float(value)
    except (TypeError, ValueError):
        return None


def _origin(client_order_id: Any) -> str:
    cid = str(client_order_id or "")
    for prefix, origin in (("newsbot-", "bot"), ("autopilot-", "autopilot"), ("desk-", "desk"), ("copilot-", "copilot"),
                           ("options-", "options")):
        if cid.startswith(prefix):
            return origin
    return "other"


def _named(order: Dict[str, Any]) -> Dict[str, Any]:
    """symbol and side for the blotter. Alpaca leaves both empty on a multi-leg options order."""
    if order.get("order_class") != "mleg" or order.get("symbol"):
        return {"symbol": order.get("symbol"), "side": order.get("side")}
    legs = [options.OCC.match(str(leg.get("symbol") or "")) for leg in order.get("legs") or []]
    return {"symbol": next((m[1] for m in legs if m), "OPTIONS"), "side": "spread"}


def account_snapshot() -> Dict[str, Any]:
    if market_feed.demo_mode_enabled():
        return {"connected": False, "message": "Demo mode"}
    if not alpaca_configured():
        return {"connected": False, "message": "Alpaca keys not configured"}
    mode = alpaca._mode_or_none()
    if mode is None:
        return {"connected": False, "message": "ALPACA_TRADING_BASE_URL is not a usable Alpaca account"}
    try:
        acct, positions, orders, clock = alpaca.account(), alpaca.positions(), alpaca.orders(25), alpaca.market_clock()
    except Exception as exc:
        return {"connected": False, "message": f"Alpaca unavailable: {exc}"}
    equity, last_equity = _f(acct.get("equity")), _f(acct.get("last_equity"))
    return {
        "connected": True,
        "mode": mode,
        "account": {
            "status": acct.get("status"),
            "equity": equity,
            "last_equity": last_equity,
            "day_pl": (equity - last_equity) if equity is not None and last_equity else None,
            "day_pl_pct": ((equity - last_equity) / last_equity * 100) if equity is not None and last_equity else None,
            "cash": _f(acct.get("cash")),
            "buying_power": _f(acct.get("buying_power")),
        },
        "positions": [{
            "symbol": p.get("symbol"), "qty": _f(p.get("qty")), "side": p.get("side"),
            "avg_entry_price": _f(p.get("avg_entry_price")), "current_price": _f(p.get("current_price")),
            "market_value": _f(p.get("market_value")), "unrealized_pl": _f(p.get("unrealized_pl")),
            "unrealized_plpc": (_f(p.get("unrealized_plpc")) or 0) * 100,
        } for p in positions],
        "orders": [{
            "id": o.get("id"), "client_order_id": o.get("client_order_id"), **_named(o),
            "qty": _f(o.get("qty")), "filled_qty": _f(o.get("filled_qty")),
            "filled_avg_price": _f(o.get("filled_avg_price")), "limit_price": _f(o.get("limit_price")),
            "stop_price": _f(o.get("stop_price")),
            "type": o.get("type"), "order_class": o.get("order_class"), "status": o.get("status"),
            "submitted_at": o.get("submitted_at"),
            "origin": _origin(o.get("client_order_id")),
        } for o in orders],
        "clock": clock,
    }


# --- live hub ------------------------------------------------------------------------


LOG_LEVELS = {"error": logging.ERROR, "warning": logging.WARNING, "success": logging.INFO, "system": logging.INFO}


def log_event(event: Dict[str, Any]) -> None:
    """Orders, refusals, warnings and errors go to the log too; the screen forgets them."""
    level = LOG_LEVELS.get(str(event.get("level")))
    if level:
        text = " ".join(str(event.get("message") or "").split())    # headlines come from outside: one line each
        activity.log(level, "%s%s", f"{event['symbol']}: " if event.get("symbol") else "", text)


class DeskClient:
    def __init__(self, websocket: WebSocket) -> None:
        self.websocket = websocket
        self.symbols: Set[str] = set()
        self._lock = asyncio.Lock()

    async def send(self, message: Dict[str, Any]) -> bool:
        try:
            async with self._lock:
                await self.websocket.send_text(json.dumps(message, default=str))
            return True
        except Exception:
            return False


class Hub:
    def __init__(self, journal: Journal) -> None:
        self.journal = journal
        self.clients: Set[DeskClient] = set()
        self.last_quotes: Dict[str, Dict[str, Any]] = {}
        self.quoted_at: Dict[str, float] = {}
        self.last_account: Optional[Dict[str, Any]] = None
        self.last_event_id = 0
        self.last_decision_id = 0
        self.tasks: List[asyncio.Task] = []
        self.live_events: deque = deque(maxlen=HISTORY_EVENTS)
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        # Set when the desk runs the news bot itself (DESK_START_NEWSBOT).
        self.newsbot_process: Optional[NewsbotProcess] = None

    def remember(self, quotes: Dict[str, Dict[str, Any]], priced: Optional[Iterable[str]] = None) -> None:
        """priced: the symbols whose last price is new, if not all of them."""
        self.last_quotes.update(quotes)
        self.quoted_at.update(dict.fromkeys(quotes if priced is None else priced, time.monotonic()))

    def quotes_for(self, symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        """Quotes at most a few polls old. A symbol nobody watches any more keeps its last quote
        in memory, and an order or a valuation must not use that."""
        oldest = time.monotonic() - max(MAX_QUOTE_AGE_SECONDS, 3 * quote_interval_seconds())
        stale = [s for s in symbols if self.quoted_at.get(s, float("-inf")) < oldest]
        if stale:
            self.remember(market_feed.get_quotes(stale))
        return {s: self.last_quotes[s] for s in symbols if self.quoted_at.get(s, float("-inf")) >= oldest}

    def newsbot_snapshot(self) -> Dict[str, Any]:
        status = newsbot_status(self.journal)
        status["process"] = self.newsbot_process.status() if self.newsbot_process else None
        return status

    def publish(self, event: Dict[str, Any]) -> None:
        """Broadcast a live (non-journal) event; safe to call from worker threads."""
        self.live_events.appendleft(event)
        log_event(event)
        self.send_threadsafe({"type": "event", "data": event})

    def system_event(self, message: str, level: str = "system") -> None:
        now = datetime.now(timezone.utc)
        self.publish({"id": f"sys{now.timestamp()}", "type": "system", "level": level, "symbol": None,
                      "timestamp": now.isoformat(timespec="seconds"), "message": message, "data": {}})

    def send_threadsafe(self, message: Dict[str, Any]) -> None:
        if self.loop is None or not self.loop.is_running():
            return
        try:
            if asyncio.get_running_loop() is self.loop:
                self.loop.create_task(self.broadcast(message))
                return
        except RuntimeError:
            pass
        asyncio.run_coroutine_threadsafe(self.broadcast(message), self.loop)

    def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        events, decisions = self.journal.events(1), self.journal.decisions(1)
        self.last_event_id = events[0]["id"] if events else 0
        self.last_decision_id = decisions[0]["id"] if decisions else 0
        for loop in (self._quote_loop, self._account_loop, self._journal_loop, self._newsbot_loop):
            self.tasks.append(asyncio.create_task(loop()))
        stream = self.make_price_stream()
        if stream:
            self.tasks.append(asyncio.create_task(stream.run()))

    async def stop(self) -> None:
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()

    async def broadcast(self, message: Dict[str, Any]) -> None:
        dead = [c for c in list(self.clients) if not await c.send(message)]
        for client in dead:
            self.clients.discard(client)

    def watched(self) -> List[str]:
        return sorted(set().union(*(c.symbols for c in self.clients))) if self.clients else []

    async def poll_journal(self) -> int:
        settings = bot_settings()
        rows = await run_in_threadpool(self.journal.events_after, self.last_event_id)
        decisions = await run_in_threadpool(self.journal.decisions_after, self.last_decision_id)
        sent = 0
        for row in rows:
            self.last_event_id = row["id"]
            if is_autopilot_row(row):
                continue  # already streamed live by the autopilot
            event = journal_event(row, settings)
            if event:
                log_event(event)
                await self.broadcast({"type": "event", "data": event})
                sent += 1
        for row in decisions:
            self.last_decision_id = row["id"]
            if is_autopilot_row(row):
                continue  # the autopilot streamed its decision live
            await self.broadcast({"type": "event", "data": decision_event(row)})
            sent += 1
        return sent

    async def _journal_loop(self) -> None:
        while True:
            try:
                if await self.poll_journal():
                    await self.broadcast({"type": "newsbot",
                                          "data": await run_in_threadpool(self.newsbot_snapshot)})
            except Exception:
                logger.exception("Journal poll failed")
            await asyncio.sleep(JOURNAL_POLL_SECONDS)

    async def _newsbot_loop(self) -> None:
        while True:
            await asyncio.sleep(NEWSBOT_STATUS_SECONDS)
            if self.clients:
                try:
                    await self.broadcast({"type": "newsbot",
                                          "data": await run_in_threadpool(self.newsbot_snapshot)})
                except Exception:
                    logger.exception("News bot status failed")

    async def share_quotes(self, quotes: Dict[str, Dict[str, Any]], priced: Optional[Iterable[str]] = None) -> None:
        self.remember(quotes, priced)
        for client in list(self.clients):
            mine = {s: q for s, q in quotes.items() if s in client.symbols}
            if mine and not await client.send({"type": "quotes", "data": mine}):
                self.clients.discard(client)

    def make_price_stream(self) -> Optional[price_stream.PriceStream]:
        """Moves prices between two polls (DESK_STREAM_SYMBOLS). The polls go on either way."""
        try:
            limit = price_stream.max_symbols()
        except ValueError as exc:
            logger.error(f"{exc}: prices are polled, not streamed")
            return None
        if not limit or market_feed.demo_mode_enabled() or not alpaca_configured():
            return None

        def known(symbol: str) -> Optional[Dict[str, Any]]:
            quote = self.last_quotes.get(symbol)
            return quote if quote and quote.get("source") == "alpaca" else None
        return price_stream.PriceStream(self.watched, known, self.share_quotes, self.system_event, limit)

    async def _quote_loop(self) -> None:
        while True:
            symbols = self.watched()
            if symbols:
                try:
                    quotes = await run_in_threadpool(market_feed.get_quotes, symbols)
                    await self.share_quotes(quotes)
                except Exception:
                    logger.exception("Quote poll failed")
            await asyncio.sleep(quote_interval_seconds())

    async def _account_loop(self) -> None:
        while True:
            if self.clients:
                try:
                    self.last_account = await run_in_threadpool(account_snapshot)
                    await self.broadcast({"type": "account", "data": self.last_account})
                except Exception:
                    logger.exception("Account poll failed")
            await asyncio.sleep(account_interval_seconds())


# --- app ---------------------------------------------------------------------------------


class OrderRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=10)
    side: str = Field(pattern="^(buy|sell|BUY|SELL)$")
    qty: int = Field(ge=1, le=100000)
    # "alpaca" (the configured Alpaca account) or the name of a local portfolio
    destination: str = Field(default="alpaca", min_length=1, max_length=40)
    # Must be true for an order to the LIVE (real money) Alpaca account.
    confirm_live: bool = False
    # The rest of the ticket, for Alpaca only (trader.orders).
    type: str = Field(default="market", max_length=20)
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    trail_percent: Optional[float] = None
    trail_price: Optional[float] = None
    take_profit: Optional[float] = None
    stop_loss: Optional[float] = None
    time_in_force: str = Field(default="day", max_length=4)
    extended_hours: bool = False

    def ticket(self) -> Dict[str, Any]:
        return self.model_dump(exclude={"destination", "confirm_live"}, exclude_none=True)


class PortfolioRequest(BaseModel):
    name: str = Field(min_length=1, max_length=40)
    cash: float = Field(gt=0, le=1e9)


class AutopilotRequest(BaseModel):
    symbols: List[str] = Field(min_length=1, max_length=40)
    interval_seconds: int = Field(ge=autotrader.MIN_INTERVAL, le=autotrader.MAX_INTERVAL)
    mode: str = Field(pattern="^(signals|record|paper|live)$")
    portfolio: str = Field(default="default", max_length=40)
    # Must be true to start the autopilot in live (real money) mode.
    confirm_live: bool = False


class PauseRequest(BaseModel):
    paused: bool


class ProcessRequest(BaseModel):
    run: bool


def create_app(journal: Optional[Journal] = None, background: bool = True,
               start_agents: Optional[bool] = None,
               newsbot_process: Optional[NewsbotProcess] = None) -> FastAPI:
    """start_agents (default: same as background) starts the news bot and the
    autopilot per AgentSettings when the server starts."""
    journal = journal or Journal(config.desk_journal_path())
    hub = Hub(journal)
    portfolios = Portfolios(journal.path)
    portfolios.ensure_default()
    bench = workbench.Workbench(hub, journal, portfolios)

    def pilot_universe() -> List[str]:
        # Demo mode has no screeners: AUTO uses the watchlist so the autopilot still has work.
        if market_feed.demo_mode_enabled():
            return default_watchlist()
        return autotrader.load_universe()

    pilot = autotrader.AutoTrader(journal, portfolios, publish=hub.publish, universe=pilot_universe)

    def process_changed(status: Dict[str, Any]) -> None:
        hub.send_threadsafe({"type": "newsbot_process", "data": status})
        if status.get("error"):
            hub.system_event(f"News bot stopped: {status['error']}", level="error")

    proc = newsbot_process or NewsbotProcess(on_change=process_changed)
    hub.newsbot_process = proc

    def newsbot_flatten_minutes() -> int:
        settings = bot_settings()
        return settings.flatten_minutes if settings else newsbot.Settings.flatten_minutes

    closing = day_end.DayEnd([
        day_end.Agent("news bot", newsbot.ORDER_PREFIX, newsbot_flatten_minutes, lambda: proc.running),
        day_end.Agent("autopilot", autotrader.ORDER_PREFIX, lambda: autotrader.Limits.from_env().flatten_minutes,
                      lambda: pilot.running),
    ], journal, lambda message: hub.system_event(message, level="error"))

    async def launch_agents() -> None:
        settings = agent_settings()
        if settings.start_newsbot:
            blocker = newsbot_start_blocker()
            if blocker:
                hub.system_event(f"News bot not started: {blocker}", level="warning")
            else:
                started = await run_in_threadpool(proc.start)
                if started["running"]:  # a failed launch reports itself and is retried
                    hub.system_event("News bot started by the desk (DESK_START_NEWSBOT); "
                                     "it restarts itself if it stops")
        if settings.autopilot_mode != "off":
            run = autotrader.RunConfig(list(settings.autopilot_symbols), settings.autopilot_interval_seconds,
                                       settings.autopilot_mode, settings.autopilot_portfolio)
            try:
                status = await pilot.start(run)
            except Exception as exc:
                hub.system_event(f"Autopilot not started ({settings.autopilot_mode}): {exc}", level="error")
            else:
                if settings.autopilot_mode == "live":
                    hub.system_event("Autopilot started in LIVE mode from DESK_AUTOPILOT_MODE: REAL MONEY",
                                     level="warning")
                await hub.broadcast({"type": "autopilot", "data": status})

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        if background:
            hub.start()
            hub.tasks += [asyncio.create_task(proc.watch()), asyncio.create_task(closing.run()),
                          *(asyncio.create_task(loop()) for loop in bench.loops())]
        if background if start_agents is None else start_agents:
            await launch_agents()
        yield
        bench.copilot.stop()
        await pilot.stop(announce=False)
        await run_in_threadpool(proc.stop)
        await hub.stop()

    app = FastAPI(title="ADT Desk", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.add_middleware(DeskAccess)
    app.state.hub = hub
    app.state.autopilot = pilot
    app.state.portfolios = portfolios
    app.state.day_end = closing

    def portfolio_view(name: str) -> Dict[str, Any]:
        p = portfolios.get(name)
        return {**portfolios.valuation(name, hub.quotes_for([h["symbol"] for h in p["holdings"]])),
                "fills": portfolios.fills(name, 25)}

    def capital_for(source: str, symbol: str) -> "tuple[float, float, str]":
        if source == "alpaca":
            mode = alpaca._mode_or_none()
            if not (alpaca_configured() and mode):
                raise HTTPException(400, "Alpaca account not configured")
            acct = alpaca.account()
            held = next((float(p.get("qty") or 0) for p in alpaca.positions() if p.get("symbol") == symbol), 0.0)
            return float(acct.get("equity") or 0), held, f"alpaca {mode} equity"
        try:
            view = portfolio_view(source)
        except PortfolioError as exc:
            raise HTTPException(404, str(exc))
        return view["equity"], portfolios.held(source, symbol), f"portfolio {source}"

    def require_token(request: Request) -> None:
        header = request.headers.get("authorization", "")
        token = header[7:] if header.lower().startswith("bearer ") else request.query_params.get("token")
        if not token_ok(token):
            raise HTTPException(401, "Desk token required")

    auth = [Depends(require_token)]

    @app.get("/", include_in_schema=False)
    @app.get("/desk", include_in_schema=False)
    async def desk_page():
        return FileResponse(STATIC_DIR / "desk.html")

    @app.get("/api/desk/auth")
    async def auth_info():
        return {"auth_required": desk_token() is not None}

    @app.get("/api/desk/config", dependencies=auth)
    async def get_config():
        return desk_config()

    @app.get("/api/desk/quotes", dependencies=auth)
    async def get_quotes(symbols: str = Query(...)):
        return await run_in_threadpool(market_feed.get_quotes, clean_symbols(symbols.split(",")))

    @app.get("/api/desk/bars/{symbol}", dependencies=auth)
    async def get_bars(symbol: str, timeframe: str = market_feed.DEFAULT_TIMEFRAME, limit: int = 300):
        try:
            return await run_in_threadpool(market_feed.get_bars, symbol, timeframe, limit)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.get("/api/desk/news/{symbol}", dependencies=auth)
    async def get_news(symbol: str):
        articles = await run_in_threadpool(get_news_articles, symbol.upper())
        return [{
            "title": a.get("title"), "url": a.get("url"), "published_at": a.get("publishedAt"),
            "source": (a.get("source") or {}).get("name") if isinstance(a.get("source"), dict) else a.get("source"),
            "symbols": a.get("symbols") or [],
        } for a in articles[:30]]

    @app.get("/api/desk/events", dependencies=auth)
    async def get_events(limit: int = HISTORY_EVENTS):
        return await run_in_threadpool(recent_events, journal, max(1, min(limit, 500)))

    @app.get("/api/desk/newsbot", dependencies=auth)
    async def get_newsbot():
        return await run_in_threadpool(hub.newsbot_snapshot)

    @app.get("/api/desk/account", dependencies=auth)
    async def get_account():
        return await run_in_threadpool(account_snapshot)

    @app.post("/api/desk/judge/{symbol}", dependencies=auth)
    async def judge(symbol: str):
        symbol = (clean_symbols([symbol]) or [None])[0]
        if not symbol:
            raise HTTPException(400, "Invalid symbol")
        result = await run_in_threadpool(judge_symbol, symbol)
        await hub.broadcast({"type": "event", "data": {
            "id": f"j{datetime.now(timezone.utc).timestamp()}", "type": "judgment", "level": "info",
            "timestamp": result["timestamp"], "symbol": symbol,
            "message": f"JUDGE {result['call']}" + (f" p={result['probability']:.2f}" if result["probability"] else "")
                       + f" · {len(result['headlines'])} headlines · {result['reason']}",
            "data": {"signal": result},
        }})
        return result

    @app.post("/api/desk/analyze/{symbol}", dependencies=auth)
    async def analyze_symbol(symbol: str, portfolio: str = "default"):
        symbol = (clean_symbols([symbol]) or [None])[0]
        if not symbol:
            raise HTTPException(400, "Invalid symbol")
        capital, held, source = await run_in_threadpool(capital_for, portfolio, symbol)
        result = await run_in_threadpool(lambda: analysis.analyze(symbol, capital, held, capital_source=source))
        hub.publish({
            "id": f"an{datetime.now(timezone.utc).timestamp()}", "type": "decision", "level": "info",
            "timestamp": result["timestamp"], "symbol": symbol,
            "message": f"ANALYZE {symbol}: {result['recommendation']} {result['quantity']} "
                       f"({result['confidence']:.0%} conf) via {result['primary_strategy']}",
            "data": {**result, "source": "analyze"},
        })
        return result

    @app.get("/api/desk/autopilot", dependencies=auth)
    async def autopilot_status():
        return await run_in_threadpool(pilot.status)

    @app.post("/api/desk/autopilot", dependencies=auth)
    async def autopilot_start(req: AutopilotRequest):
        if req.mode == "live" and not req.confirm_live:
            raise HTTPException(400, "Live mode trades REAL MONEY on its own: confirm to start it")
        try:
            status = await pilot.start(autotrader.RunConfig(req.symbols, req.interval_seconds, req.mode, req.portfolio))
        except (ValueError, PortfolioError) as exc:
            raise HTTPException(400, str(exc))
        await hub.broadcast({"type": "autopilot", "data": status})
        return status

    @app.delete("/api/desk/autopilot", dependencies=auth)
    async def autopilot_stop():
        status = await pilot.stop()
        await hub.broadcast({"type": "autopilot", "data": status})
        return status

    @app.post("/api/desk/newsbot/pause", dependencies=auth)
    async def newsbot_pause(req: PauseRequest):
        newsbot.set_paused(req.paused)
        status = await run_in_threadpool(hub.newsbot_snapshot)
        hub.publish({"id": f"np{datetime.now(timezone.utc).timestamp()}", "type": "flatten", "level": "system",
                     "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"), "symbol": None,
                     "message": "News bot trading PAUSED from the desk" if req.paused
                     else "News bot trading RESUMED from the desk", "data": {}})
        await hub.broadcast({"type": "newsbot", "data": status})
        return status

    @app.post("/api/desk/newsbot/process", dependencies=auth)
    async def newsbot_process_control(req: ProcessRequest):
        """Start or stop the news bot process the desk runs (not one started from a terminal)."""
        if req.run:
            blocker = newsbot_start_blocker()
            if blocker:
                raise HTTPException(400, f"Cannot start the news bot: {blocker}")
            started = await run_in_threadpool(proc.start)
            if started["running"]:
                hub.system_event("News bot started from the desk")
        else:
            await run_in_threadpool(proc.stop)
            held = await run_in_threadpool(day_end.held, newsbot.ORDER_PREFIX)
            hub.system_event(f"News bot stopped from the desk{day_end.still_open(held)}")
        status = await run_in_threadpool(hub.newsbot_snapshot)
        await hub.broadcast({"type": "newsbot", "data": status})
        return status

    @app.get("/api/desk/portfolios", dependencies=auth)
    async def list_portfolios():
        return await run_in_threadpool(lambda: [portfolio_view(n) for n in portfolios.names()])

    @app.get("/api/desk/portfolios/{name}", dependencies=auth)
    async def get_portfolio(name: str):
        try:
            return await run_in_threadpool(portfolio_view, name)
        except PortfolioError as exc:
            raise HTTPException(404, str(exc))

    @app.post("/api/desk/portfolios", dependencies=auth)
    async def create_portfolio(req: PortfolioRequest):
        try:
            await run_in_threadpool(portfolios.create, req.name, req.cash)
        except PortfolioError as exc:
            raise HTTPException(400, str(exc))
        return await run_in_threadpool(portfolio_view, req.name.strip())

    @app.delete("/api/desk/portfolios/{name}", dependencies=auth)
    async def delete_portfolio(name: str):
        if pilot.running and pilot.config and pilot.config.mode == "record" and pilot.config.portfolio == name:
            raise HTTPException(400, "The autopilot is recording into this portfolio; stop it first")
        try:
            await run_in_threadpool(portfolios.delete, name)
        except PortfolioError as exc:
            raise HTTPException(404, str(exc))
        return {"deleted": name}

    @app.post("/api/desk/orders", dependencies=auth)
    async def submit_order(req: OrderRequest):
        symbol = (clean_symbols([req.symbol]) or [None])[0]
        if not symbol:
            raise HTTPException(400, "Invalid symbol")
        if req.destination != "alpaca":
            if req.type != "market" or any(k in req.ticket() for k in ("limit_price", "stop_price", "take_profit", "stop_loss")):
                raise HTTPException(400, "A local portfolio only records fills at the current price: use a plain market ticket")
            price = (await run_in_threadpool(hub.quotes_for, [symbol])).get(symbol, {}).get("last")
            if not price:
                raise HTTPException(400, f"No live price for {symbol}")
            try:
                if req.side.lower() == "buy":
                    halt.check()
                fill = await run_in_threadpool(lambda: portfolios.record_fill(
                    req.destination, symbol, req.side, req.qty, price, source="desk", note="manual"))
                result = {"submitted": True, "fill": fill, "destination": req.destination}
                detail = f"{symbol} {req.qty} @ {price} recorded in {req.destination}"
            except (PortfolioError, halt.HaltedError) as exc:
                result = {"submitted": False, "skipped_reason": str(exc), "destination": req.destination}
                detail = f"{symbol} not recorded in {req.destination}: {exc}"
            await run_in_threadpool(lambda: journal.log_event(
                DESK_ORDER_EVENT, tool="desk", symbol=symbol, side=req.side.lower(), quantity=req.qty,
                price=price, detail=detail, payload=result))
            return result
        if market_feed.demo_mode_enabled():
            raise HTTPException(400, "Demo mode shows simulated prices: no orders are sent to Alpaca. "
                                     "Use a local portfolio, or set DESK_DEMO_MODE=false")
        if not alpaca_configured():
            raise HTTPException(400, "Alpaca keys not configured")
        mode = alpaca._mode_or_none()
        if mode is None:
            raise HTTPException(400, "ALPACA_TRADING_BASE_URL is not a usable Alpaca account")
        if mode == "live" and not req.confirm_live:
            raise HTTPException(400, "This is the LIVE (real money) account: confirm the order to send it")
        ticket = {**req.ticket(), "symbol": symbol}
        quote = hub.last_quotes.get(symbol) or {}
        try:
            placed = await run_in_threadpool(orders.place, ticket, quote)
            order = placed["order"]
            result = {"submitted": True, "order": order, "preview": placed["preview"]}
            detail = f"{symbol} {req.type.replace('_', ' ')} order {order.get('status', 'submitted')} {str(order.get('id', ''))[:8]}"
        except Exception as exc:
            result = {"submitted": False, "skipped_reason": str(exc)}
            detail = f"{symbol} rejected: {exc}"
        if mode == "live":
            detail = f"LIVE {detail}"
        await run_in_threadpool(lambda: journal.log_event(
            DESK_ORDER_EVENT, tool="desk", symbol=symbol, side=req.side.lower(), quantity=req.qty,
            price=quote.get("last"), detail=detail,
            payload={**result, "request": ticket, "account": mode}))
        return result

    @app.post("/api/desk/orders/{order_id}/cancel", dependencies=auth)
    async def cancel_order(order_id: str):
        try:
            await run_in_threadpool(alpaca.cancel_order, order_id)
        except Exception as exc:
            raise HTTPException(400, f"Cancel failed: {exc}")
        await run_in_threadpool(lambda: journal.log_event(
            DESK_CANCEL_EVENT, tool="desk", detail=f"order {order_id[:8]}", payload={"order_id": order_id}))
        return {"cancelled": order_id}

    @app.websocket("/ws/desk")
    async def desk_socket(websocket: WebSocket):
        if not token_ok(websocket.query_params.get("token")):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        client = DeskClient(websocket)
        hub.clients.add(client)
        try:
            live = list(hub.live_events)
            events = await run_in_threadpool(lambda: recent_events(journal, live=live))
            events = sorted(live + events, key=lambda e: e["timestamp"], reverse=True)
            hello = {
                "events": events[:HISTORY_EVENTS],
                "newsbot": await run_in_threadpool(hub.newsbot_snapshot),
                "autopilot": await run_in_threadpool(pilot.status),
                "portfolios": portfolios.names(),
                "account": hub.last_account,
                "workbench": await run_in_threadpool(bench.hello),
            }
            await client.send({"type": "hello", "data": hello})
            while True:
                message = json.loads(await websocket.receive_text())
                if message.get("type") == "watch":
                    client.symbols = set(clean_symbols(message.get("symbols")))
                    cached = {s: hub.last_quotes[s] for s in client.symbols if s in hub.last_quotes}
                    if cached:
                        await client.send({"type": "quotes", "data": cached})
                elif message.get("type") == "ping":
                    await client.send({"type": "pong"})
        except (WebSocketDisconnect, ValueError):
            pass
        finally:
            hub.clients.discard(client)

    workbench.install(app, bench, auth)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    return app


SERVICE_NAME = "ai-day-trader-desk"


def service_unit(python: str, project_root: Path) -> str:
    """A systemd user service: the desk (and the agents it starts) runs at boot,
    around the clock, and comes back if it crashes."""
    return f"""[Unit]
Description=AI day trader desk (news bot + autopilot + dashboard)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory={project_root}
ExecStart="{python}" -m trader.desk
Restart=always
RestartSec=10
# The desk stops the news bot and the autopilot before exiting.
KillMode=mixed
TimeoutStopSec=30

[Install]
WantedBy=default.target
"""


def print_service() -> int:
    import sys

    unit_dir = Path.home() / ".config" / "systemd" / "user"
    print(f"# Save as {unit_dir / (SERVICE_NAME + '.service')}, then run:")
    print(f"#   systemctl --user daemon-reload")
    print(f"#   systemctl --user enable --now {SERVICE_NAME}")
    print(f"#   loginctl enable-linger $USER      # keep it running when you are logged out")
    print(f"# Logs: journalctl --user -u {SERVICE_NAME} -f   (the same is in logs/desk.log; news bot: logs/newsbot.log)")
    print(f"# Stop: systemctl --user stop {SERVICE_NAME}")
    print()
    print(service_unit(sys.executable, config.PROJECT_ROOT), end="")
    return 0


def main(argv: "tuple[str, ...] | List[str]" = ()) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(prog="python -m trader.desk")
    parser.add_argument("command", nargs="?", choices=["serve", "demo", "service"], default="serve",
                        help="serve (default): run the desk and its agents; demo: the same with simulated "
                             "prices, whatever .env says; service: print a systemd user service that "
                             "keeps them running")
    command = parser.parse_args(list(argv)).command
    if command == "service":
        return print_service()
    config.load_env()
    if command == "demo":
        os.environ["DESK_DEMO_MODE"] = "true"       # after .env, which overrides the shell
    demo = market_feed.demo_mode_enabled()
    log = logs.setup("desk-demo.log" if demo else "desk.log")
    host = os.getenv("DESK_HOST") or "127.0.0.1"
    try:
        port = int(os.getenv("DESK_PORT") or 8000)
    except ValueError:
        logger.error("DESK_PORT must be a whole number, got %r", os.getenv("DESK_PORT"))
        return 2
    if host not in ("127.0.0.1", "localhost", "::1") and desk_token() is None:
        logger.error("DESK_HOST exposes the desk beyond this machine: set DESK_TOKEN first.")
        return 2
    print(f"ADT Desk on http://{host}:{port}/desk")
    if log:
        print(f"Log: {log}")
    agents = agent_settings()
    logger.info("Starting on Python %s: %s, autopilot %s, news bot %s", platform.python_version(),
                "demo mode" if demo else f"Alpaca {alpaca._mode_or_none() or 'not usable'}" if alpaca_configured() else "no Alpaca keys",
                agents.autopilot_mode, "on" if agents.start_newsbot else "off")
    try:
        # Without its own log settings uvicorn uses ours, so a failed request ends up in the file.
        uvicorn.run(create_app(), host=host, port=port, log_level="warning", log_config=None)
    except Exception:
        logger.exception("The desk stopped")
        return 1
    logger.info("Stopped")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
