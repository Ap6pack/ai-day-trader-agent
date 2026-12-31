"""
Trade proposals: an agent suggests, a person decides.

No agent in this project can send an order through its tools. It files a proposal here; the
desk shows it with its risk, and only the Approve button turns it into an order. On approval
everything is checked again against the account and the market as they are then:

* it must still be pending and unexpired (15 minutes by default), and can be used only once;
* the account must be the one it was written for (a paper proposal never becomes a live order);
* the price must not have moved more than PROPOSAL_MAX_DRIFT_PCT (default 1%) since;
* the order must pass the same preview, limits and kill switch as one typed by hand.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from trader import alpaca, config, halt, market_feed, options, orders
from trader.portfolios import Portfolios

LIFETIME_MINUTES = 15
MAX_PENDING = 20
SCHEMA = """
CREATE TABLE IF NOT EXISTS proposals (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    kind TEXT NOT NULL,
    destination TEXT NOT NULL,
    symbol TEXT NOT NULL,
    price REAL NOT NULL,
    request TEXT NOT NULL,
    preview TEXT NOT NULL,
    thesis TEXT NOT NULL,
    author TEXT NOT NULL,
    decided_at TEXT,
    result TEXT
);
"""
Quotes = Callable[[List[str]], Mapping[str, Mapping[str, Any]]]


class ProposalError(ValueError):
    pass


def max_drift_pct() -> float:
    return config.env_float("PROPOSAL_MAX_DRIFT_PCT", 1.0)


class Proposals:
    """The queue itself. Status goes from pending to exactly one of: rejected, expired, stale,
    sending → sent or failed."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else config.journal_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, kind: str, destination: str, symbol: str, price: float, request: Dict[str, Any], preview: Dict[str, Any],
            thesis: str, author: str, now: Optional[datetime] = None) -> Dict[str, Any]:
        if not thesis.strip():
            raise ProposalError("Say why, in a sentence or two")
        now = now or datetime.now(timezone.utc)
        self.expire(now)
        with closing(self._connect()) as conn, conn:
            if conn.execute("SELECT COUNT(*) FROM proposals WHERE status = 'pending'").fetchone()[0] >= MAX_PENDING:
                raise ProposalError(f"{MAX_PENDING} proposals are already waiting for a decision")
            cur = conn.execute(
                "INSERT INTO proposals (created_at, expires_at, kind, destination, symbol, price, request, preview, thesis, author) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (now.isoformat(timespec="seconds"), (now + timedelta(minutes=LIFETIME_MINUTES)).isoformat(timespec="seconds"),
                 kind, destination, symbol, price, json.dumps(request), json.dumps(preview), thesis.strip()[:2000], author))
        return self.get(cur.lastrowid)

    def expire(self, now: Optional[datetime] = None) -> None:
        now = now or datetime.now(timezone.utc)
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE proposals SET status = 'expired', decided_at = ? WHERE status = 'pending' AND expires_at <= ?",
                         (now.isoformat(timespec="seconds"), now.isoformat(timespec="seconds")))

    def get(self, proposal_id: int) -> Dict[str, Any]:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
        if row is None:
            raise ProposalError(f"No proposal {proposal_id}")
        out = dict(row)
        for name in ("request", "preview", "result"):
            out[name] = json.loads(out[name]) if out[name] else None
        return out

    def list(self, limit: int = 30, now: Optional[datetime] = None) -> List[Dict[str, Any]]:
        self.expire(now)
        with closing(self._connect()) as conn:
            ids = [r[0] for r in conn.execute("SELECT id FROM proposals ORDER BY status = 'pending' DESC, id DESC LIMIT ?", (limit,))]
        return [self.get(i) for i in ids]

    def move(self, proposal_id: int, before: str, after: str, result: Optional[Dict[str, Any]] = None,
             now: Optional[datetime] = None) -> bool:
        """Change the status only if it still is `before`, so two clicks cannot both win."""
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "UPDATE proposals SET status = ?, result = COALESCE(?, result), decided_at = ? WHERE id = ? AND status = ?",
                (after, json.dumps(result, default=str) if result else None,
                 (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"), proposal_id, before)).rowcount == 1

    def reject(self, proposal_id: int) -> Dict[str, Any]:
        self.expire()
        if not self.move(proposal_id, "pending", "rejected"):
            raise ProposalError(f"This proposal is already {self.get(proposal_id)['status']}")
        return self.get(proposal_id)


def account_for(destination: str) -> str:
    """What a destination means right now: "alpaca paper", "alpaca live" or "portfolio <name>"."""
    if destination != "alpaca":
        return f"portfolio {destination}"
    if market_feed.demo_mode_enabled():
        raise ProposalError("Demo prices are simulated: use a local portfolio, not Alpaca")
    return f"alpaca {alpaca.account_mode()}"


def _last(symbol: str, quotes: Quotes) -> float:
    price = (quotes([symbol]).get(symbol) or {}).get("last")
    if not price:
        raise ProposalError(f"No price for {symbol}")
    return float(price)


def preview_order(raw: Dict[str, Any], destination: str, portfolios: Portfolios, quotes: Quotes = market_feed.get_quotes) -> Dict[str, Any]:
    """The ticket's cost, risk and problems, for the Alpaca account or a local portfolio."""
    if account_for(destination).startswith("alpaca"):
        return orders.preview(raw)
    ticket = orders.normalize(raw)
    last = _last(ticket.symbol, quotes)
    book = portfolios.get(destination)
    held = {h["symbol"]: h for h in book["holdings"]}
    prices = quotes([s for s in held if s != ticket.symbol]) if len(held) > 1 or (held and ticket.symbol not in held) else {}
    value = sum(h["qty"] * ((prices.get(s) or {}).get("last") or (last if s == ticket.symbol else h["avg_price"])) for s, h in held.items())
    checked = orders.assess(ticket, last=last, held=held.get(ticket.symbol, {}).get("qty", 0.0), offered=0.0,
                            equity=book["cash"] + value, cash=book["cash"], mode="paper", market_open=None)
    if ticket.type != "market" or ticket.take_profit or ticket.stop_loss:
        checked["problems"].append("A local portfolio only records fills at the current price: use a plain market ticket")
    if ticket.is_buy and ticket.qty * last > book["cash"]:
        checked["problems"].append(f"{destination} has ${book['cash']:,.2f} in cash")
    checked["ok"] = not checked["problems"]
    return checked


def propose_order(store: Proposals, raw: Dict[str, Any], destination: str, thesis: str, author: str, portfolios: Portfolios,
                  quotes: Quotes = market_feed.get_quotes) -> Dict[str, Any]:
    account = account_for(destination)
    checked = preview_order(raw, destination, portfolios, quotes)
    if checked["problems"]:
        raise ProposalError("; ".join(checked["problems"]))
    ticket = orders.normalize(raw)
    return store.add("stock", account, ticket.symbol, checked["last"], raw, checked, thesis, author)


def propose_options(store: Proposals, legs: List[Dict[str, Any]], limit: float, thesis: str, author: str,
                    quotes: Quotes = market_feed.get_quotes) -> Dict[str, Any]:
    account = account_for("alpaca")
    if account != "alpaca paper":
        raise ProposalError("Options are paper only")
    halt.check("a new options position")
    parsed = options.make_legs(legs)
    problem = options.uncovered(parsed)
    if problem:
        raise ProposalError(f"{problem}: only positions with a known worst case can be proposed")
    options.order_payload(parsed, limit)
    symbol = options.parse_symbol(parsed[0].symbol or "")["underlying"]
    last = _last(symbol, quotes)
    risk = options.analyze(parsed, last)
    risk.pop("curve")
    return store.add("options", account, symbol, last, {"legs": legs, "limit": limit}, risk, thesis, author)


def approve(store: Proposals, proposal_id: int, portfolios: Portfolios, *, confirm_live: bool = False,
            quotes: Quotes = market_feed.get_quotes) -> Dict[str, Any]:
    """Send it, once. Raises ProposalError when it is not sent; the reason is kept with it."""
    store.expire()
    p = store.get(proposal_id)
    if p["status"] != "pending":
        raise ProposalError(f"This proposal is already {p['status']}")
    if p["destination"] == "alpaca live" and not confirm_live:
        raise ProposalError("This is the LIVE (real money) account: confirm the order to send it")
    name = p["destination"].partition(" ")[2] if p["destination"].startswith("portfolio ") else "alpaca"
    current = account_for(name)
    if current != p["destination"]:
        store.move(proposal_id, "pending", "stale", {"reason": f"Written for {p['destination']}, now {current}"})
        raise ProposalError(f"This was written for {p['destination']}, but the desk now uses {current}")
    last = _last(p["symbol"], quotes)
    drift = (last / p["price"] - 1) * 100
    if abs(drift) > max_drift_pct():
        reason = f"{p['symbol']} moved {drift:+.2f}% since this was written ({p['price']:g} to {last:g})"
        store.move(proposal_id, "pending", "stale", {"reason": reason})
        raise ProposalError(f"{reason}. Ask for a fresh one")
    if not store.move(proposal_id, "pending", "sending"):
        raise ProposalError(f"This proposal is already {store.get(proposal_id)['status']}")
    try:
        if p["kind"] == "options":
            result = options.place(p["request"]["legs"], p["request"]["limit"])
        elif name == "alpaca":
            # The id is fixed, so Alpaca itself refuses a second copy.
            result = orders.place(p["request"], client_order_id=f"copilot-{p['id']}-{p['created_at'].replace(':', '')[:17]}")
        else:
            checked = preview_order(p["request"], name, portfolios, quotes)
            if checked["problems"]:
                raise ProposalError("; ".join(checked["problems"]))
            t = orders.normalize(p["request"])
            if t.is_buy:
                halt.check("a new position")
            result = {"fill": portfolios.record_fill(name, t.symbol, t.side, t.qty, last, source="copilot", note=f"proposal {p['id']}")}
    except Exception as exc:
        store.move(proposal_id, "sending", "failed", {"reason": str(exc)})
        raise ProposalError(str(exc)) from exc
    store.move(proposal_id, "sending", "sent", result)
    return store.get(proposal_id)
