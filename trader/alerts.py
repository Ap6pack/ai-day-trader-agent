"""
Alerts: tell me when a price is reached or a condition becomes true.

    python -m trader.alerts add NVDA --above 200
    python -m trader.alerts add NVDA --when "close crosses below vwap" --timeframe 5Min
    python -m trader.alerts list
    python -m trader.alerts check          # one pass, for cron

Price alerts look at the latest quote. Condition alerts use the study language on completed
bars and fire when the condition turns true, not on every bar it stays true. The desk
checks both while it runs. An alert never trades: it only reports.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from trader import config, market_feed, studies
from trader.studies import ExpressionError

MAX_ACTIVE = 100
SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    kind TEXT NOT NULL,
    level REAL,
    expression TEXT,
    timeframe TEXT,
    note TEXT,
    repeats INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    armed INTEGER NOT NULL DEFAULT 1,
    last_bar INTEGER,
    created_at TEXT NOT NULL,
    fired_at TEXT,
    fired_count INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    investigate INTEGER NOT NULL DEFAULT 0
);
"""


class AlertError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Alerts:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else config.journal_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    def add(self, symbol: str, *, above: Optional[float] = None, below: Optional[float] = None,
            when: Optional[str] = None, timeframe: str = "15Min", note: str = "", repeats: bool = False,
            investigate: bool = False) -> Dict[str, Any]:
        """investigate: also have the desk's copilot look into it when it fires."""
        symbol = symbol.strip().upper()
        if not (1 <= len(symbol) <= 10 and symbol.replace(".", "").isalpha()):
            raise AlertError("Give one stock symbol, letters only")
        given = {k: v for k, v in {"above": above, "below": below, "when": when}.items() if v not in (None, "")}
        if len(given) != 1:
            raise AlertError("Give one of: a price above, a price below, or a condition")
        [(kind, value)] = given.items()
        if kind == "when":
            try:
                studies.parse(str(value), condition=True)
            except ExpressionError as exc:
                raise AlertError(str(exc)) from exc
            if timeframe not in market_feed.TIMEFRAMES:
                raise AlertError(f"timeframe must be one of {', '.join(market_feed.TIMEFRAMES)}")
        elif not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
            raise AlertError("The price must be a positive number")
        with closing(self._connect()) as conn, conn:
            if conn.execute("SELECT COUNT(*) FROM alerts WHERE active").fetchone()[0] >= MAX_ACTIVE:
                raise AlertError(f"At most {MAX_ACTIVE} active alerts: delete some first")
            cur = conn.execute(
                "INSERT INTO alerts (symbol, kind, level, expression, timeframe, note, repeats, investigate, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (symbol, kind, None if kind == "when" else float(value), value if kind == "when" else None,
                 timeframe if kind == "when" else None, note.strip()[:200], int(repeats), int(investigate), _now()))
            row = conn.execute("SELECT * FROM alerts WHERE id = ?", (cur.lastrowid,)).fetchone()
        return describe(row)

    def list(self, active_only: bool = False) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            return [describe(r) for r in conn.execute(
                "SELECT * FROM alerts WHERE active OR ? ORDER BY active DESC, id DESC LIMIT 300", (not active_only,))]

    def delete(self, alert_id: int) -> bool:
        with closing(self._connect()) as conn, conn:
            return conn.execute("DELETE FROM alerts WHERE id = ?", (alert_id,)).rowcount > 0

    def _set(self, alert_id: int, **fields: Any) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(f"UPDATE alerts SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
                         (*fields.values(), alert_id))

    def _fire(self, a: Dict[str, Any], price: Optional[float]) -> Dict[str, Any]:
        self._set(a["id"], fired_at=_now(), fired_count=a["fired_count"] + 1, armed=0, active=int(a["repeats"]), error=None)
        return {**a, "price": price, "message": f"{a['symbol']} {a['what']}" + (f" at {price:g}" if price else "")
                + (f" · {a['note']}" if a["note"] else "")}

    def check_prices(self, quotes: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """Alerts on a price level, against the latest quotes. Returns the ones that fired."""
        fired = []
        for a in self.list(active_only=True):
            last = (quotes.get(a["symbol"]) or {}).get("last")
            if a["kind"] == "when" or not last:
                continue
            reached = last >= a["level"] if a["kind"] == "above" else last <= a["level"]
            if reached and a["armed"]:
                fired.append(self._fire(a, last))
            elif not reached and not a["armed"]:
                self._set(a["id"], armed=1)  # it moved back, so a repeating alert may fire again
        return fired

    def check_conditions(self, now: Optional[datetime] = None,
                         feeds: Callable[..., Dict[str, Dict[str, Any]]] = market_feed.get_many_bars) -> List[Dict[str, Any]]:
        """Alerts on a condition, once per completed bar. Returns the ones that fired."""
        pending: Dict[str, List[Dict[str, Any]]] = {}
        for a in self.list(active_only=True):
            if a["kind"] == "when":
                pending.setdefault(a["timeframe"], []).append(a)
        fired = []
        for timeframe, group in pending.items():
            got = feeds(sorted({a["symbol"] for a in group}), timeframe, 400)
            for a in group:
                feed = got.get(a["symbol"])
                bars = market_feed.signal_bars({**feed, "timeframe": timeframe}, now) if feed else []
                if not bars:
                    self._set(a["id"], error="no price bars")
                    continue
                if a["last_bar"] and bars[-1]["time"] <= a["last_bar"]:
                    continue
                try:
                    hits = [v is True for v in studies.parse(a["expression"], condition=True).series(bars)]
                except ExpressionError as exc:
                    self._set(a["id"], error=str(exc))
                    continue
                # New bars since the last look (the desk may have been off). At first, the last one.
                start = next((i for i, b in enumerate(bars) if b["time"] > a["last_bar"]), len(bars)) if a["last_bar"] else len(bars) - 1
                turned = any(hits[i] and (not a["last_bar"] or i == 0 or not hits[i - 1]) for i in range(start, len(bars)))
                self._set(a["id"], last_bar=bars[-1]["time"], error=None)
                if turned:
                    fired.append(self._fire({**a, "last_bar": bars[-1]["time"]}, bars[-1]["close"]))
        return fired


def describe(row: Mapping[str, Any]) -> Dict[str, Any]:
    a = dict(row)
    for flag in ("repeats", "active", "armed", "investigate"):
        a[flag] = bool(a[flag])
    a["what"] = f"{a['expression']} ({a['timeframe']})" if a["kind"] == "when" else f"{a['kind']} {a['level']:g}"
    return a


def main(argv: Optional[List[str]] = None) -> int:
    config.load_env()
    parser = argparse.ArgumentParser(prog="python -m trader.alerts")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add")
    add.add_argument("symbol")
    add.add_argument("--above", type=float)
    add.add_argument("--below", type=float)
    add.add_argument("--when", help="condition in the study language")
    add.add_argument("--timeframe", default="15Min")
    add.add_argument("--note", default="")
    add.add_argument("--repeat", action="store_true", help="keep it after it fires")
    sub.add_parser("list")
    sub.add_parser("delete").add_argument("id", type=int)
    sub.add_parser("check", help="check every alert once and print the ones that fired")
    args = parser.parse_args(argv)
    store = Alerts()
    try:
        if args.command == "add":
            result: Any = store.add(args.symbol, above=args.above, below=args.below, when=args.when,
                                    timeframe=args.timeframe, note=args.note, repeats=args.repeat)
        elif args.command == "list":
            result = store.list()
        elif args.command == "delete":
            result = {"deleted": store.delete(args.id)}
        else:
            symbols = sorted({a["symbol"] for a in store.list(active_only=True) if a["kind"] != "when"})
            result = store.check_prices(market_feed.get_quotes(symbols) if symbols else {}) + store.check_conditions()
    except AlertError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
