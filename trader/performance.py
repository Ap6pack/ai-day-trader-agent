"""
Scoring: what did the desk's decisions actually earn?

    python -m trader.performance score     # after the close: score every finished decision
    python -m trader.performance report    # results by source, with how sure we can be

Each buy is replayed on 5-minute bars from the moment it was made: out at its stop, its
target, or the close, stop first when one bar touches both. Plain arithmetic on prices,
so the same journal always gives the same answer. (Scoring used to be a Claude run over
every pending row, which cost money, could misread a price and could not keep up.)

The report keeps sources apart, takes repeated signals for a position already open as one
trade, charges trading costs, compares each trade with SPY over the same minutes, and says
plainly when there is too little evidence.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from trader import config, market_feed
from trader.backtest import MIN_DAYS, MIN_TRADES, significance
from trader.journal import MARKET_TZ, Journal, scoring_cutoff

BENCHMARK = "SPY"
TIMEFRAME = "5Min"
MAX_AGE_DAYS = 55           # how far back 5-minute history is asked for
COST_BPS = 6.0              # there and back: 3 bps each way, as the backtester assumes
CONFIDENCE_BANDS = ((0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01))
Bar = Dict[str, Any]


def _when(ts: str) -> datetime:
    value = datetime.fromisoformat(ts)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def replay(bars: Sequence[Bar], entry: float, stop: Optional[float], target: Optional[float]) -> Tuple[float, str, int]:
    """(exit price, why, time) for a long held through these bars of one day."""
    for bar in bars:
        if stop and bar["open"] <= stop:
            return bar["open"], "stop", bar["time"]
        if stop and bar["low"] <= stop:
            return stop, "stop", bar["time"]
        if target and bar["high"] > target:
            return max(target, bar["open"]), "target", bar["time"]
    return bars[-1]["close"], "end of day", bars[-1]["time"]


def score(journal: Journal, now: Optional[datetime] = None,
          history: Callable[..., Dict[str, Any]] = market_feed.get_history) -> Dict[str, Any]:
    """Score every decision whose trading day is over."""
    now = now or datetime.now(timezone.utc)
    pending = [dict(r) for r in journal.unscored_decisions(scoring_cutoff(now))]
    out = {"pending": len(pending), "scored": 0, "skipped": [], "errors": []}
    recent = [d for d in pending if now - _when(d["ts"]) <= timedelta(days=MAX_AGE_DAYS)]
    for d in pending:
        if d not in recent:
            out["skipped"].append({"id": d["id"], "why": f"older than {MAX_AGE_DAYS} days"})
            journal.close_unscored(d["id"], "too old to score", now)
    if not recent:
        return out
    oldest = min(_when(d["ts"]) for d in recent)
    got = history([BENCHMARK, *sorted({d["symbol"] for d in recent})], TIMEFRAME, (now - oldest).days + 4)
    out["errors"], out["source"] = list(got.get("errors") or []), got.get("source")
    if got.get("source") == "demo":
        return {**out, "errors": ["demo prices are simulated: nothing was scored"]}
    by_day: Dict[str, Dict[date, List[Bar]]] = {}
    for symbol, bars in got["bars"].items():
        days = by_day.setdefault(symbol, {})
        for bar in bars:
            days.setdefault(datetime.fromtimestamp(bar["time"], timezone.utc).astimezone(MARKET_TZ).date(), []).append(bar)
    for d in recent:
        made = _when(d["ts"])
        day = by_day.get(d["symbol"], {}).get(made.astimezone(MARKET_TZ).date())
        if not day:
            # No prices that day: a holiday or weekend, or the source lacks the symbol. Try again for a week.
            if now - made > timedelta(days=7):
                journal.close_unscored(d["id"], "no prices for that day", now)
            out["skipped"].append({"id": d["id"], "why": f"no {d['symbol']} prices for that day"})
            continue
        after = [b for b in day if b["time"] >= made.timestamp()]
        if not after:
            journal.close_unscored(d["id"], "made after the close", now)
            out["skipped"].append({"id": d["id"], "why": "made after the last bar of the day"})
            continue
        journal.set_outcome(d["id"], day[-1]["close"], d["price"], now)
        exit_price, why, at = (replay(after, d["price"], d["stop"], d["target"]) if d["action"] == "buy"
                               else (day[-1]["close"], "end of day", day[-1]["time"]))
        market = [b for b in by_day.get(BENCHMARK, {}).get(made.astimezone(MARKET_TZ).date(), [])
                  if made.timestamp() <= b["time"] <= at]
        journal.set_result(d["id"], exit_price / d["price"] - 1, why, at,
                           market[-1]["close"] / market[0]["open"] - 1 if market else None)
        out["scored"] += 1
    return out


def wilson(wins: int, n: int, z: float = 1.645) -> Optional[Tuple[float, float]]:
    """90% range for a win rate; honest at small n, where the plain formula is not."""
    if not n:
        return None
    p, d = wins / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def one_at_a_time(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """A signal repeated while its position would still be open is the same trade."""
    open_until: Dict[str, float] = {}
    kept = []
    for r in sorted(rows, key=lambda r: r["ts"]):
        made = _when(r["ts"]).timestamp()
        if made > open_until.get(r["symbol"], 0.0):
            kept.append(r)
            open_until[r["symbol"]] = float(r["result_ts"] or made)
    return kept


def first_each_day(rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """The autopilot repeats an exit signal every few minutes: one call per stock and day, not dozens."""
    first: Dict[Any, Mapping[str, Any]] = {}
    for r in sorted(rows, key=lambda r: r["ts"]):
        first.setdefault((r["symbol"], _when(r["ts"]).astimezone(MARKET_TZ).date()), r)
    return list(first.values())


def _band(confidence: Optional[float]) -> str:
    if confidence is None:
        return "not given"
    low, high = next(b for b in CONFIDENCE_BANDS if b[0] <= confidence < b[1])
    return f"{low:.0%} to {min(high, 1.0):.0%}"


def _verdict(stats: Dict[str, Any], excess: Dict[str, Any]) -> str:
    n, days, mean = stats["trades"], stats["groups"], stats["mean_bps"]
    if n < MIN_TRADES or days < MIN_DAYS:
        return f"Too early to tell: {n} trades on {days} days. It takes at least {MIN_TRADES} trades on {MIN_DAYS} days."
    if mean <= 0:
        return f"Losing: {mean:.1f} bps a trade after costs."
    if excess["mean_bps"] is not None and excess["mean_bps"] <= 0:
        return f"Up {mean:.1f} bps a trade, but SPY did better over the same minutes."
    if stats["p_value"] is not None and stats["p_value"] > 0.05:
        return f"Up {mean:.1f} bps a trade, which chance alone produces {stats['p_value']:.0%} of the time."
    return f"Up {mean:.1f} bps a trade after costs, more than chance explains. Keep checking on new days."


def report(journal: Journal, days: Optional[int] = None, cost_bps: float = COST_BPS,
           now: Optional[datetime] = None) -> Dict[str, Any]:
    now = now or datetime.now(timezone.utc)
    rows = [dict(r) for r in journal.scored_decisions(now - timedelta(days=days) if days else None)
            if r["result_return"] is not None]
    cost = cost_bps / 1e4
    sources = []
    for source in sorted({r["mode"] for r in rows}):
        mine = [r for r in rows if r["mode"] == source]
        buys = [r for r in mine if r["action"] == "buy"]
        trades = one_at_a_time(buys)
        sells = first_each_day([r for r in mine if r["action"] == "sell"])
        # A sell or exit was right if the price then fell.
        exits = {"n": len(sells), "right": sum(r["outcome_return"] < 0 for r in sells),
                 "mean_bps": -statistics.fmean(r["outcome_return"] for r in sells) * 1e4 if sells else None}
        entry: Dict[str, Any] = {"source": source, "signals": len(buys), "exit_signals": exits}
        if trades:
            day = lambda r: _when(r["ts"]).astimezone(MARKET_TZ).date().isoformat()
            net = [(day(r), r["result_return"] - cost) for r in trades]
            versus = [(day(r), r["result_return"] - cost - r["market_return"]) for r in trades if r["market_return"] is not None]
            stats = significance(net)
            excess = significance(versus) if versus else {"mean_bps": None, "p_value": None}
            wins = sum(v > 0 for _, v in net)
            total, curve = 0.0, []
            for (d, v) in net:
                total += v * 1e4
                if curve and curve[-1]["day"] == d:
                    curve[-1]["bps"] = round(total, 1)
                else:
                    curve.append({"day": d, "bps": round(total, 1)})

            def cut(key: Callable[[Mapping[str, Any]], str]) -> List[Dict[str, Any]]:
                groups: Dict[str, List[float]] = {}
                for r in trades:
                    groups.setdefault(key(r), []).append(r["result_return"] - cost)
                return [{"group": k, "trades": len(v), "mean_bps": round(statistics.fmean(v) * 1e4, 1),
                         "win_rate": round(sum(x > 0 for x in v) / len(v), 3)} for k, v in sorted(groups.items())]

            entry.update({
                "stats": {k: round(v, 4) if isinstance(v, float) else v for k, v in stats.items()},
                "vs_spy_bps": round(excess["mean_bps"], 1) if excess["mean_bps"] is not None else None,
                "win_rate": round(wins / len(net), 3), "win_rate_range": [round(x, 3) for x in wilson(wins, len(net))],
                "by_confidence": cut(lambda r: _band(r["confidence"])), "by_exit": cut(lambda r: r["result_exit"]),
                "by_hour": cut(lambda r: _when(r["ts"]).astimezone(MARKET_TZ).strftime("%H:00")),
                "curve": curve, "verdict": _verdict(stats, excess)})
        else:
            entry["verdict"] = "No finished trades yet."
        sources.append(entry)
    return {"sources": sources, "cost_bps": cost_bps, "days": days,
            "pending": len(journal.unscored_decisions(now + timedelta(days=1))),
            "note": "Replayed on 5-minute bars at the decision's price. Real fills are usually a little worse."}


def main(argv: Optional[List[str]] = None) -> int:
    config.load_env()
    parser = argparse.ArgumentParser(prog="python -m trader.performance")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("score", help="Score decisions whose trading day is over")
    rp = sub.add_parser("report", help="Results by source")
    rp.add_argument("--days", type=int)
    rp.add_argument("--cost-bps", type=float, default=COST_BPS, help=f"round-trip cost (default {COST_BPS:g})")
    args = parser.parse_args(argv)
    journal = Journal()
    result = score(journal) if args.command == "score" else report(journal, args.days, args.cost_bps)
    print(json.dumps(result, indent=2))
    return 1 if args.command == "score" and result["pending"] and not result["scored"] and result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
