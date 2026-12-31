"""
Scan many stocks for a condition written in the study language.

    python -m trader.screener "close crosses above vwap and rvol(20) > 2"
    python -m trader.screener --preset "20-bar breakout on volume" --universe watchlist
    python -m trader.screener "rsi(14) < 30" --timeframe 1Day --symbols AAPL,MSFT,F

Universes: `in_play` (your watchlist, plus Alpaca's most active stocks and biggest movers),
`watchlist`, `liquid` (a fixed list of about a hundred heavily traded names) or your own
symbols. The condition is read on the last completed bar, so a match does not vanish when
the bar closes, and the same text can go straight into a backtest or an alert.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from trader import config, market_feed, studies
from trader.studies import ExpressionError, Frame

MAX_SYMBOLS = 200
MAX_COLUMNS = 4
BARS = 400
LIQUID = """SPY QQQ IWM DIA AAPL MSFT NVDA AMZN META GOOGL TSLA AVGO AMD NFLX INTC MU QCOM CSCO ORCL CRM ADBE TXN AMAT
LRCX KLAC MRVL ARM SMCI PLTR SNOW CRWD PANW NET DDOG SHOP UBER ABNB COIN HOOD SOFI SQ PYPL MSTR MARA RIOT JPM BAC WFC C GS
MS SCHW V MA AXP BRK.B UNH LLY JNJ PFE MRK ABBV BMY AMGN GILD MRNA CVS KO PEP WMT COST TGT HD LOW NKE SBUX MCD DIS CMCSA T
VZ TMUS XOM CVX OXY SLB COP F GM RIVN BA GE CAT DE UPS FDX DAL UAL AAL CCL NIO BABA""".split()
# Shown for every match.
STANDARD = {"change": "change", "rvol": "rvol(20)", "rsi": "rsi(14)", "atr_pct": "atr_pct(14)"}


def universe(name: str = "in_play", symbols: Optional[Sequence[str]] = None) -> List[str]:
    if symbols:
        chosen = [str(s).strip().upper() for s in symbols if str(s).strip()]
        if not all(s.replace(".", "").isalpha() and len(s) <= 10 for s in chosen):
            raise ValueError("Symbols must be letters (and '.')")
    elif name == "liquid":
        chosen = LIQUID
    elif name in ("in_play", "watchlist"):
        from trader import scan

        settings = scan._settings()
        chosen = settings["watchlist"] if name == "watchlist" else list(scan.build_universe(settings))
        if not chosen:
            raise ValueError("That universe is empty. Set TRADER_WATCHLIST in .env, or choose `liquid`")
    else:
        raise ValueError("universe must be in_play, watchlist or liquid")
    return list(dict.fromkeys(chosen))[:MAX_SYMBOLS]


def screen(expression: str, symbols: Sequence[str], timeframe: str = "15Min", columns: Sequence[str] = (),
           now: Optional[datetime] = None) -> Dict[str, Any]:
    """Which symbols meet the condition on their last completed bar."""
    rule = studies.parse(expression, condition=True)
    if len(columns) > MAX_COLUMNS:
        raise ValueError(f"At most {MAX_COLUMNS} extra columns")
    extra = {text.strip(): studies.parse(text) for text in columns if text.strip()}
    standard = {k: studies.parse(v) for k, v in STANDARD.items()}
    feeds = market_feed.get_many_bars(symbols, timeframe, BARS)
    matches, no_answer, source = [], [], None
    for symbol in symbols:
        feed = feeds.get(symbol)
        bars = market_feed.signal_bars({**feed, "timeframe": timeframe}, now) if feed else []
        if not bars:
            no_answer.append(symbol)
            continue
        source = source or feed.get("source")
        frame = Frame(bars)
        hits = rule.series(frame)
        if hits[-1] is None:
            no_answer.append(symbol)
        if hits[-1] is not True:
            continue
        since = next((i for i, v in enumerate(reversed(hits)) if v is not True), len(hits))
        row = {"symbol": symbol, "last": feed["bars"][-1]["close"], "bar_time": bars[-1]["time"], "bars_true": since}
        for name, study in {**standard, **extra}.items():
            value = study.last(frame)
            row[name] = round(value, 4) if isinstance(value, float) else value
        matches.append(row)
    matches.sort(key=lambda r: (r["bars_true"], -(r.get("rvol") or 0)))
    return {"expression": expression, "timeframe": timeframe, "scanned": len(symbols), "matches": matches,
            "not_enough_data": no_answer, "columns": list(extra), "source": source}


def main(argv: Optional[List[str]] = None) -> int:
    config.load_env()
    presets = studies.reference()["examples"]
    parser = argparse.ArgumentParser(prog="python -m trader.screener")
    parser.add_argument("expression", nargs="?")
    parser.add_argument("--preset", choices=list(presets))
    parser.add_argument("--universe", default="in_play", choices=["in_play", "watchlist", "liquid"])
    parser.add_argument("--symbols", help="comma-separated, instead of a universe")
    parser.add_argument("--timeframe", default="15Min", choices=list(market_feed.TIMEFRAMES))
    parser.add_argument("--column", action="append", default=[], help="extra study to show")
    args = parser.parse_args(argv)
    if bool(args.expression) == bool(args.preset):
        parser.error("give an expression or --preset")
    try:
        names = universe(args.universe, args.symbols.split(",") if args.symbols else None)
        print(json.dumps(screen(args.expression or presets[args.preset], names, args.timeframe, args.column), indent=2))
    except (ExpressionError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
