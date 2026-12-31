"""
The kill switch: one file that stops every new position, from every process.

    python -m trader.halt on "market is broken"
    python -m trader.halt off
    python -m trader.halt status

While the file data/HALT exists, trader.alpaca refuses any order that opens or adds
risk, so the news bot, the autopilot, the copilot and the desk ticket all stop at once,
and trader.guard refuses Robinhood buys. Sells of shares you hold always go through: a
stop must never trap you in a position. It stays on across restarts until switched off.

Unreadable counts as on. An empty file made by hand works too: `touch data/HALT`.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from trader import config


class HaltedError(RuntimeError):
    """Trading is halted: no order may open or add to a position."""


def path() -> Path:
    return config.journal_path().with_name("HALT")


def status() -> Dict[str, Any]:
    try:
        text = path().read_text()
    except (FileNotFoundError, NotADirectoryError):
        return {"halted": False, "reason": None, "since": None, "by": None}
    except OSError as exc:
        return {"halted": True, "reason": f"the halt file cannot be read ({exc})", "since": None, "by": None}
    try:
        data = json.loads(text)
        data = data if isinstance(data, dict) else {}
    except ValueError:
        data = {}
    return {"halted": True, "reason": data.get("reason") or "halted by hand", "since": data.get("since"),
            "by": data.get("by")}


def is_halted() -> bool:
    return status()["halted"]


def halt(reason: str = "", by: str = "desk") -> Dict[str, Any]:
    """Switch on. A halt that is already on keeps its first reason and time."""
    target = path()
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {"reason": (reason or "").strip()[:300] or "halted", "by": by,
              "since": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        handle = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return status()
    with os.fdopen(handle, "w") as f:
        json.dump(record, f)
    return status()


def resume() -> Dict[str, Any]:
    path().unlink(missing_ok=True)
    return status()


def check(what: str = "New positions") -> None:
    now = status()
    if now["halted"]:
        raise HaltedError(f"{what} are halted: {now['reason']}. Resume from the desk or with "
                          "python -m trader.halt off")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m trader.halt", description="Stop all new positions.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("on").add_argument("reason", nargs="?", default="")
    sub.add_parser("off")
    sub.add_parser("status")
    args = parser.parse_args(argv)
    config.load_env()
    result = halt(args.reason, by="command line") if args.command == "on" else resume() if args.command == "off" else status()
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
