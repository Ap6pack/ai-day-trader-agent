"""
The desk's log: everything it prints is also kept in logs/desk.log.

Demo mode writes logs/desk-demo.log, and the news bot's own output is in logs/newsbot.log.
Files start afresh at 5 MB, so they never fill the disk. The values of keys and tokens are
masked in the terminal and in the files, whichever library put them in a message. A warning
that keeps coming back is written once every ten minutes, with how often it came.
TRADER_LOG_DIR moves the folder.
"""

from __future__ import annotations

import logging
import re
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import quote, quote_plus

from trader import config

logger = logging.getLogger("trader.logs")

FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
MAX_BYTES, BACKUPS = 5_000_000, 3
SECRETS = ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_KEY_ID", "ALPACA_SECRET", "TYPESAFE_API_KEY",
           "NEWS_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "DESK_TOKEN")
SHORTEST_SECRET = 6     # masking anything shorter would garble ordinary words
QUIET = ("httpx", "httpx2", "trader.news_sources")   # a line for every request: only their warnings are kept

REPEAT_SECONDS = 600

_handlers: List[logging.Handler] = []


def mask(text: str) -> str:
    values = {v for v in map(config.secret, SECRETS) if v and len(v) >= SHORTEST_SECRET}
    for value in sorted(values, key=len, reverse=True):
        for form in {value, quote(value, safe=""), quote_plus(value)}:     # also as it looks inside a web address
            text = text.replace(form, "***")
    return text


class Masked(logging.Formatter):
    """Masks the finished text, so tracebacks are covered too."""

    def format(self, record: logging.LogRecord) -> str:
        text = mask(super().format(record))
        repeats = getattr(record, "repeats", 0)
        return f"{text} (and {repeats} more times since this was last written)" if repeats else text


class Repeats(logging.Filter):
    """Prices are polled every two seconds: without this, one hour of trouble buries everything else.

    What the desk shows on screen (trader.activity: orders, refusals) is always written."""

    def __init__(self) -> None:
        super().__init__()
        self._seen: Dict[Any, List[float]] = {}     # message: [written at, left out since]

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING or record.name == "trader.activity":
            return True
        key = (record.name, re.sub(r"\[request [^\]]*\]", "", record.getMessage()))     # Alpaca's request ids always differ
        now = time.monotonic()
        last = self._seen.get(key)
        if last and now - last[0] < REPEAT_SECONDS:
            last[1] += 1
            return False
        if len(self._seen) > 500:
            self._seen.clear()
        self._seen[key] = [now, 0]
        record.repeats = int(last[1]) if last else 0
        return True


def setup(filename: Optional[str] = None) -> Optional[Path]:
    """Log to the terminal and, given a name, to that file in the log folder. Returns the file.

    A folder that cannot be written is reported and never stops the program."""
    close()
    handlers: List[logging.Handler] = [logging.StreamHandler()]
    path, problem = None, None
    if filename:
        path = config.log_dir() / filename
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handlers.append(RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8"))
        except OSError as exc:
            path, problem = None, exc
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in handlers:
        handler.setFormatter(Masked(FORMAT))
        handler.addFilter(Repeats())
        root.addHandler(handler)
        _handlers.append(handler)
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.WARNING)
    if problem:
        logger.error("No log file is kept, only this output: %s", problem)
    return path


def close() -> None:
    while _handlers:
        handler = _handlers.pop()
        logging.getLogger().removeHandler(handler)
        handler.close()
    for name in QUIET:
        logging.getLogger(name).setLevel(logging.NOTSET)


def rotate(path: Path) -> None:
    """For a file another program writes to: move a large one aside before it is opened again."""
    try:
        if path.stat().st_size >= MAX_BYTES:
            path.replace(path.with_name(path.name + ".1"))
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not start a new %s: %s", path.name, exc)
