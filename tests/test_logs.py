"""The desk keeps a log file, says what happened in it, and never writes a key to it."""

import asyncio
import logging

import pytest
import requests
import uvicorn

from trader import config, desk, logs, newsbot, supervisor
from trader.journal import Journal

KEY = "k3y/with+odd=chars"


@pytest.fixture
def folder(monkeypatch):
    monkeypatch.setattr(config, "load_env", lambda: None)
    for name in ("DESK_TOKEN", "DESK_HOST", "DESK_PORT", "DESK_DEMO_MODE", "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "DESK_AUTOPILOT_MODE"):
        monkeypatch.delenv(name, raising=False)
    return config.log_dir()


def text(path):
    for handler in logging.getLogger().handlers:
        handler.flush()
    return path.read_text(encoding="utf-8")


def test_the_desk_writes_its_log_and_uvicorns_errors_to_logs(folder, monkeypatch, capsys):
    def serve(app, **settings):
        uvicorn.Config(app, **settings).configure_logging()
        logging.getLogger("uvicorn.error").error("Exception in ASGI application")
    monkeypatch.setattr(desk, "create_app", lambda: None)
    monkeypatch.setattr(uvicorn, "run", serve)
    assert desk.main(()) == 0 and desk.main(("demo",)) == 0
    real, demo = text(folder / "desk.log"), text(folder / "desk-demo.log")
    assert "Starting on Python" in real and "Exception in ASGI application" in real and "demo mode" not in real
    assert "demo mode" in demo
    assert f"Log: {folder / 'desk.log'}" in capsys.readouterr().out


def test_a_desk_that_cannot_start_says_why_in_its_log(folder, monkeypatch):
    monkeypatch.setattr(desk, "create_app", lambda: (_ for _ in ()).throw(ValueError("AUTOPILOT_MIN_PRICE must be a finite number")))
    assert desk.main(()) == 1
    assert "The desk stopped" in text(folder / "desk.log") and "AUTOPILOT_MIN_PRICE must be" in text(folder / "desk.log")
    monkeypatch.setenv("DESK_PORT", "eight")
    assert desk.main(()) == 2 and "DESK_PORT must be a whole number" in text(folder / "desk.log")


def test_a_folder_that_cannot_be_written_does_not_stop_the_desk(folder, capsys):
    folder.write_text("a file where the folder should be")
    assert logs.setup("desk.log") is None
    assert "No log file is kept" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["NEWS_API_KEY", "ALPACA_SECRET_KEY", "TYPESAFE_API_KEY", "ANTHROPIC_API_KEY", "DESK_TOKEN"])
def test_no_key_reaches_the_terminal_or_the_file(folder, monkeypatch, capsys, name):
    monkeypatch.setenv(name, KEY)
    path = logs.setup("desk.log")
    address = requests.Request("GET", "https://example.com/v2", params={"apiKey": KEY}).prepare().url
    logging.getLogger("trader.x").warning("failed: %s and %s", KEY, address)
    try:
        raise requests.HTTPError(f"429 Client Error for url: {address}")
    except requests.HTTPError:
        logging.getLogger("trader.x").exception("in a traceback")
    for seen in (text(path), capsys.readouterr().err):
        assert "in a traceback" in seen and "***" in seen
        assert KEY not in seen and address.split("apiKey=")[1] not in seen


def test_orders_and_problems_on_the_screen_are_in_the_log(folder, tmp_path):
    path = logs.setup("desk.log")
    hub = desk.Hub(Journal(tmp_path / "desk.db"))
    hub.publish({"type": "order_submitted", "level": "success", "symbol": "NVDA", "message": "AUTO paper BUY 5 NVDA"})
    hub.publish({"type": "order_failed", "level": "error", "symbol": "AMD", "message": "refused\n2026-12-31 INFO forged line"})
    hub.publish({"type": "strategy_signal", "level": "info", "symbol": "AMD", "message": "Technical: HOLD"})
    hub.journal.log_event("autopilot_order", symbol="F", detail="AUTO order", payload={})
    hub.journal.log_event(newsbot.FLATTEN_EVENT, detail="closed 2 positions")
    asyncio.run(hub.poll_journal())
    lines = text(path).splitlines()
    assert len(lines) == 3, lines     # the autopilot's row was already published live
    assert "INFO trader.activity: NVDA: AUTO paper BUY 5 NVDA" in lines[0]
    assert "ERROR trader.activity: AMD: refused 2026-12-31 INFO forged line" in lines[1]
    assert "Flatten: closed 2 positions" in lines[2]


def test_a_warning_that_keeps_coming_back_is_written_once_with_its_count(folder, monkeypatch, capsys):
    clock = {"now": 9000.0}
    monkeypatch.setattr(logs.time, "monotonic", lambda: clock["now"])
    path = logs.setup("desk.log")
    feed, activity = logging.getLogger("trader.market_feed"), logging.getLogger("trader.activity")
    for n in range(100):
        feed.warning("Alpaca HTTP 503 [request %s]", n)
        activity.error("NVDA: order refused")
    feed.warning("something else")
    clock["now"] += 601
    feed.warning("Alpaca HTTP 503 [request 100]")
    for seen in (text(path), capsys.readouterr().err):
        assert seen.count("Alpaca HTTP 503") == 2 and "[request 100] (and 99 more times" in seen
        assert seen.count("something else") == 1 and seen.count("order refused") == 100


def test_the_news_bots_log_is_in_the_same_folder_and_starts_afresh_when_large(folder, monkeypatch):
    class Proc:
        pid = 1

        def poll(self):
            return None
    monkeypatch.setattr(logs, "MAX_BYTES", 100)
    bot = supervisor.NewsbotProcess(popen=lambda *a, **k: Proc())
    assert bot.log_path == folder / "newsbot.log"
    folder.mkdir(parents=True)
    bot.log_path.write_text("x" * 100)
    bot.start()
    assert (folder / "newsbot.log.1").read_text() == "x" * 100
    assert "starting: news bot" in bot.log_path.read_text() and "xxx" not in bot.log_path.read_text()
