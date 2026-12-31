from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from trader import desk, newsbot
from trader.journal import Journal

NOW = datetime(2026, 9, 28, 15, 0, tzinfo=timezone.utc)


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "desk.db")


@pytest.fixture
def env(monkeypatch):
    # Starlette's TestClient always sends Host: testserver.
    monkeypatch.setattr(desk, "LOCAL_HOSTS", desk.LOCAL_HOSTS | {"testserver"})
    for name in ("DESK_TOKEN", "DESK_DEMO_MODE", "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "TYPESAFE_API_KEY",
                 "NEWSBOT_SYMBOLS", "NEWSBOT_EXECUTION", "ALPACA_TRADING_BASE_URL", "ALPACA_LIVE_TRADING"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def client_for(journal):
    return TestClient(desk.create_app(journal=journal, background=False))


def fake_account(monkeypatch, held=0.0, last=100.0):
    """An open market and an account with $10,000 in cash, for the ticket's checks."""
    monkeypatch.setattr(desk.alpaca, "account", lambda: {"equity": "10000", "cash": "10000"})
    monkeypatch.setattr(desk.alpaca, "positions", lambda: [{"symbol": "NVDA", "qty": str(held)}] if held else [])
    monkeypatch.setattr(desk.alpaca, "orders", lambda *a, **k: [])
    monkeypatch.setattr(desk.alpaca, "latest_price", lambda s: last)
    monkeypatch.setattr(desk.alpaca, "market_clock", lambda: {"is_open": True})


def bot_signal(journal, symbol="NVDA", signal="buy", blocked=None, order=False):
    record = {"news_id": 7, "headline": "Nvidia wins $5B contract", "published_at": "2026-09-28T14:59:30Z",
              "signal": signal, "reason": "p_bullish 0.91 >= 0.75", "probability": 0.91,
              "execution": "paper", "jev_ms": 280, "relevance": 0.97, "materiality": 0.8,
              "p_bullish": 0.91, "p_bearish": 0.02, "event_type": "product", "price": 120.0}
    if blocked:
        record["blocked"] = blocked
    if order:
        record.update(order_id="abc12345-order", qty=4)
    journal.log_event(newsbot.ORDER_EVENT if order else newsbot.SIGNAL_EVENT, tool="newsbot", symbol=symbol,
                      side="buy", quantity=4 if order else None, price=120.0,
                      detail=blocked or record["reason"], payload=record, now=NOW)


# --- pages and auth ---------------------------------------------------------------


def test_desk_page_and_assets_are_served(env, journal):
    with client_for(journal) as c:
        page = c.get("/desk")
        assert page.status_code == 200 and "desk-api.js" in page.text
        assert c.get("/static/js/desk.js").status_code == 200
        assert c.get("/static/js/desk-api.js").status_code == 200


def test_an_updated_desk_never_shows_with_old_styles_and_scripts(env, journal):
    """A browser that reused old scripts with the new page left HALT TRADING dead."""
    with client_for(journal) as c:
        for path in ("/desk", "/static/css/desk.css", "/static/js/desk.js", "/static/js/workbench.js"):
            assert c.get(path).headers["cache-control"] == "no-cache", path
        script = c.get("/static/js/desk.js")
        again = c.get("/static/js/desk.js", headers={"If-None-Match": script.headers["etag"]})
        assert again.status_code == 304 and again.headers["cache-control"] == "no-cache"  # unchanged: not sent again


def test_no_token_needed_by_default(env, journal):
    with client_for(journal) as c:
        assert c.get("/api/desk/auth").json() == {"auth_required": False}
        cfg = c.get("/api/desk/config").json()
        assert cfg["auth_required"] is False and cfg["watchlist"][0] == "SPY"
        assert cfg["newsbot"]["execution"] == "off"


def test_desk_token_is_enforced_on_api_and_socket(env, journal):
    env.setenv("DESK_TOKEN", "s3cret")
    with client_for(journal) as c:
        assert c.get("/api/desk/auth").json() == {"auth_required": True}
        assert c.get("/api/desk/config").status_code == 401
        assert c.get("/api/desk/config", headers={"Authorization": "Bearer nope"}).status_code == 401
        assert c.get("/api/desk/config", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        with pytest.raises(Exception):
            with c.websocket_connect("/ws/desk"):
                pass
        with c.websocket_connect("/ws/desk?token=s3cret") as ws:
            assert ws.receive_json()["type"] == "hello"


def test_main_refuses_public_bind_without_token(env, monkeypatch):
    monkeypatch.setattr(desk.config, "load_env", lambda *a, **k: None)
    env.setenv("DESK_HOST", "0.0.0.0")
    assert desk.main() == 2


# --- agent activity from the journal ----------------------------------------------


def test_bot_signals_orders_and_decisions_become_events(env, journal):
    bot_signal(journal, signal="none")
    bot_signal(journal, symbol="AMD", blocked="daily cap reached")
    bot_signal(journal, symbol="NVDA", order=True)
    journal.log_event(newsbot.FLATTEN_EVENT, tool="newsbot", detail="closed 1 positions", now=NOW)
    journal.log_event("order_blocked", symbol="TSLA", side="buy", detail="Review-only mode", now=NOW)
    journal.add_decision("NVDA", "buy", 120.0, confidence=0.91, thesis="[newsbot] product: Nvidia wins",
                         mode="newsbot-paper", now=NOW)
    journal.add_decision("AAPL", "pass", 200.0, thesis="No catalyst", mode="review", now=NOW)

    events = desk.recent_events(journal)
    by_type = {}
    for e in events:
        by_type.setdefault(e["type"], []).append(e)
    assert set(by_type) == {"news_skip", "news_signal", "order_submitted", "flatten", "guard", "decision"}
    order = by_type["order_submitted"][0]
    assert order["symbol"] == "NVDA" and "BOT BUY 4 @ 120.0" in order["message"] and "Jev 280ms" in order["message"]
    signal = order["data"]["signal"]
    assert signal["call"] == "BUY" and signal["stop"] == 118.8 and signal["target"] == 122.4
    assert signal["order_id"] == "abc12345-order"
    blocked = by_type["news_signal"][0]
    assert blocked["level"] == "warning" and "daily cap reached" in blocked["message"]
    sources = sorted(e["message"].split()[0] for e in by_type["decision"])
    assert sources == ["BOT", "CLAUDE"]


def test_newsbot_status_counts_today(env, journal):
    env.setenv("NEWSBOT_SYMBOLS", "auto")
    env.setenv("NEWSBOT_EXECUTION", "paper")
    bot_signal(journal, signal="none")
    bot_signal(journal, order=True)
    status = desk.newsbot_status(journal)
    assert status["execution"] == "paper" and status["universe"] == "auto"
    assert status["median_jev_ms"] == 280 and status["last_activity"]
    assert status["max_trades_per_day"] == 5


def test_hub_streams_only_new_journal_rows(env, journal):
    import asyncio

    bot_signal(journal, signal="none")
    hub = desk.Hub(journal)
    sent = []

    async def run():
        async def fake_broadcast(message):
            sent.append(message)

        hub.broadcast = fake_broadcast
        hub.last_event_id = journal.events(1)[0]["id"]
        assert await hub.poll_journal() == 0
        bot_signal(journal, order=True)
        journal.add_decision("NVDA", "buy", 120.0, thesis="[newsbot] x", mode="newsbot-paper", now=NOW)
        assert await hub.poll_journal() == 2
        assert await hub.poll_journal() == 0

    asyncio.run(run())
    assert [m["data"]["type"] for m in sent] == ["order_submitted", "decision"]


def test_websocket_hello_and_watch(env, journal, monkeypatch):
    bot_signal(journal, order=True)
    app = desk.create_app(journal=journal, background=False)
    app.state.hub.last_quotes["NVDA"] = {"last": 121.0}
    with TestClient(app) as c, c.websocket_connect("/ws/desk") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "hello"
        assert hello["data"]["events"][0]["type"] == "order_submitted"
        assert hello["data"]["newsbot"]["orders_today"] >= 0
        ws.send_text(json.dumps({"type": "watch", "symbols": ["nvda", "bad sym"]}))
        assert ws.receive_json() == {"type": "quotes", "data": {"NVDA": {"last": 121.0}}}
        ws.send_text(json.dumps({"type": "ping"}))
        assert ws.receive_json() == {"type": "pong"}


def autopilot_buy(journal, now, order_id="bc924a55"):
    journal.add_decision("SPCX", "buy", 149.78, thesis="[autopilot] technical: x", mode="autopilot-paper", now=now)
    journal.log_event("autopilot_order", tool="autopilot", symbol="SPCX", side="buy", quantity=17,
                      detail=f"paper BUY 17 SPCX order {order_id}", now=now)


def test_an_autopilot_order_is_listed_once_when_the_page_opens(env, journal):
    """It is in the live feed and in the journal; one from before a restart only in the journal."""
    now = datetime.now(timezone.utc)
    autopilot_buy(journal, now - timedelta(hours=2), "earlier1")
    app = desk.create_app(journal=journal, background=False)
    app.state.hub.system_event("desk started")
    autopilot_buy(journal, now + timedelta(seconds=5))
    for kind, message in (("decision", "SPCX: BUY 17 (55% conf) via technical"),
                          ("order_submitted", "AUTO paper BUY 17 SPCX order bc924a55")):
        app.state.hub.publish({"id": kind, "type": kind, "symbol": "SPCX", "level": "info", "message": message,
                               "timestamp": (now + timedelta(seconds=5)).isoformat(timespec="seconds"), "data": {}})
    bot_signal(journal, order=True)  # the news bot's own orders come only from the journal
    with TestClient(app) as c, c.websocket_connect("/ws/desk") as ws:
        events = ws.receive_json()["data"]["events"]
    messages = [e["message"] for e in events if e["symbol"] == "SPCX"]
    assert sum("bc924a55" in m for m in messages) == 1 and sum("earlier1" in m for m in messages) == 1
    assert sum(e["type"] == "decision" and e["symbol"] == "SPCX" for e in events) == 2
    assert any(e["message"].startswith("BOT BUY") for e in events)


def test_the_blotter_gets_the_stop_price(env, monkeypatch):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setattr(desk.alpaca, "account", lambda: {"equity": "100000", "last_equity": "100000"})
    monkeypatch.setattr(desk.alpaca, "positions", lambda: [])
    monkeypatch.setattr(desk.alpaca, "market_clock", lambda: {})
    monkeypatch.setattr(desk.alpaca, "orders", lambda *a, **k: [
        {"id": "sl", "symbol": "SPCX", "side": "sell", "status": "held", "type": "stop", "stop_price": "147.12"}])
    [order] = desk.account_snapshot()["orders"]
    assert order["stop_price"] == 147.12 and order["limit_price"] is None


def test_the_blotter_names_an_options_spread(env, monkeypatch):
    """Alpaca gives a multi-leg order no symbol or side of its own, only its legs."""
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setattr(desk.alpaca, "account", lambda: {"equity": "100000", "last_equity": "100000"})
    monkeypatch.setattr(desk.alpaca, "positions", lambda: [])
    monkeypatch.setattr(desk.alpaca, "market_clock", lambda: {})
    monkeypatch.setattr(desk.alpaca, "orders", lambda *a, **k: [
        {"id": "sp", "client_order_id": "options-1", "symbol": "", "side": "", "order_class": "mleg", "status": "new", "legs": [
            {"symbol": "KO270129C00094000", "side": "buy"}, {"symbol": "KO270129C00095000", "side": "sell"}]},
        {"id": "x", "symbol": "", "side": "", "order_class": "mleg", "status": "new", "legs": None}])
    named, unnamed = desk.account_snapshot()["orders"]
    assert (named["symbol"], named["side"]) == ("KO", "spread")
    assert (unnamed["symbol"], unnamed["side"]) == ("OPTIONS", "spread")


# --- JUDGE ----------------------------------------------------------------------------


def _recent(hours_ago: float) -> str:
    """A timestamp relative to the wall clock.

    JUDGE reads the real clock, so fixtures must be relative: a hard-coded date
    silently ages past JUDGE_MAX_AGE_HOURS and the test starts failing on a day
    nobody touched the code.
    """
    return (datetime.now(timezone.utc) - timedelta(hours=hours_ago)).isoformat(timespec="seconds")


def test_judge_applies_the_bot_rules_to_recent_headlines(env, journal, monkeypatch):
    env.setenv("TYPESAFE_API_KEY", "t")
    articles = [
        {"title": "Nvidia wins $5B contract", "publishedAt": _recent(2), "url": "u1"},
        {"title": "10 stocks to watch", "publishedAt": _recent(3), "url": "u2"},
    ]
    judgments = {
        "Nvidia wins $5B contract": {"relevance": 0.97, "materiality": 0.8, "p_bullish": 0.9,
                                     "p_bearish": 0.02, "event_type": "product"},
        "10 stocks to watch": {"relevance": 0.2, "materiality": 0.1, "p_bullish": 0.5,
                               "p_bearish": 0.1, "event_type": "none"},
    }
    monkeypatch.setattr(desk, "get_news_articles", lambda s: articles)
    monkeypatch.setattr(desk.jev_news, "judge_headline", lambda s, a: judgments[a["title"]])
    monkeypatch.setattr(desk.market_feed, "get_quotes", lambda syms: {"NVDA": {"last": 100.0}})
    with client_for(journal) as c:
        res = c.post("/api/desk/judge/nvda").json()
    assert res["call"] == "BUY" and res["probability"] == 0.9
    assert res["price"] == 100.0 and res["stop"] == 99.0 and res["target"] == 102.0
    assert [h["action"] for h in res["headlines"]] == ["buy", "none"]
    assert "relevance" in res["headlines"][1]["reason"]


def test_judge_needs_jev(env, journal):
    with client_for(journal) as c:
        res = c.post("/api/desk/judge/NVDA")
    assert res.status_code == 400 and "TYPESAFE_API_KEY" in res.json()["detail"]


@pytest.mark.parametrize(
    "published, hours_after, expected",
    [
        ("2026-09-28T10:00:00Z", 2, "buy"),     # inside JUDGE_MAX_AGE_HOURS
        ("2026-09-28T10:00:00Z", 23, "buy"),    # still inside, just
        ("2026-09-28T10:00:00Z", 25, "none"),   # past the 24h judge window
        ("2026-09-28T10:00:00Z", 24 * 14, "none"),
    ],
)
def test_judge_headline_age_is_measured_against_an_injected_clock(
    env, monkeypatch, published, hours_after, expected
):
    """judge_symbol takes `now`, so the age rule is testable against a fixed clock.

    Before this seam existed the only coverage ran on the wall clock against a
    hard-coded fixture date, so the suite went red once that date aged out.
    """
    env.setenv("TYPESAFE_API_KEY", "t")
    article = {"title": "Nvidia wins $5B contract", "publishedAt": published, "url": "u1"}
    monkeypatch.setattr(desk, "get_news_articles", lambda s: [article])
    monkeypatch.setattr(
        desk.jev_news, "judge_headline",
        lambda s, a: {"relevance": 0.97, "materiality": 0.8, "p_bullish": 0.9,
                      "p_bearish": 0.02, "event_type": "product"},
    )
    monkeypatch.setattr(desk.market_feed, "get_quotes", lambda syms: {"NVDA": {"last": 100.0}})

    now = datetime.fromisoformat(published.replace("Z", "+00:00")) + timedelta(hours=hours_after)
    result = desk.judge_symbol("NVDA", now=now)

    assert result["headlines"][0]["action"] == expected
    assert result["call"] == ("BUY" if expected == "buy" else "NONE")


# --- manual paper ticket ----------------------------------------------------------------


def test_manual_order_is_paper_only_and_journaled(env, journal, monkeypatch):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    sent = []
    fake_account(monkeypatch)
    monkeypatch.setattr(desk.alpaca, "submit_order", lambda p: sent.append(p) or {"id": "o-123456789", "status": "accepted"})
    with client_for(journal) as c:
        res = c.post("/api/desk/orders", json={"symbol": "nvda", "side": "BUY", "qty": 3}).json()
        assert res["submitted"] is True
        assert sent[0]["symbol"] == "NVDA" and sent[0]["side"] == "buy" and sent[0]["qty"] == "3"
        assert sent[0]["client_order_id"].startswith("desk-")
        event = journal.events(1)[0]
        assert event["kind"] == desk.DESK_ORDER_EVENT and event["quantity"] == 3
        assert desk.journal_event(event)["message"].startswith("MANUAL BUY 3")

        env.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
        refused = c.post("/api/desk/orders", json={"symbol": "NVDA", "side": "buy", "qty": 1})
        assert refused.status_code == 400 and "usable" in refused.json()["detail"]
        assert len(sent) == 1


def test_manual_order_rejection_is_reported_and_journaled(env, journal, monkeypatch):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")

    def reject(payload):
        raise RuntimeError("insufficient buying power")

    fake_account(monkeypatch, held=1)
    monkeypatch.setattr(desk.alpaca, "submit_order", reject)
    with client_for(journal) as c:
        res = c.post("/api/desk/orders", json={"symbol": "NVDA", "side": "sell", "qty": 1}).json()
    assert res == {"submitted": False, "skipped_reason": "insufficient buying power"}
    assert desk.journal_event(journal.events(1)[0])["type"] == "order_failed"


@pytest.mark.parametrize("body", [
    {"symbol": "NVDA", "side": "hold", "qty": 1},
    {"symbol": "NVDA", "side": "buy", "qty": 0},
    {"symbol": "", "side": "buy", "qty": 1},
])
def test_manual_order_validation(env, journal, body):
    with client_for(journal) as c:
        assert c.post("/api/desk/orders", json=body).status_code == 422


# --- account ------------------------------------------------------------------------------


def test_account_snapshot_marks_order_origin(env, monkeypatch):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setattr(desk.alpaca, "account", lambda: {"equity": "10100", "last_equity": "10000",
                                                         "buying_power": "20000", "cash": "5000"})
    monkeypatch.setattr(desk.alpaca, "positions", lambda: [{"symbol": "NVDA", "qty": "4", "unrealized_plpc": "0.012"}])
    monkeypatch.setattr(desk.alpaca, "orders", lambda limit: [
        {"id": "1", "client_order_id": "newsbot-x", "symbol": "NVDA", "status": "filled"},
        {"id": "2", "client_order_id": "desk-y", "symbol": "AMD", "status": "new"},
        {"id": "3", "client_order_id": "autopilot-z", "symbol": "TSLA", "status": "new"},
    ])
    monkeypatch.setattr(desk.alpaca, "market_clock", lambda: {"is_open": True})
    snap = desk.account_snapshot()
    assert snap["connected"] and snap["account"]["day_pl"] == 100.0
    assert snap["positions"][0]["unrealized_plpc"] == pytest.approx(1.2)
    assert [o["origin"] for o in snap["orders"]] == ["bot", "desk", "autopilot"]


def test_account_snapshot_refuses_live_endpoint_without_opt_in(env):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    env.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    snap = desk.account_snapshot()
    assert snap["connected"] is False and "not a usable" in snap["message"]


# --- analysis, autopilot, portfolios, pause ----------------------------------------------


def fake_analysis(symbol="NVDA", rec="BUY", qty=5):
    return {"symbol": symbol, "timestamp": NOW.isoformat(), "recommendation": rec, "quantity": qty,
            "confidence": 0.7, "primary_strategy": "technical", "current_price": 100.0,
            "all_signals": {}, "risk_parameters": {"stop_loss": 96.0, "take_profit": 106.0}}


def test_analyze_uses_portfolio_capital_and_streams_a_decision(env, journal, monkeypatch):
    calls = []

    def analyze(symbol, capital, held, capital_source):
        calls.append((symbol, capital, held, capital_source))
        return fake_analysis(symbol)

    monkeypatch.setattr(desk.analysis, "analyze", analyze)
    app = desk.create_app(journal=journal, background=False)
    with TestClient(app) as c:
        c.post("/api/desk/portfolios", json={"name": "fast", "cash": 2000})
        res = c.post("/api/desk/analyze/nvda?portfolio=fast").json()
        assert res["recommendation"] == "BUY"
        assert calls == [("NVDA", 2000, 0.0, "portfolio fast")]
        assert c.post("/api/desk/analyze/nvda?portfolio=nope").status_code == 404
        assert c.post("/api/desk/analyze/nvda?portfolio=alpaca").status_code == 400
        assert c.post("/api/desk/analyze/bad sym").status_code == 400
        with c.websocket_connect("/ws/desk") as ws:
            hello = ws.receive_json()["data"]
            assert hello["events"][0]["type"] == "decision" and hello["events"][0]["data"]["quantity"] == 5
            assert hello["portfolios"] == ["default", "fast"]
            assert hello["autopilot"]["running"] is False


def test_portfolio_crud_and_manual_fills(env, journal):
    app = desk.create_app(journal=journal, background=False)
    app.state.hub.remember({"NVDA": {"last": 100.0}})
    with TestClient(app) as c:
        assert [p["name"] for p in c.get("/api/desk/portfolios").json()] == ["default"]
        assert c.post("/api/desk/portfolios", json={"name": "swing", "cash": 1000}).json()["equity"] == 1000
        assert c.post("/api/desk/portfolios", json={"name": "swing", "cash": 1000}).status_code == 400
        res = c.post("/api/desk/orders", json={"symbol": "NVDA", "side": "buy", "qty": 4,
                                               "destination": "swing"}).json()
        assert res["submitted"] and res["fill"]["cash"] == 600
        view = c.get("/api/desk/portfolios/swing").json()
        assert view["positions"][0]["qty"] == 4 and view["fills"][0]["source"] == "desk"
        too_much = c.post("/api/desk/orders", json={"symbol": "NVDA", "side": "buy", "qty": 40,
                                                    "destination": "swing"}).json()
        assert too_much["submitted"] is False and "Not enough cash" in too_much["skipped_reason"]
        assert journal.events(1)[0]["kind"] == desk.DESK_ORDER_EVENT
        assert c.delete("/api/desk/portfolios/swing").json() == {"deleted": "swing"}
        assert c.get("/api/desk/portfolios/swing").status_code == 404


def test_autopilot_start_status_stop(env, journal, monkeypatch):
    monkeypatch.setattr(desk.analysis, "analyze", lambda *a, **k: fake_analysis(rec="HOLD", qty=0))
    with client_for(journal) as c:
        bad = c.post("/api/desk/autopilot", json={"symbols": ["NVDA"], "interval_seconds": 10, "mode": "signals"})
        assert bad.status_code == 422
        unknown = c.post("/api/desk/autopilot", json={"symbols": ["NVDA"], "interval_seconds": 60, "mode": "real"})
        assert unknown.status_code == 422
        missing = c.post("/api/desk/autopilot", json={"symbols": ["NVDA"], "interval_seconds": 60,
                                                      "mode": "record", "portfolio": "nope"})
        assert missing.status_code == 400
        started = c.post("/api/desk/autopilot", json={"symbols": ["nvda"], "interval_seconds": 300,
                                                      "mode": "signals"}).json()
        assert started["running"] and started["config"]["symbols"] == ["NVDA"]
        assert c.get("/api/desk/autopilot").json()["running"]
        assert c.delete("/api/desk/autopilot").json()["running"] is False


def test_newsbot_pause_from_the_desk(env, journal, tmp_path):
    env.setenv("TRADER_JOURNAL_PATH", str(tmp_path / "desk.db"))
    with client_for(journal) as c:
        assert c.post("/api/desk/newsbot/pause", json={"paused": True}).json()["paused"] is True
        assert newsbot.is_paused()
        assert c.get("/api/desk/newsbot").json()["paused"] is True
        assert c.post("/api/desk/newsbot/pause", json={"paused": False}).json()["paused"] is False
        assert not newsbot.is_paused()


def test_autopilot_rows_are_not_streamed_twice(env, journal):
    import asyncio

    hub = desk.Hub(journal)
    sent = []

    async def run():
        async def fake_broadcast(message):
            sent.append(message)

        hub.broadcast = fake_broadcast
        journal.log_event(desk.autotrader.ORDER_EVENT, tool="autopilot", symbol="NVDA", detail="x", now=NOW)
        journal.add_decision("NVDA", "buy", 100.0, thesis="[autopilot] t", mode="autopilot-paper", now=NOW)
        assert await hub.poll_journal() == 0

    asyncio.run(run())
    assert sent == []
    row = journal.events(1)[0]
    assert desk.journal_event(row)["message"].startswith("AUTO")
    assert desk.decision_event(journal.decisions(1)[0])["message"].startswith("AUTO BUY")


def test_live_account_orders_need_explicit_confirmation(env, journal, monkeypatch):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    env.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    env.setenv("ALPACA_LIVE_TRADING", "true")
    sent = []
    fake_account(monkeypatch)
    monkeypatch.setattr(desk.alpaca, "submit_order", lambda p: sent.append(p) or {"id": "live-1234567", "status": "accepted"})
    with client_for(journal) as c:
        cfg = c.get("/api/desk/config").json()
        assert cfg["account_mode"] == "live" and cfg["live_limits"]["max_order_usd"] == 500
        body = {"symbol": "NVDA", "side": "buy", "qty": 1}
        unconfirmed = c.post("/api/desk/orders", json=body)
        assert unconfirmed.status_code == 400 and "LIVE" in unconfirmed.json()["detail"] and sent == []
        assert c.post("/api/desk/orders", json={**body, "confirm_live": True}).json()["submitted"] is True
        assert len(sent) == 1
        event = journal.events(1)[0]
        assert event["detail"].startswith("LIVE ") and '"account": "live"' in event["payload"]
        # The autopilot's broker modes stay paper: it refuses to start on a live account.
        refused = c.post("/api/desk/autopilot", json={"symbols": ["NVDA"], "interval_seconds": 60, "mode": "paper"})
        assert refused.status_code == 400


def test_live_autopilot_needs_confirmation(env, journal, monkeypatch):
    env.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    env.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setattr(desk.analysis, "analyze", lambda *a, **k: fake_analysis(rec="HOLD", qty=0))
    body = {"symbols": ["NVDA"], "interval_seconds": 300, "mode": "live"}
    with client_for(journal) as c:
        refused = c.post("/api/desk/autopilot", json=body)
        assert refused.status_code == 400 and "REAL MONEY" in refused.json()["detail"]
        started = c.post("/api/desk/autopilot", json={**body, "confirm_live": True}).json()
        assert started["running"] and started["config"]["mode"] == "live"
        assert c.delete("/api/desk/autopilot").json()["running"] is False
    env.delenv("ALPACA_LIVE_TRADING")
    with client_for(journal) as c:  # without the opt-in the account is unusable: live refuses
        assert c.post("/api/desk/autopilot", json={**body, "confirm_live": True}).status_code == 400


# --- agents the desk starts on its own -------------------------------------------------


class SpyProcess:
    def __init__(self):
        self.running, self.starts, self.stops = False, 0, 0

    def start(self):
        self.running, self.starts = True, self.starts + 1
        return self.status()

    def stop(self):
        self.running, self.stops = False, self.stops + 1
        return self.status()

    def status(self):
        return {"managed": self.starts > 0, "running": self.running, "pid": 42 if self.running else None,
                "restarts": 0, "last_exit": None, "restart_at": None, "error": None, "log": "x"}

    async def watch(self):
        return None


def agents_app(journal, spy):
    return desk.create_app(journal=journal, background=False, start_agents=True, newsbot_process=spy)


def test_demo_mode_never_sends_an_order_to_alpaca(env, journal, monkeypatch):
    for name, value in (("DESK_DEMO_MODE", "true"), ("ALPACA_API_KEY", "k"), ("ALPACA_SECRET_KEY", "s")):
        env.setenv(name, value)
    sent = []
    monkeypatch.setattr(desk.alpaca, "submit_order", lambda p: sent.append(p) or {"id": "x"})
    with TestClient(desk.create_app(journal=journal, background=False)) as c:
        body = {"symbol": "NVDA", "side": "buy", "qty": 1}
        refused = c.post("/api/desk/orders", json={**body, "confirm_live": True})
        assert refused.status_code == 400 and "simulated" in refused.json()["detail"]
        pilot = c.post("/api/desk/autopilot", json={"symbols": ["NVDA"], "interval_seconds": 60, "mode": "paper"})
        assert pilot.status_code == 400 and "simulated" in pilot.json()["detail"]
        assert c.post("/api/desk/orders", json={**body, "destination": "default"}).json()["submitted"]
    assert sent == []


def test_agent_settings_defaults_and_env(env):
    for name in ("DESK_START_NEWSBOT", "DESK_AUTOPILOT_MODE", "DESK_AUTOPILOT_SYMBOLS",
                 "DESK_AUTOPILOT_INTERVAL_SECONDS", "DESK_AUTOPILOT_PORTFOLIO"):
        env.delenv(name, raising=False)
    s = desk.agent_settings()
    assert s.start_newsbot and s.autopilot_mode == "signals" and s.autopilot_symbols == ("AUTO",)
    env.setenv("DESK_START_NEWSBOT", "false")
    env.setenv("DESK_AUTOPILOT_MODE", "paper")
    env.setenv("DESK_AUTOPILOT_SYMBOLS", "nvda, tsla")
    s = desk.agent_settings()
    assert not s.start_newsbot and s.autopilot_mode == "paper" and s.autopilot_symbols == ("NVDA", "TSLA")
    env.setenv("DESK_AUTOPILOT_MODE", "yolo")
    assert desk.agent_settings().autopilot_mode == "off"


def test_desk_starts_the_agents_on_its_own(env, journal, monkeypatch):
    env.setenv("ALPACA_API_KEY", "k")
    env.setenv("ALPACA_SECRET_KEY", "s")
    env.setenv("TYPESAFE_API_KEY", "t")
    env.setenv("DESK_AUTOPILOT_MODE", "signals")
    env.delenv("DESK_START_NEWSBOT", raising=False)
    env.delenv("DESK_AUTOPILOT_SYMBOLS", raising=False)
    monkeypatch.setattr(desk.autotrader, "load_universe", lambda: ["NVDA"])
    monkeypatch.setattr(desk.analysis, "analyze", lambda *a, **k: fake_analysis(rec="HOLD", qty=0))
    spy = SpyProcess()
    with TestClient(agents_app(journal, spy)) as c:
        assert spy.starts == 1
        pilot = c.get("/api/desk/autopilot").json()
        assert pilot["running"] and pilot["config"]["symbols"] == ["AUTO"] and pilot["config"]["mode"] == "signals"
        assert c.get("/api/desk/newsbot").json()["process"]["running"] is True
    assert spy.stops == 1  # the desk stops the bot when it shuts down


def test_desk_reports_why_an_agent_did_not_start(env, journal):
    env.setenv("DESK_AUTOPILOT_MODE", "paper")
    env.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")  # live host without the opt-in
    spy = SpyProcess()
    app = agents_app(journal, spy)
    with TestClient(app) as c:
        assert spy.starts == 0  # no keys
        messages = [e["message"] for e in app.state.hub.live_events]
        assert any("News bot not started: ALPACA_API_KEY" in m for m in messages)
        assert any(m.startswith("Autopilot not started (paper)") for m in messages)
        assert c.get("/api/desk/autopilot").json()["running"] is False


def test_newsbot_process_start_stop_endpoint(env, journal):
    spy = SpyProcess()
    app = desk.create_app(journal=journal, background=False, newsbot_process=spy)
    with TestClient(app) as c:
        refused = c.post("/api/desk/newsbot/process", json={"run": True})
        assert refused.status_code == 400 and "ALPACA_API_KEY" in refused.json()["detail"]
        env.setenv("ALPACA_API_KEY", "k")
        env.setenv("ALPACA_SECRET_KEY", "s")
        env.setenv("TYPESAFE_API_KEY", "t")
        assert c.post("/api/desk/newsbot/process", json={"run": True}).json()["process"]["running"] is True
        env.setattr(desk.alpaca, "owned_positions", lambda prefix: {"AMD": {"qty": 3}} if prefix == "newsbot-" else {})
        assert c.post("/api/desk/newsbot/process", json={"run": False}).json()["process"]["running"] is False
    assert spy.starts == 1
    assert any("News bot stopped from the desk. Still open: AMD" in e["message"] for e in app.state.hub.live_events)


def test_the_demo_command_wins_over_the_env_file(monkeypatch):
    import uvicorn

    monkeypatch.setenv("DESK_DEMO_MODE", "false")
    monkeypatch.setattr(desk.config, "load_env", lambda: desk.os.environ.update(DESK_DEMO_MODE="false"))
    seen = []
    monkeypatch.setattr(desk, "create_app", lambda: seen.append(desk.market_feed.demo_mode_enabled()))
    monkeypatch.setattr(uvicorn, "run", lambda *a, **k: None)
    assert desk.main(("demo",)) == 0 and desk.main(()) == 0
    assert seen == [True, False]


def test_the_autopilots_sale_before_the_close_is_still_shown_after_a_restart(env, journal):
    journal.log_event(desk.autotrader.FLATTEN_EVENT, tool="autopilot", detail="closed 2 autopilot positions", now=NOW)
    [event] = desk.recent_events(journal)
    assert (event["type"], event["message"]) == ("flatten", "AUTO closed 2 autopilot positions")
    assert desk.is_autopilot_row(journal.events(1)[0]), "it streams this live, so the journal's copy is not sent as well"


@pytest.mark.parametrize("value", ["fast", "2,5", "nan", "inf"])
def test_an_interval_that_cannot_be_used_does_not_stop_the_prices(env, value):
    env.setenv("DESK_QUOTE_INTERVAL", value)
    env.setenv("DESK_ACCOUNT_INTERVAL", value)
    assert desk.quote_interval_seconds() == 10 and desk.account_interval_seconds() == 10
    env.setenv("DESK_QUOTE_INTERVAL", "0.1")
    env.setenv("DESK_ACCOUNT_INTERVAL", "30")
    assert desk.quote_interval_seconds() == 1 and desk.account_interval_seconds() == 30


def test_a_wrong_news_bot_setting_is_logged_once_with_its_name(env, caplog):
    env.setenv("NEWSBOT_ORDER_USD", "lots")
    for _ in range(3):
        assert desk.bot_settings() is None
    assert caplog.text.count("NEWSBOT_ORDER_USD must be a number, got 'lots'") == 1
    env.setenv("NEWSBOT_ORDER_USD", "500")
    assert desk.bot_settings().order_usd == 500


def test_service_unit_runs_the_desk_and_restarts_it():
    unit = desk.service_unit("/home/me/proj/.venv/bin/python", desk.Path("/home/me/proj"))
    assert 'ExecStart="/home/me/proj/.venv/bin/python" -m trader.desk' in unit   # quoted: a path can hold spaces
    assert "WorkingDirectory=/home/me/proj" in unit and "Restart=always" in unit
