"""The desk's scanner, backtester, options, alerts, results, proposals, copilot and halt routes."""

import time

import pytest
from fastapi.testclient import TestClient

from trader import alpaca, copilot, desk, halt, market_feed, proposals, workbench
from trader.journal import Journal

from tests.test_desk import fake_account


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "desk.db")


@pytest.fixture
def demo(monkeypatch, journal):
    monkeypatch.setattr(desk, "LOCAL_HOSTS", desk.LOCAL_HOSTS | {"testserver"})
    for name in ("DESK_TOKEN", "ALPACA_API_KEY", "ALPACA_SECRET_KEY", "ALPACA_TRADING_BASE_URL", "ALPACA_LIVE_TRADING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    app = desk.create_app(journal=journal, background=False)
    with TestClient(app) as c:
        c.bench = app.state.workbench
        c.hub = app.state.hub
        yield c


def test_every_workbench_route_needs_the_token(demo, monkeypatch):
    monkeypatch.setenv("DESK_TOKEN", "secret")
    calls = [(m, r.path.replace("{symbol}", "NVDA").replace("{proposal_id}", "1").replace("{alert_id}", "1"))
             for r in demo.bench.routes().routes for m in r.methods]
    assert len(calls) > 18
    for method, path in calls:
        assert demo.request(method, path).status_code == 401, (method, path)


def test_another_website_cannot_reach_it(demo):
    evil = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}
    for path in ("/api/desk/proposals/1/approve", "/api/desk/halt", "/api/desk/copilot/ask"):
        assert demo.post(path, json={}, headers=evil).status_code == 403


def test_screen_backtest_and_studies(demo):
    ref = demo.get("/api/desk/studies").json()
    assert "vwap" in ref["fields"] and ref["strategies"]["desk"]["entry"]
    found = demo.post("/api/desk/screen", json={"condition": "close > 0", "timeframe": "5Min"}).json()
    assert found["scanned"] == len(found["matches"]) == len(desk.default_watchlist())
    assert demo.post("/api/desk/screen", json={"condition": "close >"}).status_code == 400
    plan = {"entry": "close crosses above vwap", "symbols": ["NVDA", "AMD"], "days": 30, "stop_atr": 1.5, "target_atr": 3}
    result = demo.post("/api/desk/backtest", json=plan).json()
    assert result["verdict"]["headline"] and result["equity"] and len(result["equity"]) <= workbench.MAX_CURVE_POINTS
    swept = demo.post("/api/desk/backtest", json={**plan, "sweep": True}).json()["sweep"]
    assert swept["tried"] == 12 and swept["note"]
    assert demo.post("/api/desk/backtest", json={**plan, "entry": "import os"}).status_code == 400


def test_plotting_a_study(demo):
    line = demo.post("/api/desk/studies/plot", json={"symbol": "NVDA", "expression": "ema(close, 20)"}).json()
    marks = demo.post("/api/desk/studies/plot", json={"symbol": "NVDA", "expression": "close > ema(close, 20)"}).json()
    assert not line["condition"] and marks["condition"] and len(line["values"]) > len(marks["values"]) > 0


def test_options_from_chain_to_refused_demo_order(demo):
    chain = demo.get("/api/desk/options/NVDA").json()
    assert chain["contracts"] and chain["expected_move"] > 0
    built = demo.post("/api/desk/options/analyze", json={"symbol": "NVDA", "strategy": "iron_condor", "qty": 2}).json()
    assert len(built["legs"]) == 4 and built["max_loss"] < 0 and built["curve"]
    again = demo.post("/api/desk/options/analyze", json={"symbol": "NVDA", "legs": built["legs"]}).json()
    assert again["max_loss"] == pytest.approx(built["max_loss"], abs=2)
    refused = demo.post("/api/desk/options/order", json={"legs": built["legs"], "limit": -1.0})
    assert refused.status_code == 400 and "simulated" in refused.json()["detail"]


def test_alerts_fire_and_can_put_the_copilot_on_it(demo, monkeypatch, journal):
    asked, seen = [], []

    async def broadcast(message):
        seen.append(message)
    monkeypatch.setattr(demo.hub, "broadcast", broadcast)
    monkeypatch.setattr(demo.bench.copilot, "submit", lambda text, context, queue_up: asked.append((text, context, queue_up)) or True)
    for body in ({"symbol": "nvda", "above": 1, "investigate": True}, {"symbol": "AMD", "below": 0.5}):
        assert demo.post("/api/desk/alerts", json=body).status_code == 200
    assert demo.post("/api/desk/alerts", json={"symbol": "NVDA"}).status_code == 400
    demo.portal.call(demo.bench.check_price_alerts)
    demo.portal.call(demo.bench.check_price_alerts)
    assert len(asked) == 1 and "above 1" in asked[0][0] and asked[0][2]
    [event] = [e for e in journal.events(10) if e["kind"] == workbench.ALERT_EVENT]
    assert desk.journal_event(event)["type"] == "alert" and "copilot" in event["detail"]
    assert [m["type"] for m in seen if m["type"] == "alert"] == ["alert"]
    left = [a["id"] for a in demo.get("/api/desk/alerts").json() if a["active"]]
    assert demo.delete(f"/api/desk/alerts/{left[0]}").status_code == 200 and demo.delete(f"/api/desk/alerts/{left[0]}").status_code == 404


def test_proposals_are_approved_and_rejected_here(demo, journal):
    bench = demo.bench
    add = lambda: proposals.propose_order(bench.proposals, {"symbol": "NVDA", "side": "buy", "qty": 1}, "default", "why", "copilot",
                                          bench.portfolios)["id"]
    first, second = add(), add()
    done = demo.post(f"/api/desk/proposals/{first}/approve", json={}).json()
    assert done["status"] == "sent" and bench.portfolios.held("default", "NVDA") == 1
    assert demo.post(f"/api/desk/proposals/{first}/approve", json={}).status_code == 400
    assert demo.post(f"/api/desk/proposals/{second}/reject").json()["status"] == "rejected"
    assert bench.portfolios.held("default", "NVDA") == 1
    assert "approved copilot's proposal" in journal.events(1)[0]["detail"]


def test_the_copilot_answers_over_the_socket(demo):
    class Fake:
        def ask(self, text, emit, context):
            emit({"type": "text", "text": f"{text} {context['symbol']}"})
            time.sleep(0.2)
            emit({"type": "done"})

    demo.bench.copilot.bot.ask = Fake().ask
    with demo.websocket_connect("/ws/desk") as ws:
        hello = ws.receive_json()["data"]["workbench"]
        assert hello["halt"]["halted"] is False and hello["copilot"]["transcript"] == [] and hello["proposals"] == []
        assert demo.post("/api/desk/copilot/ask", json={"text": "How is", "symbol": "nvda"}).status_code == 200
        assert demo.post("/api/desk/copilot/ask", json={"text": "Again"}).status_code == 409
        assert demo.post("/api/desk/copilot/reset").status_code == 409
        assert ws.receive_json() == {"type": "copilot", "data": {"type": "text", "text": "How is NVDA"}}
        assert ws.receive_json()["data"] == {"type": "done"}


def test_the_page_shows_the_conversation_from_before_a_restart(demo, journal):
    bot = demo.bench.copilot.bot
    bot.transcript += [{"role": "user", "text": "How is NVDA?"}, {"role": "assistant", "text": "Up.", "steps": []}]
    bot._remember()
    with TestClient(desk.create_app(journal=journal, background=False)) as again, again.websocket_connect("/ws/desk") as ws:
        assert ws.receive_json()["data"]["workbench"]["copilot"]["transcript"] == bot.transcript
        assert again.post("/api/desk/copilot/reset").json()["transcript"] == []
    assert copilot.Memory(journal.path).load()["transcript"] == []


def test_halt_cancels_our_open_buys_and_closes_only_agent_positions(demo, monkeypatch):
    monkeypatch.setenv("DESK_DEMO_MODE", "false")
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    order = lambda oid, cid, side="buy", filled="0", kind="simple": {"id": oid, "client_order_id": cid, "side": side, "symbol": "NVDA", "qty": "5",
                                                       "filled_qty": filled, "order_class": kind}
    monkeypatch.setattr(alpaca, "orders", lambda **k: [
        order("1", "newsbot-1"), order("2", "desk-1", "sell"), order("3", "my-own-app"), order("4", "copilot-9"),
        order("5", "autopilot-1", filled="1", kind="bracket"), order("6", "options-1", None), order("7", "desk-2", filled="2")])
    cancelled, closed = [], []
    monkeypatch.setattr(alpaca, "cancel_order", cancelled.append)

    def flatten(prefix):
        assert halt.is_halted(), "halt first, then close"
        closed.append(prefix)
        return [{"symbol": "AMD"}]
    monkeypatch.setattr(alpaca, "flatten_owned", flatten)
    state = demo.post("/api/desk/halt", json={"halted": True, "reason": "odd fills"}).json()
    assert cancelled == ["1", "4", "6", "7"] and closed == [] and state["reason"] == "odd fills"
    # Its stop would go with it, so it stays, and the person who pressed HALT is told.
    [left] = state["errors"]
    assert left.startswith("NVDA 5: 1 already bought and the rest is still being bought")
    state = demo.post("/api/desk/halt", json={"halted": True, "close": True}).json()
    assert closed == ["newsbot-", "autopilot-"] and state["closed"] == ["AMD", "AMD"]
    assert demo.post("/api/desk/halt", json={"halted": False}).json()["halted"] is False


def test_halt_also_stops_buys_by_hand_in_a_local_portfolio(demo):
    demo.hub.remember({"NVDA": {"last": 100.0}})
    ticket = {"symbol": "NVDA", "side": "buy", "qty": 1, "destination": "default"}
    assert demo.post("/api/desk/orders", json=ticket).json()["submitted"]
    demo.post("/api/desk/halt", json={"halted": True})
    refused = demo.post("/api/desk/orders", json=ticket).json()
    assert not refused["submitted"] and "halted" in refused["skipped_reason"]
    assert demo.post("/api/desk/orders", json={**ticket, "side": "sell"}).json()["submitted"], "exits always work"


def test_the_full_ticket_reaches_the_broker_checked(demo, monkeypatch, journal):
    monkeypatch.setenv("DESK_DEMO_MODE", "false")
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    fake_account(monkeypatch, held=2)
    sent = []
    monkeypatch.setattr(alpaca, "submit_order", lambda p: sent.append(p) or {"id": "1", "status": "new"})
    ticket = {"symbol": "NVDA", "side": "buy", "qty": 5, "type": "limit", "limit_price": 99, "stop_loss": 95, "take_profit": 107}
    seen = demo.post("/api/desk/orders/preview", json={**ticket, "destination": "alpaca"}).json()
    assert (seen["risk"], seen["reward"], seen["reward_risk"], seen["ok"]) == (20, 40, 2, True) and sent == []
    assert demo.post("/api/desk/orders", json=ticket).json()["submitted"]
    assert sent[0]["order_class"] == "bracket" and sent[0]["limit_price"] == "99.0"
    short = demo.post("/api/desk/orders", json={"symbol": "NVDA", "side": "sell", "qty": 3}).json()
    assert not short["submitted"] and "short position" in short["skipped_reason"]

    def no_price(symbol):
        raise RuntimeError("data outage")
    monkeypatch.setattr(alpaca, "latest_price", no_price)
    assert not demo.post("/api/desk/orders", json={"symbol": "NVDA", "side": "buy", "qty": 1}).json()["submitted"]
    assert demo.post("/api/desk/orders", json={"symbol": "NVDA", "side": "sell", "qty": 2}).json()["submitted"], "an exit needs no price"
    local = demo.post("/api/desk/orders", json={**ticket, "destination": "default"})
    assert local.status_code == 400 and "plain market" in local.json()["detail"]


def test_an_old_cached_price_is_never_used_for_a_fill(demo, monkeypatch):
    demo.hub.remember({"NVDA": {"last": 50.0}})
    demo.hub.quoted_at["NVDA"] -= 3600
    monkeypatch.setattr(market_feed, "get_quotes", lambda s: {"NVDA": {"last": 100.0}})
    fill = demo.post("/api/desk/orders", json={"symbol": "NVDA", "side": "buy", "qty": 1, "destination": "default"}).json()
    assert fill["fill"]["price"] == 100.0
    demo.hub.quoted_at["NVDA"] -= 3600
    monkeypatch.setattr(market_feed, "get_quotes", lambda s: {})
    assert demo.post("/api/desk/orders", json={"symbol": "NVDA", "side": "buy", "qty": 1, "destination": "default"}).status_code == 400


def test_demo_trades_go_to_their_own_journal(monkeypatch, tmp_path):
    from trader import config

    monkeypatch.setenv("TRADER_JOURNAL_PATH", str(tmp_path / "journal.db"))
    monkeypatch.setenv("DESK_DEMO_MODE", "true")
    assert config.desk_journal_path().name == "journal-demo.db" and config.journal_path().name == "journal.db"
    monkeypatch.setenv("DESK_DEMO_MODE", "false")
    assert config.desk_journal_path().name == "journal.db"
