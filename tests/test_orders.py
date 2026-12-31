"""The ticket: what is sent for each order type, and what blocks it."""

import pytest

from trader import alpaca, halt, orders
from trader.orders import OrderError, assess, normalize, payload

ACCOUNT = dict(last=100.0, held=10.0, equity=10_000.0, cash=10_000.0, market_open=True)


def ticket(**kw):
    return normalize({"symbol": "nvda", "side": "buy", "qty": 10, **kw})


def check(_facts=None, **kw):
    return assess(ticket(**kw), **{**ACCOUNT, **(_facts or {})})


def body(**kw):
    return {k: v for k, v in payload(ticket(**kw)).items() if k != "client_order_id"}


def test_payloads_match_the_alpaca_order_api():
    base = {"symbol": "NVDA", "qty": "10", "side": "buy", "time_in_force": "day"}
    assert body() == {**base, "type": "market"}
    assert body(type="limit", limit_price=99.5, extended_hours=True) == {
        **base, "type": "limit", "limit_price": "99.5", "extended_hours": True}
    assert body(type="stop_limit", stop_price=105, limit_price=106, time_in_force="gtc") == {
        **base, "type": "stop_limit", "stop_price": "105.0", "limit_price": "106.0", "time_in_force": "gtc"}
    assert body(side="sell", type="trailing_stop", trail_percent=1.5) == {
        **base, "side": "sell", "type": "trailing_stop", "trail_percent": "1.5"}
    assert body(take_profit=110, stop_loss=95) == {
        **base, "type": "market", "order_class": "bracket", "take_profit": {"limit_price": "110.0"},
        "stop_loss": {"stop_price": "95.0"}}
    assert body(stop_loss=95)["order_class"] == "oto"
    assert body(side="sell", take_profit=110, stop_loss=95) == {
        **base, "side": "sell", "type": "limit", "order_class": "oco", "take_profit": {"limit_price": "110.0"},
        "stop_loss": {"stop_price": "95.0"}}
    assert body(type="limit", limit_price=99.567)["limit_price"] == "99.57"     # sub-penny prices are refused


@pytest.mark.parametrize("bad", [dict(qty=0), dict(qty=1.5), dict(qty=float("nan")), dict(qty="5"), dict(qty=True),
                                 dict(side="hold"), dict(type="magic"), dict(symbol="A B"), dict(symbol=""),
                                 dict(limit_price=-1), dict(limit_price=float("inf")), dict(time_in_force="forever")])
def test_malformed_tickets_are_refused(bad):
    with pytest.raises(OrderError):
        ticket(**bad)


@pytest.mark.parametrize("kw, says", [
    (dict(type="limit"), "needs a limit price"), (dict(limit_price=5), "takes no limit price"),
    (dict(type="trailing_stop"), "needs a trail"), (dict(trail_percent=1), "Only a trailing stop"),
    (dict(type="trailing_stop", trail_percent=1, trail_price=1), "one of them"),
    (dict(type="stop", stop_price=99), "above the price"), (dict(side="sell", type="stop", stop_price=101), "below the price"),
    (dict(type="stop", stop_price=101, time_in_force="ioc"), "day or GTC"), (dict(extended_hours=True), "plain limit"),
    (dict(stop_loss=100), "below the entry"), (dict(take_profit=99), "above the entry"),
    (dict(type="limit", limit_price=90, stop_loss=95), "below the entry"),
    (dict(side="sell", stop_loss=95), "both a target and a stop"),
    (dict(side="sell", take_profit=99, stop_loss=95), "target above"), (dict(side="sell", qty=11), "short position")])
def test_what_blocks_a_ticket(kw, says):
    result = check(**kw)
    assert not result["ok"] and any(says in p for p in result["problems"]), result["problems"]


def test_numbers_in_the_preview():
    r = check(take_profit=110, stop_loss=95)
    assert r["ok"] and (r["notional"], r["equity_pct"], r["risk"], r["risk_pct"], r["reward"], r["reward_risk"]) == (
        1000, 10, 50, 0.5, 100, 2)
    # A limit above the market fills at the market but can cost the limit.
    r = check(type="limit", limit_price=104)
    assert (r["entry"], r["notional"]) == (100, 1040)


@pytest.mark.parametrize("kw, facts, says", [
    (dict(qty=30), {}, "in one stock"), (dict(stop_loss=70), {}, "1% or less"), (dict(), {}, "No stop-loss"),
    (dict(), {"cash": 500.0}, "margin"), (dict(), {"market_open": False}, "closed"),
    (dict(type="limit", limit_price=120), {}, "above the market"), (dict(), {"quote": {"bid": 99, "ask": 101}}, "spread"),
    (dict(side="sell", type="limit", limit_price=80), {}, "below the market")])
def test_warnings_inform_but_do_not_block(kw, facts, says):
    r = check(facts, **kw)
    assert r["ok"] and any(says in w for w in r["warnings"]), r["warnings"]


def test_shares_already_offered_cannot_be_sold_twice():
    assert "open sell orders" in check({"offered": 8.0}, side="sell", qty=5)["problems"][0]


def test_real_money_rules(monkeypatch):
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDER_USD", "500")
    live = {"mode": "live"}
    assert "MAX_ORDER_USD" in check(live)["problems"][0]
    assert any("day orders" in p for p in check(live, qty=1, type="limit", limit_price=99, time_in_force="gtc")["problems"])
    assert any("trailing" in p for p in check(live, qty=1, type="trailing_stop", trail_percent=1)["problems"])
    assert check(live, side="sell", qty=10, type="stop", stop_price=90, time_in_force="gtc")["ok"]


def test_a_halt_blocks_buys_only():
    halt.halt("stop")
    assert any("halted" in p for p in check()["problems"])
    assert check(side="sell")["ok"]


def test_place_previews_again_and_sends_nothing_when_blocked(monkeypatch):
    sent = []
    monkeypatch.setattr(alpaca, "account_mode", lambda: "paper")
    monkeypatch.setattr(alpaca, "account", lambda: {"equity": "10000", "cash": "10000"})
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 100.0)
    monkeypatch.setattr(alpaca, "market_clock", lambda: {"is_open": True})
    monkeypatch.setattr(alpaca, "positions", lambda: [{"symbol": "NVDA", "qty": "10"}])
    # A bracket's two open exits cover the same 10 shares: count them once.
    monkeypatch.setattr(alpaca, "orders", lambda **kw: [{"symbol": "NVDA", "side": "buy", "filled_qty": "10", "legs": [
        {"side": "sell", "qty": "10"}, {"side": "sell", "qty": "10"}]}])
    monkeypatch.setattr(alpaca, "submit_order", lambda p: sent.append(p) or {"id": "1"})
    with pytest.raises(OrderError, match="10 of your 10"):
        orders.place({"symbol": "NVDA", "side": "sell", "qty": 5})
    assert sent == []
    assert orders.place({"symbol": "NVDA", "side": "buy", "qty": 5}, client_order_id="copilot-1")["order"]["id"] == "1"
    assert sent[0]["client_order_id"] == "copilot-1"


# --- the broker module refuses what the live limits cannot measure, whoever asks ------------------


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDER_USD", "500")
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 100.0)
    monkeypatch.setattr(alpaca, "account", lambda: {"equity": "1000", "last_equity": "1000"})
    monkeypatch.setattr(alpaca, "orders", lambda **kw: [])
    sent = []
    monkeypatch.setattr(alpaca, "_request", lambda method, url, **kw: sent.append(kw["json"]) or {"id": "1"})
    return sent


@pytest.mark.parametrize("extra", [
    dict(order_class="mleg", legs=[{"symbol": "X", "side": "sell", "position_intent": "sell_to_close"}], side=None),
    dict(symbol="AAPL260117C00200000"), dict(time_in_force="gtc"), dict(type="trailing_stop"), dict(order_class="oco"),
    dict(qty=None, notional="100"), dict(type="limit", limit_price="600"), dict(type="stop", stop_price="501")])
def test_live_buys_the_limits_cannot_cover_are_refused(live, extra):
    order = {k: v for k, v in {"symbol": "NVDA", "side": "buy", "qty": "1", "type": "market", "time_in_force": "day",
                               **extra}.items() if v is not None}
    with pytest.raises(alpaca.LiveLimitError):
        alpaca.submit_order(order)
    assert live == []


def test_a_normal_live_limit_buy_still_goes(live):
    alpaca.submit_order({"symbol": "NVDA", "side": "buy", "qty": "4", "type": "limit", "limit_price": "110",
                         "time_in_force": "day"})
    assert len(live) == 1
