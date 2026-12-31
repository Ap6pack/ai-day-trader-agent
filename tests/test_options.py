"""Pricing is checked against published values and against itself; orders against the API's rules."""

import math
from datetime import date, datetime, timedelta, timezone

import pytest

from trader import alpaca, halt, market_feed, options
from trader.options import Leg, OptionsError, analyze, make_legs, order_payload, price

NOW = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)
JAN = date(2027, 1, 15)


def leg(kind, side, strike, premium, qty=1, expiry=JAN, iv=0.3, **kw):
    symbol = None if kind == "stock" else options.occ_symbol("AAPL", expiry, kind, strike)
    return Leg(kind, side, qty, premium, strike, None if kind == "stock" else expiry, iv, symbol=symbol, **kw)


def test_black_scholes_matches_the_textbook():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, vol=20%, six months.
    assert price("call", 42, 40, 0.5, 0.2, 0.1) == pytest.approx(4.76, abs=0.005)
    assert price("put", 42, 40, 0.5, 0.2, 0.1) == pytest.approx(0.81, abs=0.005)
    # Hull's Greeks example: S=49, K=50, r=5%, vol=20%, 20 weeks.
    g = options.greeks("call", 49, 50, 0.3846, 0.2, 0.05)
    assert g["delta"] == pytest.approx(0.522, abs=0.001) and g["gamma"] == pytest.approx(0.066, abs=0.001)
    assert g["vega"] == pytest.approx(0.121, abs=0.001) and g["theta"] * 365 == pytest.approx(-4.31, abs=0.01)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_small_changes_in_price(kind):
    s, k, t, v = 100, 105, 0.2, 0.35
    g = options.greeks(kind, s, k, t, v)
    f = lambda s=s, t=t, v=v: price(kind, s, k, t, v)
    assert g["delta"] == pytest.approx((f(s + .01) - f(s - .01)) / .02, abs=1e-5)
    assert g["gamma"] == pytest.approx((f(s + .1) - 2 * f() + f(s - .1)) / .01, abs=1e-4)
    assert g["theta"] == pytest.approx((f(t=t - 1e-5) - f()) / 1e-5 / 365, abs=1e-4)
    assert g["vega"] == pytest.approx((f(v=v + 1e-4) - f(v=v - 1e-4)) / 2e-4 / 100, abs=1e-5)


def test_implied_volatility_gives_the_price_back():
    for vol in (0.08, 0.3, 1.5):
        assert options.implied_vol("put", price("put", 100, 95, 0.1, vol), 100, 95, 0.1) == pytest.approx(vol, abs=1e-3)
    assert options.implied_vol("call", 3.0, 110, 100, 0.1) is None      # below what exercising is worth


def test_long_call():
    r = analyze([leg("call", "buy", 100, 5, qty=2)], 100, NOW)
    assert (r["cost"], r["max_loss"], r["max_profit"], r["breakevens"], r["kind"]) == (1000, -1000, None, [105], "debit")
    assert 0.2 < r["chance_of_profit"] < 0.5 and r["greeks"]["theta"] < 0 < r["greeks"]["delta"]


def test_spreads_and_condor():
    r = analyze([leg("call", "buy", 100, 5), leg("call", "sell", 110, 2)], 100, NOW)
    assert (r["max_loss"], r["max_profit"], r["breakevens"]) == (-300, 700, [103])
    condor = [leg("put", "buy", 85, 1), leg("put", "sell", 90, 2), leg("call", "sell", 110, 2), leg("call", "buy", 115, 1)]
    r = analyze(condor, 100, NOW)
    assert (r["cost"], r["max_profit"], r["max_loss"], r["breakevens"], r["kind"]) == (-200, 200, -300, [88, 112], "credit")
    assert r["chance_of_profit"] > 0.6
    r = analyze([leg("put", "buy", 100, 4)], 100, NOW)
    assert (r["max_loss"], r["max_profit"], r["breakevens"]) == (-400, 9600, [96])


def test_unlimited_and_covered_risk():
    naked = analyze([leg("call", "sell", 110, 2)], 100, NOW)
    assert naked["max_loss"] is None and not naked["defined_risk"] and "no limit" in naked["warnings"][0]
    covered = analyze([Leg("stock", "buy", 1, 100.0), leg("call", "sell", 110, 2)], 100, NOW)
    assert (covered["max_loss"], covered["max_profit"], covered["breakevens"]) == (-9800, 1200, [98])
    ratio = analyze([leg("call", "buy", 100, 5), leg("call", "sell", 110, 2, qty=2)], 100, NOW)
    assert ratio["max_loss"] is None


def test_chance_of_profit_agrees_with_simulation():
    import random

    legs = [leg("put", "sell", 95, 2.0), leg("put", "buy", 90, 0.9)]
    r = analyze(legs, 100, NOW, vol=0.3)
    rng, years = random.Random(1), options.years_to(JAN, NOW)
    ends = (100 * math.exp((options.RATE - 0.045) * years + 0.3 * math.sqrt(years) * rng.gauss(0, 1)) for _ in range(40000))
    assert sum(e > r["breakevens"][0] for e in ends) / 40000 == pytest.approx(r["chance_of_profit"], abs=0.01)


def test_calendar_is_marked_as_an_estimate():
    r = analyze([leg("call", "sell", 100, 3), leg("call", "buy", 100, 5, expiry=date(2027, 3, 19))], 100, NOW)
    assert any("estimates" in w for w in r["warnings"]) and -210 < r["max_loss"] < -150 and len(r["breakevens"]) == 2


@pytest.mark.parametrize("bad", [[], [{}], [{"side": "buy", "kind": "call"}], [{"side": "buy", "kind": "call", "price": 1, "strike": 5}],
                                 [{"side": "buy", "kind": "call", "price": float("nan"), "strike": 5, "expiry": "2027-01-15"}],
                                 [{"side": "buy", "symbol": "NOPE", "price": 1}], [{"side": "buy", "kind": "x", "price": 1, "expiry": "2027-01-15", "strike": 1}],
                                 [{"side": "buy", "kind": "call", "price": 1, "strike": 5, "expiry": "2027-01-15", "qty": 0}]])
def test_malformed_legs_are_refused(bad):
    with pytest.raises(OptionsError):
        make_legs(bad)


def test_an_expired_option_is_refused():
    with pytest.raises(OptionsError, match="expired"):
        analyze([leg("call", "buy", 100, 5, expiry=date(2026, 11, 20))], 100, NOW)


def test_order_payloads():
    credit = order_payload([leg("put", "sell", 95, 2, qty=2), leg("put", "buy", 90, 1, qty=2)], -1.0)
    credit.pop("client_order_id")
    assert credit == {
        "order_class": "mleg", "qty": "2", "type": "limit", "limit_price": "-1.0", "time_in_force": "day", "legs": [
            {"symbol": "AAPL270115P00095000", "ratio_qty": "1", "side": "sell", "position_intent": "sell_to_open"},
            {"symbol": "AAPL270115P00090000", "ratio_qty": "1", "side": "buy", "position_intent": "buy_to_open"}]}
    fly = order_payload([leg("call", "buy", 95, 7, qty=2), leg("call", "sell", 100, 4, qty=4), leg("call", "buy", 105, 2, qty=2)], 1)
    assert [x["ratio_qty"] for x in fly["legs"]] == ["1", "2", "1"] and fly["qty"] == "2"
    single = order_payload([leg("call", "buy", 100, 5, qty=3)], 5)
    assert (single["symbol"], single["qty"], single["position_intent"]) == ("AAPL270115C00100000", "3", "buy_to_open")
    with pytest.raises(OptionsError, match="no protection"):
        order_payload([leg("call", "sell", 100, 5)], -5)


@pytest.fixture
def paper(monkeypatch):
    sent = []
    monkeypatch.setattr(alpaca, "latest_price", lambda s: 100.0)
    monkeypatch.setattr(alpaca, "account", lambda: {"equity": "20000"})
    monkeypatch.setattr(alpaca, "require_mode", lambda mode, who: None)
    monkeypatch.setattr(alpaca, "submit_order", lambda p: sent.append(p) or {"id": "1"})
    return sent


def raw(kind, side, strike, premium, qty=1, days=45):
    expiry = date.today() + timedelta(days=days)
    return {"symbol": options.occ_symbol("AAPL", expiry, kind, strike), "side": side, "qty": qty, "price": premium, "iv": 0.3}


def test_place_sends_a_spread_and_reports_its_worst_case(paper):
    r = options.place([raw("put", "sell", 95, 2), raw("put", "buy", 90, 1)], -0.9)
    assert r["max_loss"] == -410 and paper[0]["limit_price"] == "-0.9"


@pytest.mark.parametrize("legs, limit, says", [
    ([raw("call", "sell", 110, 2)], -2, "without a long call"),
    ([raw("call", "buy", 100, 5), raw("call", "sell", 110, 2, qty=2)], 1, "without a long call"),
    ([raw("put", "sell", 95, 2, days=80), raw("put", "buy", 90, 1, days=20)], -1, "without a long put"),
    ([raw("put", "sell", 95, 2), raw("put", "buy", 90, 1)], 0.9, "cannot make money"),      # sign the wrong way round
    ([raw("call", "buy", 100, 5), raw("call", "sell", 110, 2)], -3, "cannot lose"),
    ([raw("call", "buy", 100, 5, qty=4)], 5, "5% of the account"),
    ([raw("call", "buy", 100, 5)], float("nan"), "limit price")])
def test_place_refuses(paper, legs, limit, says):
    with pytest.raises(OptionsError, match=says):
        options.place(legs, limit)
    assert paper == []


def test_options_never_reach_a_live_account(monkeypatch):
    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDER_USD", "100000")
    monkeypatch.setattr(alpaca, "_request", lambda *a, **k: pytest.fail("sent"))
    with pytest.raises(alpaca.LiveTradingBlocked if hasattr(alpaca, "LiveTradingBlocked") else Exception):
        options.place([raw("call", "buy", 100, 5)], 5)


@pytest.fixture
def quote(monkeypatch):
    monkeypatch.setattr(market_feed, "get_quotes", lambda s: {x: {"last": 200.0, "source": "demo"} for x in s})


def test_demo_chain_and_every_strategy(quote):
    found = options.chain("AAPL")
    assert found["source"] == "demo" and 20 <= found["days"] <= 40 and found["expected_move"] > 0
    calls = [c["mid"] for c in found["contracts"] if c["kind"] == "call"]
    assert calls == sorted(calls, reverse=True), "a higher strike call cannot cost more"
    for name in options.STRATEGIES:
        legs = make_legs(options.build(name, found))
        r = analyze(legs, 200.0)
        assert r["defined_risk"] and options.uncovered(legs) is None and r["max_loss"] < 0, name
        assert r["max_profit"] is None or r["max_profit"] > 0, name


def test_alpaca_chain_pages_and_skips_adjusted_contracts(monkeypatch):
    monkeypatch.setattr(market_feed, "get_quotes", lambda s: {"AAPL": {"last": 200.0, "source": "alpaca"}})
    monkeypatch.setattr(options, "alpaca_configured", lambda: True)
    monkeypatch.setattr(options, "alpaca_headers", lambda: {})
    snap = {"latestQuote": {"bp": 5.0, "ap": 5.2}, "latestTrade": {"p": 5.1}, "impliedVolatility": 0.3}
    calls = []

    class Reply:
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body

    def get(url, headers, params, timeout):
        calls.append(dict(params))
        if "page_token" not in params:
            return Reply({"snapshots": {"AAPL270115C00200000": snap, "AAPL1270115C00200000": snap}, "next_page_token": "p2"})
        return Reply({"snapshots": {"AAPL270115P00200000": {}}, "next_page_token": None})
    monkeypatch.setattr(options.requests, "get", get)
    found = options.chain("AAPL", now=NOW)
    assert [c["symbol"] for c in found["contracts"]] == ["AAPL270115C00200000", "AAPL270115P00200000"]
    assert found["contracts"][0]["mid"] == 5.1 and found["contracts"][1]["mid"] is None
    assert calls[-1]["expiration_date"] == "2027-01-15" and calls[-1]["page_token"] == "p2"
