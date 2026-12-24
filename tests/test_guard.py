from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from trader import guard
from trader.config import Limits
from trader.journal import Journal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 9, 28, 15, 0, tzinfo=timezone.utc)  # 11:00 ET
LIVE = Limits(mode="live", max_order_usd=500, max_orders_per_day=2, review_window_minutes=15)
PLACE = "mcp__robinhood-trading__place_equity_order"
REVIEW = "mcp__robinhood-trading__review_equity_order"


@pytest.fixture
def journal(tmp_path):
    return Journal(tmp_path / "journal.db")


def order(**overrides):
    return {"symbol": "AAPL", "side": "buy", "type": "limit", "quantity": "2",
            "limit_price": "200", **overrides}


def pre(tool_input, tool=PLACE):
    return {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}


def post(tool_input, tool=REVIEW):
    return {"hook_event_name": "PostToolUse", "tool_name": tool, "tool_input": tool_input,
            "tool_response": {"ok": True}}


def run(event, journal, limits=LIVE, now=NOW):
    output, code = guard.handle(event, journal=journal, limits=limits, now=now)
    assert code == 0
    if output is None:
        return None
    decision = output["hookSpecificOutput"]
    assert decision["permissionDecision"] == "deny"
    return decision["permissionDecisionReason"]


def reviewed(journal, minutes_ago=5, **overrides):
    guard.handle(post(order(**overrides)), journal=journal, now=NOW - timedelta(minutes=minutes_ago))


def test_review_mode_blocks_every_order(journal):
    reviewed(journal)
    reason = run(pre(order()), journal, limits=Limits(mode="review"))
    assert "Review-only mode" in reason
    assert journal.events()[0]["kind"] == "order_blocked"


def test_reviewed_order_within_limits_passes_to_permission_prompt(journal):
    reviewed(journal)
    assert run(pre(order()), journal) is None
    assert journal.events()[0]["kind"] == "order_allowed"
    assert journal.events()[0]["notional"] == 400


def test_order_without_recent_review_is_blocked(journal):
    assert "No review_equity_order" in run(pre(order()), journal)
    reviewed(journal, minutes_ago=30)
    assert "No review_equity_order" in run(pre(order()), journal)
    reviewed(journal, side="sell")
    assert "No review_equity_order" in run(pre(order()), journal)


def test_buy_over_dollar_cap_is_blocked_but_sell_is_not(journal):
    reviewed(journal, quantity="3")
    assert "exceeds TRADER_MAX_ORDER_USD" in run(pre(order(quantity="3")), journal)
    reviewed(journal, side="sell", quantity="10")
    assert run(pre(order(side="sell", quantity="10")), journal) is None


def test_dollar_amount_orders_are_sized(journal):
    reviewed(journal)
    assert run(pre({"symbol": "AAPL", "side": "buy", "type": "market", "dollar_amount": "450"}), journal) is None
    assert "exceeds" in run(pre({"symbol": "AAPL", "side": "buy", "type": "market",
                                 "dollar_amount": "900"}), journal)


def test_market_order_by_quantity_cannot_be_sized(journal):
    reviewed(journal)
    reason = run(pre({"symbol": "AAPL", "side": "buy", "type": "market", "quantity": "1"}), journal)
    assert "Cannot size" in reason


def test_daily_cap_counts_orders_since_eastern_midnight(journal):
    for _ in range(2):
        reviewed(journal)
        assert run(pre(order(quantity="1")), journal) is None
    reviewed(journal)
    assert "Daily order limit" in run(pre(order(quantity="1")), journal)
    # Next trading day resets the count.
    tomorrow = NOW + timedelta(days=1)
    reviewed(journal, minutes_ago=-(24 * 60 - 5))
    assert run(pre(order(quantity="1")), journal, now=tomorrow) is None


def test_symbol_allowlist(journal):
    limits = Limits(mode="live", allowed_symbols=frozenset({"MSFT"}))
    reviewed(journal)
    assert "not in TRADER_ALLOWED_SYMBOLS" in run(pre(order()), journal, limits=limits)


@pytest.mark.parametrize("tool", [
    "mcp__Robinhood__place_option_order",
    "mcp__Robinhood__exercise_option",
    "mcp__Robinhood__place_crypto_order",
])
def test_options_and_crypto_blocked_by_default(journal, tool):
    assert "disabled" in run(pre({"symbol": "AAPL"}, tool=tool), journal)


# --- enabling options/crypto must not disable every other limit -------------

OPTIONS_ON = Limits(mode="live", max_order_usd=500, max_orders_per_day=2,
                    review_window_minutes=15, allow_options=True)
CRYPTO_ON = Limits(mode="live", max_order_usd=500, max_orders_per_day=2,
                   review_window_minutes=15, allow_crypto=True)
OPTION_PLACE = "mcp__robinhood-trading__place_option_order"
CRYPTO_PLACE = "mcp__robinhood-trading__place_crypto_order"


OPTION_LOOKUP = "mcp__robinhood-trading__get_option_instruments"


def leg(side="buy", effect="open", option_id="opt-1", **extra):
    return {"option_id": option_id, "side": side, "position_effect": effect, **extra}


def option(*legs, **overrides):
    """place_option_order's payload, as in Robinhood's tool schema."""
    return {"legs": list(legs) or [leg()], "quantity": "1", "type": "limit", "price": "2.00",
            "time_in_force": "gfd", **overrides}


def place_option(journal, payload, limits=OPTIONS_ON):
    return run(pre(payload, tool=OPTION_PLACE), journal, limits=limits)


def look_up(journal, wrap=lambda body: body, **symbols):
    """get_option_instruments answered with these contracts."""
    body = {"data": {"instruments": [{"id": k.replace("_", "-"), "chain_id": "c", "chain_symbol": v,
                                      "strike_price": "250.0000", "type": "call"} for k, v in symbols.items()]},
            "guide": "Present chain_symbol"}
    guard.handle({**post({"chain_symbol": "AAPL"}, tool=OPTION_LOOKUP), "tool_response": wrap(body)},
                 journal=journal, now=NOW)


def test_option_buy_is_sized_per_contract_of_100_shares(journal):
    assert place_option(journal, option()) is None
    assert journal.events()[0]["notional"] == 200 and journal.events()[0]["side"] == "buy"
    reason = place_option(journal, option(quantity="1000", price="50"))
    assert "exceeds TRADER_MAX_ORDER_USD" in reason
    assert "$5,000,000.00" in reason and "1000 contracts x 100 shares" in reason


def test_option_type_defaults_to_limit(journal):
    payload = option()
    del payload["type"]
    assert place_option(journal, payload) is None


@pytest.mark.parametrize("legs, extra", [
    ([leg("sell", "open")], {}),                                                    # naked call or put
    ([leg("buy", "open"), leg("sell", "open", "opt-2")], {"direction": "debit"}),   # may be a risk reversal
    ([leg("sell", "open"), leg("buy", "open", "opt-2")], {"direction": "credit"}),
    ([leg("buy", "close"), leg("sell", "open", "opt-2")], {"direction": "credit"}),
])
def test_selling_options_to_open_is_blocked(journal, legs, extra):
    """The premium is tiny next to what a short option can lose, so the cap cannot judge it."""
    assert "Selling an option to open is blocked" in place_option(journal, option(*legs, price="0.01", **extra))


def test_closing_an_option_is_never_capped_by_size(journal):
    assert place_option(journal, option(leg("sell", "close"), quantity="10", price="9")) is None
    assert journal.events()[0]["notional"] == 9000 and journal.events()[0]["side"] == "sell"
    assert place_option(journal, option(leg("buy", "close"), quantity="10", price="9")) is None


def test_option_orders_with_several_legs(journal):
    both = [leg(), leg(option_id="opt-2")]
    assert place_option(journal, option(*both, direction="debit")) is None         # a bought straddle
    assert "exceeds" in place_option(journal, option(*both, direction="debit", price="5.01"))
    assert "direction" in place_option(journal, option(*both))
    assert "cannot be a credit" in place_option(journal, option(*both, direction="credit"))
    roll = [leg("sell", "close"), leg(option_id="opt-2")]
    assert "Close first, then open" in place_option(journal, option(*roll, direction="debit"))
    spread = [leg("sell", "close"), leg("buy", "close", "opt-2")]
    assert place_option(journal, option(*spread, direction="credit")) is None


@pytest.mark.parametrize("change, reason", [
    ({"type": "market", "price": None}, "Cannot size"),
    ({"type": "market"}, "Cannot size"),                       # a price a market order would ignore
    ({"type": "stop_market", "price": None, "stop_price": "2"}, "Cannot size"),
    ({"price": "0"}, "Cannot size"),
    ({"price": "nan"}, "Cannot size"),
    ({"price": "-1"}, "Cannot size"),
    ({"quantity": "0"}, "whole number"),
    ({"quantity": "-5"}, "whole number"),
    ({"quantity": "1.5"}, "whole number"),
    ({"quantity": "inf"}, "whole number"),
    ({"legs": None}, "no legs"),
    ({"legs": []}, "no legs"),
    ({"legs": "opt-1"}, "no legs"),
    ({"legs": [{"option_id": "opt-1", "side": "buy"}]}, "position_effect"),
    ({"legs": [{"side": "buy", "position_effect": "open"}]}, "option_id"),
])
def test_option_orders_the_guard_cannot_judge_are_blocked(journal, change, reason):
    assert reason in place_option(journal, option(**change))
    assert journal.events()[0]["kind"] == "order_blocked"


def test_the_old_stock_style_option_payload_is_blocked(journal):
    assert "no legs" in place_option(journal, order(quantity="1", limit_price="2"))


def test_option_stop_exit_is_sized_at_its_stop(journal):
    stop = option(leg("sell", "close"), type="stop_market", price=None, stop_price="1.50")
    assert place_option(journal, stop) is None and journal.events()[0]["notional"] == 150


def test_option_orders_count_toward_the_daily_limit(journal):
    for _ in range(2):
        assert place_option(journal, option()) is None
    assert "Daily order limit" in place_option(journal, option())


@pytest.mark.parametrize("wrap", [
    lambda body: body,
    lambda body: json.dumps(body),
    lambda body: [{"type": "text", "text": json.dumps(body)}],
    lambda body: {"content": [{"type": "text", "text": json.dumps(body)}]},
])
def test_option_allowlist_uses_the_looked_up_contract(journal, wrap):
    limits = Limits(**{**OPTIONS_ON.__dict__, "allowed_symbols": frozenset({"AAPL"})})
    assert "does not know which stock" in place_option(journal, option(), limits)
    look_up(journal, wrap, opt_1="AAPL", opt_2="TSLA")
    assert place_option(journal, option(), limits) is None
    assert journal.events()[0]["symbol"] == "AAPL"
    assert "TSLA is not in" in place_option(journal, option(leg(option_id="opt-2")), limits)
    assert "TSLA is not in" in place_option(
        journal, option(leg(), leg(option_id="opt-2"), direction="debit"), limits)
    assert "does not know" in place_option(journal, option(leg(option_id="opt-3")), limits)


def test_a_lookup_without_contracts_is_harmless(journal):
    for response in (None, "", "not json", '"text"', {"data": {"instruments": []}}, [1, None]):
        guard.handle({**post({}, tool=OPTION_LOOKUP), "tool_response": response}, journal=journal)
    assert journal.events() == []


def test_crypto_buy_respects_the_dollar_cap(journal):
    event = pre(order(symbol="BTC", quantity="10", limit_price="90000"), tool=CRYPTO_PLACE)
    reason = run(event, journal, limits=CRYPTO_ON)
    assert "exceeds TRADER_MAX_ORDER_USD" in reason and "$900,000.00" in reason


@pytest.mark.parametrize("tool, limits", [(CRYPTO_PLACE, CRYPTO_ON)])
def test_non_equity_respects_the_symbol_allowlist(journal, tool, limits):
    limits = Limits(**{**limits.__dict__, "allowed_symbols": frozenset({"MSFT"})})
    reason = run(pre(order(quantity="1", limit_price="1"), tool=tool), journal, limits=limits)
    assert "not in TRADER_ALLOWED_SYMBOLS" in reason


@pytest.mark.parametrize("tool, limits", [(CRYPTO_PLACE, CRYPTO_ON)])
def test_non_equity_market_orders_are_unsizeable_and_denied(journal, tool, limits):
    """Same rule as equity: no price in the payload means no cap can be applied."""
    event = pre({"symbol": "AAPL", "side": "buy", "type": "market", "quantity": "5"}, tool=tool)
    assert "Cannot size this order" in run(event, journal, limits=limits)


@pytest.mark.parametrize("tool, limits", [(CRYPTO_PLACE, CRYPTO_ON)])
def test_non_equity_within_the_cap_is_allowed(journal, tool, limits):
    event = pre(order(quantity="1", limit_price="200"), tool=tool)
    assert run(event, journal, limits=limits) is None  # no deny


def test_exercising_an_option_is_blocked(journal):
    """It costs strike x 100 per contract, which the request does not show."""
    event = pre({"option_id": "opt-1", "quantity": 1}, tool="mcp__robinhood-trading__exercise_option")
    assert "Exercising an option is blocked" in run(event, journal, limits=OPTIONS_ON)


def test_a_zero_limit_price_is_not_a_price(journal):
    """limit_price=0 must not size the order at $0 and sail past the cap."""
    event = pre(order(quantity="1000", limit_price="0"))
    assert "Cannot size this order" in run(event, journal)


@pytest.mark.parametrize("amount", ["nan", "inf", "-100", "0"])
def test_an_unusable_dollar_amount_does_not_short_circuit_the_cap(journal, amount):
    """dollar_amount bypasses the quantity x price path, so it must be usable
    on its own. NaN passes every comparison and a zero or negative amount reads
    as free, either of which would wave through the 10,000 shares at $900 that
    sit beside it in the same payload."""
    reviewed(journal)
    event = pre(order(dollar_amount=amount, quantity="10000", limit_price="900"))
    assert "Cannot size this order" in run(event, journal)


def test_a_usable_dollar_amount_is_still_honoured(journal):
    reviewed(journal)
    assert run(pre(order(dollar_amount="400", quantity="10000", limit_price="900")),
               journal) is None                              # within the $500 cap
    assert "exceeds TRADER_MAX_ORDER_USD" in run(
        pre(order(dollar_amount="600", quantity="1", limit_price="1")), journal)


def test_option_review_and_placement_record_the_same_notional(journal):
    """The contract multiplier belongs to the instrument, not the action.

    Deriving it from the order tools alone journalled a review of 2 contracts
    at $3 as $6 while the matching placement journalled $600 - a 100x
    disagreement between two records of one order.
    """
    look_up(journal, opt_1="NVDA")
    payload = option(quantity="2", price="3")
    for tool in ("review_option_order", "place_option_order"):
        guard.handle(post(payload, tool=f"mcp__robinhood-trading__{tool}"), journal=journal)

    notionals = {row["tool"]: row["notional"] for row in journal.events(5)}
    assert notionals["review_option_order"] == notionals["place_option_order"] == 600.0, (
        f"review and placement disagree on the same order: {notionals}"
    )
    assert {row["symbol"] for row in journal.events(5)} == {"NVDA"}


def test_equity_review_is_not_given_a_contract_multiplier(journal):
    """Only option tools carry the 100x; equity reviews must stay at face value."""
    payload = {"symbol": "AAPL", "side": "buy", "quantity": "2", "limit_price": "3"}
    guard.handle(post(payload), journal=journal)
    assert journal.events(1)[0]["notional"] == 6.0


OCO = "mcp__claude_ai_Robinhood__place_advanced_order"


def oco(**overrides):
    return {"symbol": "AAPL", "side": "sell", "quantity": "2",
            "take_profit_limit_price": "210", "stop_loss_stop_price": "190", **overrides}


def test_oco_orders_are_blocked_in_review_mode(journal):
    assert "Review-only mode" in run(pre(oco(), tool=OCO), journal, limits=Limits(mode="review"))


def test_oco_orders_follow_the_live_limits(journal):
    assert "No review" in run(pre(oco(), tool=OCO), journal)
    guard.handle(post(oco(), tool="mcp__claude_ai_Robinhood__review_advanced_order"), journal=journal, now=NOW)
    assert run(pre(oco(), tool=OCO), journal) is None
    assert journal.events()[0]["notional"] == 420  # the higher leg
    assert "exceeds" in run(pre(oco(side="buy", quantity="3"), tool=OCO), journal)
    assert "not in TRADER_ALLOWED" in run(pre(oco(), tool=OCO), journal,
                                          limits=Limits(mode="live", allowed_symbols=frozenset({"MSFT"})))


def test_unknown_order_tools_are_blocked_even_with_everything_enabled(journal):
    limits = Limits(mode="live", allow_options=True, allow_crypto=True)
    reason = run(pre(order(), tool="mcp__Robinhood__place_futures_order"), journal, limits=limits)
    assert "does not know" in reason
    assert "does not know" in run(pre(option(), tool="mcp__Robinhood__replace_option_order"), journal, limits=limits)


def test_non_order_tools_are_ignored(journal):
    assert run(pre({"symbols": ["AAPL"]}, tool="mcp__Robinhood__get_equity_quotes"), journal) is None
    assert journal.events() == []


def test_guard_errors_fail_closed(journal):
    broken = Limits(mode="live")
    reviewed(journal)
    reason = run(pre(order(quantity="not-a-number")), journal, limits=broken)
    assert "guard error" in reason


def _run_hook(payload: str, tmp_path: Path):
    env = {**os.environ, "CLAUDE_PROJECT_DIR": str(PROJECT_ROOT),
           "TRADER_JOURNAL_PATH": str(tmp_path / "hook.db")}
    return subprocess.run(
        [str(PROJECT_ROOT / ".claude/hooks/order_guard.sh")],
        input=payload, capture_output=True, text=True, env=env, timeout=30,
    )


def test_hook_script_denies_in_review_mode(tmp_path, monkeypatch):
    result = _run_hook(json.dumps(pre(order())), tmp_path)
    assert result.returncode in (0, 2)
    if result.returncode == 0:
        # .env may set TRADER_MODE=live on a developer machine; either way no silent pass
        # without a review on record.
        decision = json.loads(result.stdout)["hookSpecificOutput"]
        assert decision["permissionDecision"] == "deny"


def test_hook_script_blocks_on_malformed_input(tmp_path):
    result = _run_hook("not json", tmp_path)
    assert result.returncode == 2
    assert "blocking" in result.stderr


def test_project_settings_register_the_guard():
    """The hook only runs if .claude/settings.json exists and matches the order tools."""
    import re

    settings_path = PROJECT_ROOT / ".claude/settings.json"
    assert settings_path.exists(), ".claude/settings.json is missing: the order guard is not registered"
    settings = json.loads(settings_path.read_text())

    pre = settings["hooks"]["PreToolUse"]
    post = settings["hooks"]["PostToolUse"]
    commands = [h["command"] for entry in pre + post for h in entry["hooks"]]
    assert all(c.endswith("/.claude/hooks/order_guard.sh") for c in commands)

    pre_matchers = [re.compile(entry["matcher"]) for entry in pre]
    post_matchers = [re.compile(entry["matcher"]) for entry in post]
    for server in ("robinhood-trading", "claude_ai_Robinhood", "Robinhood"):
        for tool in ("place_equity_order", "place_option_order", "place_crypto_order", "place_advanced_order",
                     "exercise_option"):
            assert any(m.search(f"mcp__{server}__{tool}") for m in pre_matchers), (server, tool)
        assert any(m.search(f"mcp__{server}__review_equity_order") for m in post_matchers), server
        assert not any(m.search(f"mcp__{server}__get_equity_quotes") for m in pre_matchers)

    deny = settings["permissions"]["deny"]
    assert "Read(/.env)" in deny
