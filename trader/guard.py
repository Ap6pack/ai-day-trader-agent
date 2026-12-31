"""
Order guard: a Claude Code hook that enforces hard limits on Robinhood orders.

Runs as a PreToolUse hook on the Robinhood order-placing tools and as a
PostToolUse hook on the review tools. Standard library only. Any error while
evaluating an order results in a deny: the guard fails closed.

Rules for placing an order:
  * TRADER_MODE=review (the default) blocks every order. Claude reviews the
    order and journals the decision instead.
  * Options and crypto orders are blocked unless explicitly enabled.
  * A place_* or replace_* tool this guard does not know is blocked: Robinhood
    adds order tools over time, and a new one must not slip past the limits.
  * The symbol must be in TRADER_ALLOWED_SYMBOLS when that list is set.
  * The order must be sizeable from its own fields: a limit/stop price with a
    quantity, or a dollar_amount. An OCO order (place_advanced_order) is sized
    at the higher of its two legs. Plain market orders by share count are
    blocked because their cost is unknown.
  * Buys may not exceed TRADER_MAX_ORDER_USD. Sells are not capped so an
    exit is never blocked by size.
  * Options (place_option_order names contracts by id, in legs): an order may
    buy contracts to open, sized at price x quantity x 100, or close contracts,
    not capped. Selling to open is blocked, since the premium does not show how
    much can be lost, and so are opening and closing in one order and exercising.
    With TRADER_ALLOWED_SYMBOLS set, each contract must have been looked up with
    get_option_instruments, which tells the guard its symbol.
  * At most TRADER_MAX_ORDERS_PER_DAY orders pass the guard per trading day.
  * The same symbol and side must have been reviewed (review_equity_order or
    review_advanced_order) within TRADER_REVIEW_WINDOW_MINUTES.

Passing the guard does not approve the order: Claude Code's normal permission
prompt still asks the user.
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from trader import config, halt
from trader.journal import Journal

EQUITY_ORDER_TOOLS = {"place_equity_order", "place_advanced_order"}
OPTION_ORDER_TOOLS = {"place_option_order", "exercise_option"}
CRYPTO_ORDER_TOOLS = {"place_crypto_order"}
ORDER_TOOLS = EQUITY_ORDER_TOOLS | OPTION_ORDER_TOOLS | CRYPTO_ORDER_TOOLS
# Reviews are journaled for every asset class so the record is complete. Only
# equity orders *require* a matching review (see evaluate_order).
REVIEW_TOOLS = {"review_equity_order", "review_advanced_order", "review_option_order",
                "preview_crypto_order"}
# Orders priced per share/unit, so notional is quantity x price.
SIZEABLE_ORDER_TOOLS = EQUITY_ORDER_TOOLS | CRYPTO_ORDER_TOOLS
# A US equity option contract is 100 shares: a $3.00 premium is $300 of exposure.
# Sizing a contract as if it were one share under-counts the order 100-fold.
OPTION_CONTRACT_MULTIPLIER = 100
# Option orders and their reviews share one payload, read by OptionOrder, so both
# are journaled at the same size.
OPTION_LEG_TOOLS = {"place_option_order", "review_option_order"}
CONTRACT_LOOKUP_TOOL = "get_option_instruments"


@dataclass
class Verdict:
    allowed: bool
    reason: str
    notional: Optional[float] = None


def tool_suffix(tool_name: str) -> str:
    return tool_name.rsplit("__", 1)[-1]


def is_order_tool(tool: str) -> bool:
    return tool in ORDER_TOOLS or tool.startswith(("place_", "replace_"))


def _number(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    return float(value)


def _positive(value: Any) -> Optional[float]:
    number = _number(value)
    return number if number is not None and math.isfinite(number) and number > 0 else None


@dataclass
class OptionOrder:
    """What the guard needs from a place_option_order or review_option_order payload."""

    legs: List[Dict[str, Any]]
    side: str               # buy: premium is paid, sell: premium is received
    opens: bool             # every leg opens a position; otherwise every leg closes one
    quantity: float
    price: Optional[float]  # per share of the contract, None when the order has no price

    @property
    def notional(self) -> Optional[float]:
        return self.price * self.quantity * OPTION_CONTRACT_MULTIPLIER if self.price else None

    @classmethod
    def parse(cls, tool_input: Dict[str, Any]) -> "OptionOrder":
        """Raises ValueError, with a reason for the user, for an order the guard cannot judge."""
        legs = tool_input.get("legs")
        if not isinstance(legs, list) or not legs or not all(isinstance(leg, dict) for leg in legs):
            raise ValueError("Option order has no legs.")
        sides, effects = ([str(leg.get(key) or "").lower() for leg in legs] for key in ("side", "position_effect"))
        if not set(sides) <= {"buy", "sell"} or not set(effects) <= {"open", "close"} \
                or not all(leg.get("option_id") for leg in legs):
            raise ValueError("Every option leg needs an option_id, a buy/sell side and an open/close position_effect.")
        if ("sell", "open") in zip(sides, effects):
            raise ValueError("Selling an option to open is blocked: the order does not show how much it can lose, "
                             "which can be far more than the premium. Only buying to open, or closing, is allowed.")
        if len(set(effects)) > 1:
            raise ValueError("Closing and opening options in one order is blocked: the net price does not show "
                             "the cost of the new position. Close first, then open.")
        opens = effects[0] == "open"
        side = sides[0]
        if len(legs) > 1:
            direction = str(tool_input.get("direction") or "").lower()
            if direction not in ("debit", "credit"):
                raise ValueError("An option order with several legs needs a debit/credit direction.")
            side = "buy" if direction == "debit" else "sell"
        if opens and side != "buy":
            raise ValueError("An option order that only buys to open cannot be a credit.")
        quantity = _positive(tool_input.get("quantity"))
        if quantity is None or quantity != int(quantity):
            raise ValueError("Option orders need a whole number of contracts.")
        kind = str(tool_input.get("type") or "limit").lower()
        price = _positive(tool_input.get("price")) if kind in ("limit", "stop_limit") else None
        if price is None and kind == "stop_market" and not opens:
            price = _positive(tool_input.get("stop_price"))
        return cls(legs, side, opens, quantity, price)


def option_symbols(legs: List[Dict[str, Any]], journal: Journal) -> List[Optional[str]]:
    """The stock behind each leg; None for a contract that was not looked up."""
    return [journal.contract_symbol(str(leg.get("option_id") or "")) for leg in legs]


def contracts_in(response: Any) -> Dict[str, str]:
    """{option_id: symbol} from a get_option_instruments response, however it is wrapped."""
    if isinstance(response, str):
        try:
            response = json.loads(response)
        except ValueError:
            return {}
        if isinstance(response, str):
            return {}
    if isinstance(response, dict):
        if isinstance(response.get("id"), str) and isinstance(response.get("chain_symbol"), str):
            return {response["id"]: response["chain_symbol"]}
        response = list(response.values())
    found: Dict[str, str] = {}
    if isinstance(response, list):
        for item in response:
            found.update(contracts_in(item))
    return found


def order_fields(tool: str, tool_input: Dict[str, Any], journal: Journal) -> Dict[str, Any]:
    """Symbol, side, quantity, price and size of an order or review, for the journal."""
    if tool in OPTION_LEG_TOOLS:
        legs = tool_input.get("legs")
        symbols = option_symbols([leg for leg in legs if isinstance(leg, dict)], journal) \
            if isinstance(legs, list) else []
        fields: Dict[str, Any] = {"symbol": symbols[0] if len(set(symbols)) == 1 else None}
        try:
            order = OptionOrder.parse(tool_input)
        except ValueError:
            return fields  # blocked, or a review of something the guard would block
        return {**fields, "side": order.side, "quantity": order.quantity, "price": order.price,
                "notional": order.notional}
    symbol = tool_input.get("symbol")
    if tool == "exercise_option":
        symbol = journal.contract_symbol(str(tool_input.get("option_id") or ""))
    return {"symbol": symbol, "side": tool_input.get("side"), "quantity": _number(tool_input.get("quantity")),
            "price": _number(tool_input.get("limit_price")),
            "notional": order_notional(tool_input) if tool in SIZEABLE_ORDER_TOOLS | REVIEW_TOOLS else None}


def order_notional(tool_input: Dict[str, Any]) -> Optional[float]:
    """Dollar value of a stock or crypto order computed only from its own fields."""
    # A dollar_amount short-circuits the quantity x price path, so it has to be
    # a usable number on its own. NaN passes every comparison, and a zero or
    # negative amount reads as a free order; either would wave through whatever
    # quantity and price sit beside it in the same payload.
    dollar_amount = _number(tool_input.get("dollar_amount"))
    if dollar_amount is not None:
        return dollar_amount if math.isfinite(dollar_amount) and dollar_amount > 0 else None
    quantity = _number(tool_input.get("quantity"))
    # A zero or negative price is not a price. Treat it as absent so the order
    # is reported unsizeable and denied, rather than sized at $0 and waved past
    # the cap.
    prices = [p for p in (_number(tool_input.get("limit_price")),
                          _number(tool_input.get("stop_price"))) if p is not None and p > 0]
    if not prices:
        # OCO: only one leg can fill, so the higher price is the most it can be worth.
        legs = [_number(tool_input.get(k)) for k in ("take_profit_limit_price", "stop_loss_stop_price")]
        prices = [max((leg for leg in legs if leg is not None and leg > 0), default=0.0)]
    if quantity is not None and quantity > 0 and prices[0] > 0:
        return quantity * prices[0]
    return None


def evaluate_order(
    tool: str,
    tool_input: Dict[str, Any],
    limits: config.Limits,
    journal: Journal,
    now: Optional[datetime] = None,
) -> Verdict:
    if limits.mode != "live":
        return Verdict(False, (
            "Review-only mode (TRADER_MODE=review): orders are never placed. "
            "Use review_equity_order to check the order, then record the decision with "
            "`python -m trader.journal decide ...`."
        ))
    if tool not in ORDER_TOOLS:
        return Verdict(False, f"{tool} is an order tool this guard does not know, so it is blocked.")
    if tool in OPTION_ORDER_TOOLS and not limits.allow_options:
        return Verdict(False, "Options orders are disabled (set TRADER_ALLOW_OPTIONS=true to enable).")
    if tool in CRYPTO_ORDER_TOOLS and not limits.allow_crypto:
        return Verdict(False, "Crypto orders are disabled (set TRADER_ALLOW_CRYPTO=true to enable).")
    halted = halt.status()
    if tool in OPTION_ORDER_TOOLS:
        verdict = _evaluate_option(tool, tool_input, limits, journal, now)
        if halted["halted"] and verdict.allowed and OptionOrder.parse(tool_input).opens:
            return Verdict(False, f"Trading is halted ({halted['reason']}): nothing may open a position.", verdict.notional)
        return verdict
    symbol = str(tool_input.get("symbol") or "").upper()
    if not symbol:
        return Verdict(False, "Order is missing a symbol.")
    if limits.allowed_symbols and symbol not in limits.allowed_symbols:
        return Verdict(False, f"{symbol} is not in TRADER_ALLOWED_SYMBOLS.")

    side = str(tool_input.get("side") or "").lower()
    if side not in ("buy", "sell"):
        return Verdict(False, "Order is missing a buy/sell side.")
    if side == "buy" and halted["halted"]:
        return Verdict(False, f"Trading is halted ({halted['reason']}): nothing may open a position.")

    notional = order_notional(tool_input)
    if notional is None:
        return Verdict(False, (
            "Cannot size this order: a market order by quantity has no price. "
            "Use a limit order (a marketable limit at the current ask) or dollar_amount."
        ))
    if side == "buy" and notional > limits.max_order_usd:
        return Verdict(False, (
            f"Buy of ${notional:,.2f} exceeds TRADER_MAX_ORDER_USD "
            f"(${limits.max_order_usd:,.2f})."
        ), notional)

    capped = _check_daily_cap(limits, journal, now)
    if capped:
        capped.notional = notional
        return capped

    # Only equity orders require a matching review: the hook in .claude/settings.json
    # does not report option and crypto reviews, so requiring one would block them all.
    if tool in EQUITY_ORDER_TOOLS and journal.latest_review(
            symbol, side, limits.review_window_minutes, now=now) is None:
        return Verdict(False, (
            f"No review_equity_order for {side} {symbol} in the last "
            f"{limits.review_window_minutes} minutes. Review the order first."
        ), notional)

    return Verdict(True, f"Within limits: {side} {symbol} ${notional:,.2f}.", notional)


def _evaluate_option(tool: str, tool_input: Dict[str, Any], limits: config.Limits, journal: Journal,
                     now: Optional[datetime]) -> Verdict:
    if tool == "exercise_option":
        # The cost is the strike x 100 per contract, which is not in the request.
        return Verdict(False, "Exercising an option is blocked: the request does not show what it costs. "
                              "Exercise it in the Robinhood app, or sell the contract instead.")
    try:
        order = OptionOrder.parse(tool_input)
    except ValueError as exc:
        return Verdict(False, str(exc))
    symbols = option_symbols(order.legs, journal)
    if limits.allowed_symbols:
        if None in symbols:
            return Verdict(False, "TRADER_ALLOWED_SYMBOLS is set and the guard does not know which stock this option "
                                  "is on. Look the contract up with get_option_instruments first; if that was done, "
                                  "the hook in .claude/settings.json does not report it (see README).")
        for symbol in symbols:
            if symbol not in limits.allowed_symbols:
                return Verdict(False, f"{symbol} is not in TRADER_ALLOWED_SYMBOLS.")
    notional = order.notional
    if notional is None:
        return Verdict(False, "Cannot size this order: it has no price. Use a limit order.")
    if order.opens and notional > limits.max_order_usd:
        return Verdict(False, (
            f"Buy of ${notional:,.2f} ({order.quantity:g} contracts x {OPTION_CONTRACT_MULTIPLIER} shares) "
            f"exceeds TRADER_MAX_ORDER_USD (${limits.max_order_usd:,.2f})."), notional)
    capped = _check_daily_cap(limits, journal, now)
    if capped:
        capped.notional = notional
        return capped
    return Verdict(True, f"Within limits: {order.side} to {'open' if order.opens else 'close'} "
                         f"{symbols[0] or 'option'} ${notional:,.2f}.", notional)


def _check_daily_cap(limits: config.Limits, journal: Journal, now: Optional[datetime]) -> Optional[Verdict]:
    placed = journal.orders_allowed_today(now=now)
    if placed >= limits.max_orders_per_day:
        return Verdict(False, (
            f"Daily order limit reached ({placed}/{limits.max_orders_per_day}, "
            "TRADER_MAX_ORDERS_PER_DAY)."
        ))
    return None


def deny_output(reason: str) -> Dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": f"Order guard: {reason}",
        }
    }


def handle(event: Dict[str, Any], journal: Optional[Journal] = None,
           limits: Optional[config.Limits] = None, now: Optional[datetime] = None) -> Tuple[Optional[Dict[str, Any]], int]:
    """Process one hook event. Returns (stdout JSON or None, exit code)."""
    hook_event = event.get("hook_event_name")
    tool = tool_suffix(str(event.get("tool_name") or ""))
    tool_input = event.get("tool_input") or {}

    if hook_event == "PostToolUse":
        if tool == CONTRACT_LOOKUP_TOOL:
            (journal or Journal()).remember_contracts(contracts_in(event.get("tool_response")))
        elif tool in REVIEW_TOOLS or is_order_tool(tool):
            journal = journal or Journal()
            journal.log_event(
                "review" if tool in REVIEW_TOOLS else "order_submitted",
                tool=tool,
                **order_fields(tool, tool_input, journal),
                payload={"input": tool_input, "response": event.get("tool_response")},
                now=now,
            )
        return None, 0

    if hook_event != "PreToolUse" or not is_order_tool(tool):
        return None, 0

    try:
        journal = journal or Journal()
        limits = limits or config.load_limits()
        verdict = evaluate_order(tool, tool_input, limits, journal, now=now)
    except Exception as exc:  # fail closed
        return deny_output(f"guard error, order blocked: {exc}"), 0

    journal.log_event(
        "order_allowed" if verdict.allowed else "order_blocked",
        tool=tool,
        **{**order_fields(tool, tool_input, journal), "notional": verdict.notional},
        detail=verdict.reason,
        payload={"input": tool_input},
        now=now,
    )
    if verdict.allowed:
        # No decision: Claude Code's normal permission prompt still applies.
        return None, 0
    return deny_output(verdict.reason), 0


def main() -> int:
    try:
        config.load_env()
        event = json.load(sys.stdin)
        output, code = handle(event)
    except Exception as exc:
        # Unknown state: block if this could have been an order.
        print(f"Order guard failed: {exc}", file=sys.stderr)
        return 2
    if output is not None:
        print(json.dumps(output))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
