from datetime import datetime, timedelta, timezone

import pytest

from trader import alpaca, halt, options, orders, proposals, tools
from trader.proposals import ProposalError, approve

BUY = {"symbol": "NVDA", "side": "buy", "qty": 5, "stop_loss": 95.0}


@pytest.fixture
def desk(monkeypatch):
    d = tools.Desk.open()
    d.price = 100.0
    d.quotes = lambda symbols: {s: {"last": d.price} for s in symbols}
    d.sent = []
    monkeypatch.delenv("DESK_DEMO_MODE", raising=False)
    monkeypatch.setattr(alpaca, "account_mode", lambda: "paper")
    monkeypatch.setattr(orders, "preview", lambda raw, quote=None: orders.assess(
        orders.normalize(raw), last=d.price, held=0, equity=10_000, cash=10_000))
    monkeypatch.setattr(orders, "place", lambda raw, client_order_id: d.sent.append((raw, client_order_id)) or {"order": {"id": "1"}})
    return d


def file(desk, raw=BUY, destination="alpaca"):
    return proposals.propose_order(desk.proposals, raw, destination, "because", "copilot", desk.portfolios, desk.quotes)["id"]


def go(desk, pid, **kw):
    return approve(desk.proposals, pid, desk.portfolios, quotes=desk.quotes, **kw)


def test_approval_sends_exactly_once(desk):
    pid = file(desk)
    assert desk.sent == []
    assert go(desk, pid)["status"] == "sent"
    with pytest.raises(ProposalError, match="already sent"):
        go(desk, pid)
    assert len(desk.sent) == 1 and desk.sent[0][1].startswith(f"copilot-{pid}-")


def test_two_clicks_at_once_send_one_order(desk):
    from concurrent.futures import ThreadPoolExecutor

    pid = file(desk)

    def click(_):
        try:
            return go(desk, pid)["status"]
        except ProposalError as exc:
            return str(exc)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(click, range(8)))
    assert results.count("sent") == 1 and len(desk.sent) == 1


def test_expired_rejected_and_moved_prices_are_not_sent(desk):
    old = desk.proposals.add("stock", "alpaca paper", "NVDA", 100, BUY, {}, "x", "copilot", now=datetime.now(timezone.utc) - timedelta(minutes=16))
    rejected = file(desk)
    desk.proposals.reject(rejected)
    moved = file(desk)
    desk.price = 101.5
    for pid, says in ((old["id"], "expired"), (rejected, "rejected"), (moved, r"moved \+1.50%")):
        with pytest.raises(ProposalError, match=says):
            go(desk, pid)
    desk.price = 100.0
    with pytest.raises(ProposalError, match="already stale"):
        go(desk, moved)
    assert desk.sent == []


def test_a_paper_proposal_never_becomes_a_live_order(desk, monkeypatch):
    pid = file(desk)
    monkeypatch.setattr(alpaca, "account_mode", lambda: "live")
    with pytest.raises(ProposalError, match="alpaca paper.*alpaca live"):
        go(desk, pid, confirm_live=True)
    live = file(desk)
    with pytest.raises(ProposalError, match="REAL|real money"):
        go(desk, live)
    assert desk.proposals.get(live)["status"] == "pending" and desk.sent == []
    assert go(desk, live, confirm_live=True)["status"] == "sent"


def test_a_failed_order_says_why_and_is_not_retried(desk, monkeypatch):
    pid = file(desk)

    def refuse(raw, client_order_id):
        raise orders.OrderError("Alpaca said no")
    monkeypatch.setattr(orders, "place", refuse)
    with pytest.raises(ProposalError, match="said no"):
        go(desk, pid)
    p = desk.proposals.get(pid)
    assert (p["status"], p["result"]["reason"]) == ("failed", "Alpaca said no")


def test_local_portfolio(desk):
    plain = {"symbol": "NVDA", "side": "buy", "qty": 5}
    pid = file(desk, plain, "default")
    assert go(desk, pid)["status"] == "sent" and desk.portfolios.held("default", "NVDA") == 5
    for raw, says in (({**plain, "qty": 90_000}, "in cash"), ({**plain, "type": "limit", "limit_price": 99}, "plain market"),
                      ({**plain, "side": "sell", "qty": 6}, "short position")):
        with pytest.raises(ProposalError, match=says):
            file(desk, raw, "default")
    pid = file(desk, plain, "default")
    halt.halt("stop")
    with pytest.raises(ProposalError, match="stop"):
        go(desk, pid)
    assert desk.portfolios.held("default", "NVDA") == 5


def test_an_agents_buy_needs_a_stop(desk):
    call = lambda ticket: tools.call(desk, "propose_order", {"ticket": ticket, "thesis": "a long enough reason", "confidence": 0.5})
    text, failed = call({"symbol": "NVDA", "side": "buy", "qty": 1})
    assert failed and "stop_loss" in text and desk.proposals.list() == []
    text, failed = call({"symbol": "NVDA", "side": "buy", "qty": 1, "stop_loss": 95.0})
    assert not failed and desk.journal.decisions(1)[0]["stop"] == 95


def test_options_proposals_are_paper_only_and_covered(desk, monkeypatch):
    from datetime import date

    expiry = date.today() + timedelta(days=40)
    leg = lambda side, strike, price: {"symbol": options.occ_symbol("NVDA", expiry, "call", strike), "side": side, "qty": 1, "price": price}
    add = lambda legs: proposals.propose_options(desk.proposals, legs, 3.0, "because", "copilot", desk.quotes)
    with pytest.raises(ProposalError, match="known worst case"):
        add([leg("sell", 110, 2.0)])
    pid = add([leg("buy", 100, 5.0), leg("sell", 110, 2.0)])["id"]
    placed = []
    monkeypatch.setattr(options, "place", lambda legs, limit: placed.append(limit) or {"order": {"id": "1"}})
    assert go(desk, pid)["status"] == "sent" and placed == [3.0]
    monkeypatch.setattr(alpaca, "account_mode", lambda: "live")
    with pytest.raises(ProposalError, match="paper only"):
        add([leg("buy", 100, 5.0)])


def test_the_queue_is_bounded(desk, monkeypatch):
    monkeypatch.setattr(proposals, "MAX_PENDING", 2)
    file(desk), file(desk)
    with pytest.raises(ProposalError, match="already waiting"):
        file(desk)
