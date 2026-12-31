"""The desk sells what the agents bought before the close, also when they no longer run."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from trader import alpaca, autotrader, day_end, desk
from trader.journal import Journal

CLOSE = datetime(2026, 12, 31, 21, 0, tzinfo=timezone.utc)


class Broker:
    def __init__(self):
        self.open = True
        self.owned = {"newsbot-": {}, "autopilot-": {"NVDA": 16, "SOXL": 102}}
        self.sold, self.refuse, self.down = [], set(), False

    def market_clock(self):
        return {"is_open": self.open, "next_close": CLOSE.isoformat()}

    def owned_positions(self, prefix):
        if self.down:
            raise RuntimeError("Alpaca HTTP 503")
        return {s: {"qty": q, "open_order_ids": []} for s, q in self.owned[prefix].items()}

    def close_owned(self, prefix, symbol):
        if symbol in self.refuse:
            raise alpaca.FlattenError(f"{symbol}: held")
        if (prefix, symbol) not in self.sold:
            self.sold.append((prefix, symbol))
        return {"id": f"flat-{symbol}", "qty": str(self.owned[prefix][symbol]), "status": "accepted"}


class Fixture:
    def __init__(self, path):
        self.broker, self.journal, self.told, self.running = Broker(), Journal(path), [], set()
        agents = [day_end.Agent(name, prefix, lambda: 10, lambda name=name: name in self.running)
                  for name, prefix in (("news bot", "newsbot-"), ("autopilot", "autopilot-"))]
        self.watch = day_end.DayEnd(agents, self.journal, self.told.append, self.broker, now=lambda: self.time)

    def at(self, minutes_before_close):
        self.time = CLOSE - timedelta(minutes=minutes_before_close)
        self.watch.check()
        return sorted(symbol for _, symbol in self.broker.sold)


@pytest.fixture
def end(tmp_path):
    return Fixture(tmp_path / "j.db")


def test_a_stopped_autopilots_shares_are_sold_before_the_close(end):
    assert end.at(11) == []
    assert end.at(10) == ["NVDA", "SOXL"]
    rows = end.journal.events(5)
    assert [r["kind"] for r in rows] == ["day_end", "day_end"]
    assert "selling 16 NVDA before the close: the autopilot bought it today" in {r["detail"] for r in rows}


def test_a_stopped_news_bots_shares_are_sold_too(end):
    end.broker.owned = {"newsbot-": {"AMD": 3}, "autopilot-": {}}
    end.at(9)
    assert end.broker.sold == [("newsbot-", "AMD")]


def test_an_agent_that_still_runs_gets_to_do_it_itself_first(end):
    end.running.add("autopilot")
    assert end.at(9) == []
    assert end.at(8) == ["NVDA", "SOXL"]  # it did not, or it runs in signals mode


def test_nothing_is_sold_while_the_market_is_closed(end):
    end.broker.open = False
    assert end.at(5) == []


def test_each_sale_is_reported_once(end):
    end.at(9), end.at(8), end.at(7)
    assert len(end.journal.events(10)) == 2


def test_one_refusal_stops_nothing_and_is_tried_again(end):
    end.broker.refuse = {"NVDA"}
    assert end.at(9) == end.at(8.5) == ["SOXL"]
    assert end.told == ["The autopilot's NVDA is not sold yet: NVDA: held. Trying again until the market closes"]
    end.broker.refuse = set()
    assert end.at(8) == ["NVDA", "SOXL"]


def test_it_says_so_when_alpaca_cannot_answer(end):
    end.broker.down = True
    end.at(9), end.at(8)
    assert len(end.told) == 2 and "Could not look up what the autopilot still holds: Alpaca HTTP 503" in end.told[1]
    end.broker.down = False
    assert end.at(7) == ["NVDA", "SOXL"]


def test_the_desk_watches_both_agents_and_shows_the_sale(tmp_path, monkeypatch):
    """A desk restarted in signals mode, which is when the shares used to be left behind."""
    monkeypatch.setenv("AUTOPILOT_FLATTEN_MINUTES", "20")
    monkeypatch.delenv("NEWSBOT_FLATTEN_MINUTES", raising=False)
    journal = Journal(tmp_path / "desk.db")
    watch = desk.create_app(journal=journal, background=False).state.day_end
    assert [(a.name, a.prefix, a.minutes(), a.running()) for a in watch.agents] == [
        ("news bot", "newsbot-", 10, False), ("autopilot", "autopilot-", 20, False)]
    watch.broker, watch.now = Broker(), lambda: CLOSE - timedelta(minutes=15)
    watch.check()
    shown = [desk.journal_event(row) for row in journal.events(5)]
    assert {e["type"] for e in shown} == {"flatten"} and all(e["message"].startswith("DESK selling") for e in shown)


def test_the_running_desk_checks_by_itself(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    checked = []
    for name in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY"):
        monkeypatch.setenv(name, "k")
    monkeypatch.delenv("DESK_DEMO_MODE", raising=False)
    monkeypatch.setattr(alpaca, "_request", lambda *a, **k: pytest.fail("no network in tests"))
    monkeypatch.setattr(day_end.DayEnd, "check", lambda self: checked.append(1))
    for loop in ("_quote_loop", "_account_loop", "_journal_loop", "_newsbot_loop"):
        monkeypatch.setattr(desk.Hub, loop, lambda self: desk.asyncio.sleep(0))
    monkeypatch.setattr(desk.workbench.Workbench, "loops", lambda self: [])
    with TestClient(desk.create_app(journal=Journal(tmp_path / "d.db"), background=True, start_agents=False)):
        for _ in range(100):
            if checked:
                break
            desk.time.sleep(0.02)
    assert checked


def test_only_the_agents_own_shares_are_sold_and_only_once(tmp_path, monkeypatch):
    """The whole way through trader.alpaca: 16 NVDA of the autopilot's, next to 100 of yours."""
    legs = [{"id": "target", "side": "sell", "filled_qty": "0", "status": "new"},
            {"id": "stop", "side": "sell", "filled_qty": "0", "status": "held"}]
    orders = [{"id": "a", "symbol": "NVDA", "side": "buy", "filled_qty": "16", "status": "filled",
               "client_order_id": "autopilot-1", "legs": legs},
              {"id": "b", "symbol": "NVDA", "side": "buy", "filled_qty": "100", "status": "filled",
               "client_order_id": "desk-1"}]
    sent = []

    def submit(payload):
        assert all(leg["status"] == "canceled" for leg in legs)  # or Alpaca refuses: the shares are reserved
        sent.append(payload)
        orders.append({"id": "c", "symbol": "NVDA", "side": "sell", "filled_qty": payload["qty"],
                       "status": "filled", "client_order_id": payload["client_order_id"]})
        return {"id": "c", "status": "accepted", "qty": payload["qty"]}

    monkeypatch.setattr(alpaca, "market_clock", lambda: {"is_open": True, "next_close": CLOSE.isoformat()})
    monkeypatch.setattr(alpaca, "orders", lambda **kwargs: orders)
    monkeypatch.setattr(alpaca, "positions", lambda: [{"symbol": "NVDA", "qty": "116"}])
    monkeypatch.setattr(alpaca, "cancel_order", lambda oid: [leg.update(status="canceled") for leg in legs if leg["id"] == oid])
    monkeypatch.setattr(alpaca, "submit_order", submit)
    monkeypatch.setattr(alpaca.time, "sleep", lambda seconds: None)
    watch = day_end.DayEnd([day_end.Agent("autopilot", "autopilot-", lambda: 10, lambda: False)],
                           Journal(tmp_path / "j.db"), pytest.fail, now=lambda: CLOSE - timedelta(minutes=9))
    watch.check(), watch.check()
    assert [(p["symbol"], p["side"], p["qty"]) for p in sent] == [("NVDA", "sell", "16")]


@pytest.mark.parametrize("value", ["nan", "inf"])
def test_a_setting_that_cannot_be_read_does_not_stop_the_sale(tmp_path, monkeypatch, value):
    monkeypatch.setenv("AUTOPILOT_FLATTEN_MINUTES", "20")
    watch = desk.create_app(journal=Journal(tmp_path / "desk.db"), background=False).state.day_end
    watch.broker, watch.now = Broker(), lambda: CLOSE - timedelta(minutes=9)
    monkeypatch.setenv("AUTOPILOT_FLATTEN_MINUTES", value)
    watch.check()
    assert sorted(symbol for _, symbol in watch.broker.sold) == ["NVDA", "SOXL"]


def test_zero_minutes_still_sells_before_the_close(monkeypatch):
    monkeypatch.setenv("AUTOPILOT_FLATTEN_MINUTES", "0")
    assert autotrader.Limits.from_env().flatten_minutes == 1


def test_the_desk_says_when_alpacas_clock_stays_silent(end):
    def silent():
        raise RuntimeError("Alpaca HTTP 503")
    working, end.broker.market_clock = end.broker.market_clock, silent
    for minutes in (12, 11.5, 11):
        end.at(minutes)
    assert end.told == [], "one missed answer is not worth an alarm"
    end.at(10.5), end.at(10)
    [said] = end.told
    assert "market clock does not answer: Alpaca HTTP 503" in said
    end.broker.market_clock = working
    assert end.at(9.5) == ["NVDA", "SOXL"]
