"""Regressions for the execution-path findings: A (stop/start), B (flatten), C (caps).

Each test asserts the INTENDED SAFE BEHAVIOUR. Unfixed findings carry
`xfail(strict=True)`, so the moment the behaviour is corrected the test reports
XPASS and the build goes red until the marker is removed. Remove the marker in
the same commit as the fix.
"""

from __future__ import annotations

import asyncio
import threading

import pytest

from trader import alpaca
from trader.autotrader import AutoTrader, Limits, RunConfig
from .conftest import NOW, FakeBroker, decision, wait_for

LIMITS = Limits(min_confidence=0.5, max_trades_per_day=5, cooldown_minutes=0,
                min_price=5, entry_cutoff_minutes=15, flatten_minutes=10)


def _pilot(journal, portfolios, broker, analyze):
    return AutoTrader(journal, portfolios, analyze=analyze, broker=broker,
                      limits=LIMITS, now=lambda: NOW,
                      quotes=lambda syms: {s: {"last": 100.0} for s in syms},
                      universe=lambda: ["NVDA"])


# --- A1: the autopilot must not trade after it is switched OFF --------------


def test_a1_no_order_is_placed_after_stop(journal, portfolios):
    broker = FakeBroker(mode="paper")
    entered, release = threading.Event(), threading.Event()

    def slow_analyze(symbol, capital, held, capital_source=None):
        entered.set()
        release.wait(timeout=30)      # the worker is mid-cycle while OFF is pressed
        return decision(symbol=symbol)

    pilot = _pilot(journal, portfolios, broker, slow_analyze)

    async def drive():
        await pilot.start(RunConfig(["AAA"], 60, "paper", "default"))
        # Yield to the loop so the _loop task can reach run_cycle. A blocking
        # Event.wait() here would stall the event loop and deadlock the test.
        for _ in range(200):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set(), "the cycle never started"

        await pilot.stop()
        # Observed inside the loop: asyncio.run's teardown waits for the
        # executor, so anything measured after it would already include the
        # orphaned worker's output.
        at_stop = (pilot.status()["running"], len(broker.orders))
        release.set()                           # the orphaned worker resumes
        placed = await asyncio.to_thread(broker.submitted.wait, 1.0)
        return at_stop, placed

    (running, orders_at_stop), placed = asyncio.run(drive())

    assert running is False and orders_at_stop == 0
    assert not placed, (
        f"autopilot submitted {[o['symbol'] for o in broker.orders]} after stop() "
        "returned and status() reported running=False"
    )


def test_a1b_concurrent_starts_leave_no_orphan_task(journal, portfolios):
    """After stop(), no autopilot loop may still be alive.

    The orphan needs a task to already exist, so start()'s `await self.stop()`
    genuinely suspends: the second start then sees self._task is None, installs
    its own task, and the first start overwrites the handle on resume. The
    stranded loop is asleep in its interval rather than visibly trading, so the
    assertion is on the surviving task, not on a cycle count.
    """
    broker = FakeBroker(mode="paper")
    pilot = _pilot(journal, portfolios, broker,
                   lambda *a, **k: decision(rec="HOLD", qty=0))

    def live_loops():
        return [t for t in asyncio.all_tasks()
                if t is not asyncio.current_task() and not t.done()
                and t.get_coro().__qualname__ == "AutoTrader._loop"]

    async def drive():
        await pilot.start(RunConfig(["AAA"], 60, "signals", "default"))
        await asyncio.sleep(0.05)                   # a task now exists to await
        await asyncio.gather(
            pilot.start(RunConfig(["BBB"], 60, "signals", "default")),
            pilot.start(RunConfig(["CCC"], 60, "signals", "default")),
        )
        await asyncio.sleep(0.05)
        await pilot.stop()
        await asyncio.sleep(0.05)
        survivors = live_loops()
        for task in survivors:                      # never leak into other tests
            task.cancel()
        return survivors

    survivors = asyncio.run(drive())
    assert pilot.status()["running"] is False

    assert survivors == [], (
        f"{len(survivors)} AutoTrader._loop task(s) still running after stop(), "
        "with status() reporting running=False; nothing holds a reference, so no "
        "later stop() can reach them"
    )


# --- B: flattening must not double-sell or strand a working entry -----------


def test_b1_flatten_does_not_sell_an_already_exited_position(monkeypatch):
    """The stop-loss leg fills in the window between the read and the cancel."""
    state = {"leg_filled": False}

    def fake_request(method, url, **kwargs):
        if method == "GET" and "/v2/orders" in url:
            return [{
                "id": "parent", "symbol": "NVDA", "side": "buy", "status": "filled",
                "filled_qty": "5", "client_order_id": "newsbot-abc",
                "legs": [{"id": "sl", "symbol": "NVDA", "side": "sell",
                          "status": "filled" if state["leg_filled"] else "held",
                          "filled_qty": "5" if state["leg_filled"] else "0"}],
            }]
        if method == "DELETE" and "/v2/orders/" in url:
            state["leg_filled"] = True        # the leg had already filled
            raise alpaca.requests.HTTPError("422 order is not cancelable")
        if method == "POST" and url.endswith("/v2/orders"):
            sent.append(kwargs.get("json") or {})
            return {"id": "sell-1", "status": "accepted"}
        return {}

    sent: list[dict] = []
    monkeypatch.setattr(alpaca, "_request", fake_request)
    monkeypatch.delenv("ALPACA_TRADING_BASE_URL", raising=False)

    alpaca.flatten_owned("newsbot-", wait_seconds=0)

    assert sent == [], (
        f"flatten sold {sent[0]['qty'] if sent else 0} shares after the bracket exit "
        "had already closed the position"
    )


def test_b2_flatten_cancels_a_working_buy_entry(monkeypatch):
    cancelled: list[str] = []

    def fake_request(method, url, **kwargs):
        if method == "GET" and "/v2/orders" in url:
            return [{"id": "entry-1", "symbol": "NVDA", "side": "buy",
                     "status": "canceled" if cancelled else "new",
                     "filled_qty": "0", "client_order_id": "newsbot-xyz", "legs": []}]
        if method == "DELETE" and "/v2/orders/" in url:
            cancelled.append(url.rsplit("/", 1)[-1])
            return {}
        return {}

    monkeypatch.setattr(alpaca, "_request", fake_request)
    monkeypatch.delenv("ALPACA_TRADING_BASE_URL", raising=False)

    alpaca.flatten_owned("newsbot-", wait_seconds=0)

    assert "entry-1" in cancelled, (
        "the unfilled buy entry was left working; it can still fill after the "
        "agent considers the session flat"
    )


def test_b3_flatten_retry_reuses_one_idempotency_key(monkeypatch):
    sent: list[dict] = []
    calls = {"n": 0}

    def fake_request(method, url, **kwargs):
        if method == "GET" and "/v2/orders" in url:
            return [{"id": "p", "symbol": "NVDA", "side": "buy", "status": "filled",
                     "filled_qty": "5", "client_order_id": "newsbot-abc", "legs": []}]
        if method == "GET" and url.endswith("/v2/positions"):
            return [{"symbol": "NVDA", "qty": "5"}]
        if method == "POST" and url.endswith("/v2/orders"):
            sent.append(kwargs.get("json") or {})
            calls["n"] += 1
            if calls["n"] == 1:
                raise alpaca.requests.HTTPError("502 Bad Gateway")  # accepted, then lost
            return {"id": "sell-2", "status": "accepted"}
        return {}

    monkeypatch.setattr(alpaca, "_request", fake_request)
    monkeypatch.delenv("ALPACA_TRADING_BASE_URL", raising=False)

    alpaca.flatten_owned("newsbot-", wait_seconds=1.0)

    ids = [o.get("client_order_id") for o in sent]
    assert len(set(ids)) == 1, (
        f"retry used {len(set(ids))} different client_order_ids ({ids}); the broker "
        "cannot dedupe them, so an accepted-then-retried sell executes twice"
    )


class FakeAlpaca:
    """Alpaca's order book behind alpaca._request: cancels take effect after a delay, a
    client_order_id is accepted once, and a sale changes the account's position."""

    def __init__(self, held, *orders):
        self.held, self.orders, self.sales = held, list(orders), []
        self.on_cancel = lambda order: order.update(status="canceled")
        self.on_post = lambda order: None
        self.reads = 0

    def find(self, order_id):
        return next(x for o in self.orders for x in [o, *o.get("legs", [])] if x["id"] == order_id)

    def __call__(self, method, url, **kwargs):
        import copy

        if method == "GET" and url.endswith("/v2/orders"):
            self.reads += 1
            return copy.deepcopy(self.orders)
        if method == "GET" and url.endswith("/v2/positions"):
            return [{"symbol": "NVDA", "qty": str(self.held)}] if self.held else []
        if method == "DELETE":
            return self.on_cancel(self.find(url.rsplit("/", 1)[-1]))
        assert method == "POST"
        payload = kwargs["json"]
        if any(o["client_order_id"] == payload["client_order_id"] for o in self.orders):
            raise alpaca.requests.HTTPError("422 client_order_id must be unique")
        order = {**payload, "id": f"sale-{len(self.sales)}", "status": "filled", "filled_qty": payload["qty"]}
        self.orders.append(order)
        self.sales.append(int(payload["qty"]))
        self.held -= int(payload["qty"])
        self.on_post(order)
        return order


def _bracket(filled="5", status="filled", legs=("new", "held")):
    return {"id": "entry", "symbol": "NVDA", "side": "buy", "status": status, "filled_qty": filled,
            "client_order_id": "newsbot-abc",
            "legs": [{"id": f"leg{i}", "symbol": "NVDA", "side": "sell", "status": s, "filled_qty": "0"}
                     for i, s in enumerate(legs)]}


@pytest.fixture
def exchange(monkeypatch):
    def install(held, *orders):
        fake = FakeAlpaca(held, *orders)
        monkeypatch.setattr(alpaca, "_request", fake)
        monkeypatch.setattr(alpaca.time, "sleep", lambda s: None)
        return fake
    return install


def test_b1_a_stop_that_fills_while_being_canceled_is_not_sold_again(exchange):
    """The cancel is accepted, the leg sits in pending_cancel, then fills after all."""
    fake = exchange(105, _bracket())          # 5 of the bot's, 100 of your own
    fake.on_cancel = lambda order: order.update(status="pending_cancel")
    sold_early = []

    def read_then_fill(method, url, **kwargs):
        if fake.reads == 3 and fake.held == 105:
            sold_early.extend(fake.sales)
            fake.find("leg1").update(status="filled", filled_qty="5")
            fake.find("leg0").update(status="canceled")
            fake.held = 100
        return fake(method, url, **kwargs)

    alpaca._request = read_then_fill
    assert alpaca.close_owned("newsbot-", "NVDA") is None
    assert sold_early == [] and fake.sales == [] and fake.held == 100


def test_b1_orders_that_never_finish_canceling_are_reported_not_sold_over(exchange):
    fake = exchange(105, _bracket())
    fake.on_cancel = lambda order: order.update(status="pending_cancel")
    with pytest.raises(alpaca.FlattenError, match="not canceled yet.*check the position"):
        alpaca.flatten_owned("newsbot-", wait_seconds=0)
    assert fake.sales == []


def test_b1_never_sells_more_than_the_account_holds(exchange):
    """You already sold the bot's shares by hand: selling them again would open a short."""
    fake = exchange(0, _bracket(legs=("canceled", "canceled")))
    assert alpaca.flatten_owned("newsbot-") == [] and fake.sales == []


def test_b2_a_partly_filled_entry_is_canceled_and_its_shares_sold(exchange):
    fake = exchange(103, _bracket(filled="2", status="partially_filled", legs=("held", "held")))

    def one_more_share_fills(order):
        order["status"] = "canceled"
        if order["id"] == "entry":
            order["filled_qty"] = "3"

    fake.on_cancel = one_more_share_fills
    alpaca.flatten_owned("newsbot-")
    assert fake.sales == [3] and fake.held == 100


def test_b3_a_sale_whose_answer_was_lost_is_not_repeated(exchange):
    fake = exchange(105, _bracket(legs=("canceled", "canceled")))

    def lose_the_answer(order):
        raise alpaca.requests.ConnectionError("connection reset")

    fake.on_post = lose_the_answer
    [order] = alpaca.flatten_owned("newsbot-", wait_seconds=0)
    assert order["qty"] == "5" and fake.sales == [5]
    assert alpaca.flatten_owned("newsbot-") == [] and fake.held == 100


def test_b3_two_processes_closing_at_once_sell_once(exchange, monkeypatch):
    """The bot and its cron backup both flatten ten minutes before the close."""
    fake = exchange(105, _bracket(legs=("canceled", "canceled")))
    both_counted, lock = threading.Barrier(2), threading.Lock()
    first_sale = threading.local()

    def request(method, url, **kwargs):
        if method == "POST" and not getattr(first_sale, "seen", False):
            first_sale.seen = True
            both_counted.wait(timeout=5)      # both have read 5 shares and are about to sell
        with lock:
            return fake(method, url, **kwargs)

    monkeypatch.setattr(alpaca, "_request", request)
    threads = [threading.Thread(target=alpaca.flatten_owned, args=("newsbot-",)) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert fake.sales == [5] and fake.held == 100


def test_b3_shares_bought_after_a_close_can_be_closed_too(exchange):
    fake = exchange(105, _bracket(legs=("canceled", "canceled")))
    alpaca.flatten_owned("newsbot-")
    fake.orders.append({**_bracket(legs=()), "id": "entry2", "client_order_id": "newsbot-later"})
    fake.held += 5
    alpaca.flatten_owned("newsbot-")
    assert fake.sales == [5, 5] and fake.held == 100


# --- C: the account-wide live cap must actually bound the account -----------


def test_c1a_concurrent_live_buys_cannot_exceed_the_daily_cap(monkeypatch):
    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDERS_PER_DAY", "1")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDER_USD", "100000")

    accepted: list[dict] = []
    both_have_counted = threading.Barrier(2)

    def fake_request(method, url, **kwargs):
        if "/v2/orders" in url and method == "GET":
            # The race window is between reading the day's orders and POSTing.
            # Hold both callers here so each sees the same remaining allowance,
            # which is exactly what two agents in separate processes do. A
            # correct fix serializes the whole check-and-send, so the second
            # caller never arrives: the timeout is the FIXED path, not a
            # failure, and is caught rather than asserted.
            snapshot = list(accepted)
            try:
                both_have_counted.wait(timeout=1.0)
            except threading.BrokenBarrierError:
                pass
            return snapshot
        if "/trades/latest" in url:
            return {"trade": {"p": 10.0}}
        if url.endswith("/v2/account"):
            return {"equity": "100000", "last_equity": "100000"}
        if method == "POST" and url.endswith("/v2/orders"):
            accepted.append({"side": "buy", "status": "accepted"})
            return {"id": f"o{len(accepted)}", "status": "accepted"}
        return {}

    monkeypatch.setattr(alpaca, "_request", fake_request)

    refused: list[alpaca.LiveLimitError] = []
    crashed: list[BaseException] = []

    def submit():
        try:
            alpaca.submit_order({"symbol": "NVDA", "qty": "1", "side": "buy",
                                 "type": "market", "time_in_force": "day"})
        except alpaca.LiveLimitError as exc:
            refused.append(exc)
        except BaseException as exc:                      # noqa: BLE001
            crashed.append(exc)

    threads = [threading.Thread(target=submit) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)

    # Without this, two dead workers leave accepted empty and the cap assertion
    # below passes while nothing was ever submitted.
    assert not crashed, f"worker raised an unexpected exception: {crashed!r}"
    assert not any(t.is_alive() for t in threads), "a worker never finished"
    assert len(accepted) + len(refused) == 2, (
        f"both workers must reach a verdict: {len(accepted)} sent, "
        f"{len(refused)} refused"
    )

    assert len(accepted) == 1, (
        f"{len(accepted)} live buys were accepted against "
        "ALPACA_LIVE_MAX_ORDERS_PER_DAY=1"
    )
    assert len(refused) == 1, "the second buy should be refused by the daily cap"


def _child_submit(barrier, ledger, errors):
    """Run one live buy in a separate OS process against a shared fake broker."""
    from trader import alpaca as child_alpaca

    def fake_request(method, url, **kwargs):
        if "/v2/orders" in url and method == "GET":
            snapshot = [dict(o) for o in ledger]
            try:
                barrier.wait(timeout=2.0)
            except Exception:                              # noqa: BLE001
                pass            # serialized correctly: the sibling never arrived
            return snapshot
        if "/trades/latest" in url:
            return {"trade": {"p": 10.0}}
        if url.endswith("/v2/account"):
            return {"equity": "100000", "last_equity": "100000"}
        if method == "POST" and url.endswith("/v2/orders"):
            ledger.append({"side": "buy", "status": "accepted"})
            return {"id": "o", "status": "accepted"}
        return {}

    child_alpaca._request = fake_request
    try:
        child_alpaca.submit_order({"symbol": "NVDA", "qty": "1", "side": "buy",
                                   "type": "market", "time_in_force": "day"})
    except child_alpaca.LiveLimitError:
        pass
    except BaseException as exc:                           # noqa: BLE001
        errors.append(repr(exc))


def test_c1a_cross_process_live_buys_cannot_exceed_the_daily_cap(monkeypatch):
    import multiprocessing

    if multiprocessing.get_start_method(allow_none=True) != "fork" and \
            "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("needs the fork start method to share the patched environment")

    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDERS_PER_DAY", "1")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDER_USD", "100000")

    ctx = multiprocessing.get_context("fork")
    with ctx.Manager() as manager:
        ledger, errors = manager.list(), manager.list()
        barrier = ctx.Barrier(2)
        procs = [ctx.Process(target=_child_submit, args=(barrier, ledger, errors))
                 for _ in range(2)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=30)

        alive = [p for p in procs if p.is_alive()]
        for p in alive:
            p.kill()
            p.join(timeout=5)
        assert not alive, "a child process hung"
        assert list(errors) == [], f"child raised unexpectedly: {list(errors)}"
        assert [p.exitcode for p in procs] == [0, 0], (
            f"child exit codes {[p.exitcode for p in procs]}")
        assert len(ledger) == 1, (
            f"{len(ledger)} live buys were accepted across two processes against "
            "ALPACA_LIVE_MAX_ORDERS_PER_DAY=1")


def test_c1b_a_partially_filled_then_cancelled_buy_still_counts(monkeypatch):
    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDERS_PER_DAY", "1")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDER_USD", "100000")

    def fake_request(method, url, **kwargs):
        if "/v2/orders" in url and method == "GET":
            # 25 shares really were bought before the operator cancelled the rest.
            return [{"side": "buy", "status": "canceled", "filled_qty": "25"}]
        if "/trades/latest" in url:
            return {"trade": {"p": 10.0}}
        if url.endswith("/v2/account"):
            return {"equity": "100000", "last_equity": "100000"}
        return {}

    monkeypatch.setattr(alpaca, "_request", fake_request)

    with pytest.raises(alpaca.LiveLimitError, match="daily buy limit"):
        alpaca.check_live_buy({"symbol": "NVDA", "qty": "1", "side": "buy"})


class LiveBuys:
    """The live account behind alpaca._request, with a say in how each buy is answered."""

    def __init__(self, monkeypatch, cap):
        for name, value in (("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets"),
                            ("ALPACA_LIVE_TRADING", "true"), ("ALPACA_LIVE_MAX_ORDERS_PER_DAY", str(cap)),
                            ("ALPACA_LIVE_MAX_ORDER_USD", "100000")):
            monkeypatch.setenv(name, value)
        self.listed, self.sent, self.failure = [], [], None
        monkeypatch.setattr(alpaca, "_request", self)

    def __call__(self, method, url, **kwargs):
        if "/trades/latest" in url:
            return {"trade": {"p": 10.0}}
        if url.endswith("/v2/account"):
            return {"equity": "100000", "last_equity": "100000"}
        if method == "GET":
            return list(self.listed)
        self.sent.append(kwargs["json"])
        if self.failure:
            raise self.failure
        return {"id": "o", "status": "accepted"}

    def buy(self, order_id=None):
        payload = {"symbol": "NVDA", "qty": "1", "side": "buy", "type": "market", "time_in_force": "day"}
        return alpaca.submit_order({**payload, **({"client_order_id": order_id} if order_id else {})})


def _http_error(status):
    response = alpaca.requests.Response()
    response.status_code = status
    return alpaca.AlpacaAPIError(f"HTTP {status}", response=response)


def test_c1a_a_buy_alpaca_does_not_list_yet_still_counts(monkeypatch):
    live = LiveBuys(monkeypatch, cap=1)
    live.buy("a")
    with pytest.raises(alpaca.LiveLimitError, match="1/1.*not listed by Alpaca"):
        live.buy("b")
    assert len(live.sent) == 1


def test_c1a_a_listed_buy_is_not_counted_twice_and_an_unfilled_cancel_frees_its_place(monkeypatch):
    live = LiveBuys(monkeypatch, cap=2)
    live.buy("a")
    live.listed = [{"client_order_id": "a", "side": "buy", "status": "filled", "filled_qty": "1"}]
    live.buy("b")
    live.listed.append({"client_order_id": "b", "side": "buy", "status": "canceled", "filled_qty": "0"})
    live.buy("c")
    with pytest.raises(alpaca.LiveLimitError, match="2/2"):
        live.buy("d")


@pytest.mark.parametrize("failure, counts", [
    (_http_error(403), False),                                     # Alpaca said no
    (_http_error(502), True),                                      # it may have gone through
    (alpaca.requests.Timeout("read timed out"), True),
])
def test_c1a_a_failed_buy_counts_unless_alpaca_refused_it(monkeypatch, failure, counts):
    live = LiveBuys(monkeypatch, cap=1)
    live.failure = failure
    with pytest.raises(type(failure)):
        live.buy("a")
    live.failure = None
    if counts:
        with pytest.raises(alpaca.LiveLimitError):
            live.buy("b")
    else:
        live.buy("b")


def test_c1a_a_refused_duplicate_keeps_the_first_buys_place(monkeypatch):
    """A re-delivered headline reuses its order id; Alpaca refuses it, but the first stands."""
    live = LiveBuys(monkeypatch, cap=2)
    live.buy("news-1")
    live.failure = _http_error(422)
    with pytest.raises(alpaca.AlpacaAPIError):
        live.buy("news-1")
    live.failure = None
    live.buy("news-2")
    with pytest.raises(alpaca.LiveLimitError, match="2/2"):
        live.buy("news-3")


def test_c1a_reservations_end_with_the_trading_day(monkeypatch):
    live = LiveBuys(monkeypatch, cap=1)
    monkeypatch.setattr(alpaca, "market_day_start", lambda now=None: "2026-09-28T00:00:00-04:00")
    live.buy("a")
    monkeypatch.setattr(alpaca, "market_day_start", lambda now=None: "2026-09-29T00:00:00-04:00")
    live.buy("b")
    with pytest.raises(alpaca.LiveLimitError):
        live.buy("c")


def test_c1a_no_record_no_live_buy_but_sells_still_go(monkeypatch, tmp_path):
    live = LiveBuys(monkeypatch, cap=5)
    (tmp_path / "file").write_text("in the way")
    monkeypatch.setenv("TRADER_JOURNAL_PATH", str(tmp_path / "file" / "journal.db"))
    with pytest.raises(alpaca.LiveLimitError, match="record is unavailable"):
        live.buy("a")
    assert live.sent == []
    alpaca.submit_order(alpaca.market_order_payload("NVDA", "sell", 1))
    assert len(live.sent) == 1


def test_c1a_alpaca_being_unreachable_is_reported_as_that(monkeypatch):
    live = LiveBuys(monkeypatch, cap=5)

    def unreachable(*args, **kwargs):
        raise alpaca.requests.ConnectionError("no route")

    monkeypatch.setattr(alpaca, "_request", unreachable)
    with pytest.raises(alpaca.requests.ConnectionError):
        live.buy("a")


# --- C: fixed behaviour that must stay fixed --------------------------------


def test_live_sells_are_never_blocked_by_the_buy_limits(monkeypatch):
    """Not a defect - a deliberate property worth pinning: an exit must always
    be possible, so check_live_buy returns early for sells."""
    monkeypatch.setenv("ALPACA_TRADING_BASE_URL", "https://api.alpaca.markets")
    monkeypatch.setenv("ALPACA_LIVE_TRADING", "true")
    monkeypatch.setenv("ALPACA_LIVE_MAX_ORDERS_PER_DAY", "0")
    alpaca.check_live_buy({"symbol": "NVDA", "qty": "999", "side": "sell"})


def test_a1_stop_waits_for_an_order_already_being_sent(journal, portfolios):
    """OFF pressed while the broker is answering: stop() returns only once that order is
    journaled, and the rest of the cycle is dropped."""
    sending, answer = threading.Event(), threading.Event()

    class SlowBroker(FakeBroker):
        def submit_order(self, payload):
            sending.set()
            answer.wait(timeout=30)
            return super().submit_order(payload)

    broker = SlowBroker(mode="paper")
    pilot = _pilot(journal, portfolios, broker,
                   lambda symbol, *a, **k: decision(symbol=symbol))

    async def drive():
        await pilot.start(RunConfig(["AAA", "BBB"], 60, "paper", "default"))
        assert await asyncio.to_thread(sending.wait, 5)
        stopping = asyncio.create_task(pilot.stop())
        await asyncio.sleep(0.1)
        returned_early = stopping.done()
        answer.set()
        status = await stopping
        return returned_early, status

    returned_early, status = asyncio.run(drive())
    assert not returned_early and status["running"] is False
    assert [o["symbol"] for o in broker.orders] == ["AAA"]
    assert status["trades_today"] == 1


def test_a1_off_during_the_limit_checks_blocks_the_order(journal, portfolios):
    off = threading.Event()

    class Broker(FakeBroker):
        def market_clock(self):
            off.set()          # switched off while the limits are being checked
            return super().market_clock()

    broker = Broker(mode="paper")
    pilot = _pilot(journal, portfolios, broker, lambda *a, **k: decision())
    result = pilot.act(decision(), RunConfig(["NVDA"], 60, "paper"), off)
    assert result["reason"] == "autopilot switched off" and broker.orders == []


def test_a1_an_old_run_stays_off_after_a_restart(journal, portfolios):
    """Restarting must not switch the previous run's worker back on."""
    broker = FakeBroker(mode="paper")
    entered, release = threading.Event(), threading.Event()

    def analyze(symbol, *args, **kwargs):
        if symbol == "OLD":
            entered.set()
            release.wait(timeout=30)
            return decision(symbol=symbol)
        return decision(symbol=symbol, rec="HOLD", qty=0)

    pilot = _pilot(journal, portfolios, broker, analyze)

    async def drive():
        await pilot.start(RunConfig(["OLD"], 60, "paper", "default"))
        assert await asyncio.to_thread(entered.wait, 5)
        await pilot.start(RunConfig(["NEW"], 60, "paper", "default"))
        release.set()
        placed = await asyncio.to_thread(broker.submitted.wait, 0.5)
        running = pilot.running
        await pilot.stop()
        return placed, running

    placed, running = asyncio.run(drive())
    assert running and not placed
