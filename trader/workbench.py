"""
The desk's workbench: scanner, backtester, options, alerts, results, copilot, proposals and the
kill switch, as routes and background loops for trader.desk.

Everything here is a thin layer over a module that also has a command line. What it adds:

* alerts are checked while the desk runs, and one marked "investigate" also asks the copilot
  to look into it and propose a trade or say why not;
* finished decisions are scored against real prices every half hour, with no AI involved;
* only this file can approve a proposal: no agent tool does.
"""

from __future__ import annotations

import asyncio
import json
import logging
import queue
import threading
from typing import Any, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from trader import (alpaca, autotrader, backtest, copilot, halt, market_feed, newsbot, options, performance, proposals,
                    screener, studies, tools)
from trader.alerts import Alerts
from trader.journal import Journal
from trader.news_sources import alpaca_configured
from trader.portfolios import Portfolios

logger = logging.getLogger("trader.workbench")

ALERT_EVENT = "alert"
HALT_EVENT = "halt"
PROPOSAL_EVENT = "proposal"
CONDITION_SECONDS = 30.0
PROPOSAL_SECONDS = 2.0
SCORE_SECONDS = 1800.0
MAX_CURVE_POINTS = 400
MAX_TRADES_SHOWN = 300
# Entry orders this project sends. HALT cancels these if they have not filled yet.
OUR_PREFIXES = (newsbot.ORDER_PREFIX, autotrader.ORDER_PREFIX, "desk-", "copilot-", "options-")
Timeframe = Literal["1Min", "5Min", "15Min", "1Hour", "1Day"]


class StudyRequest(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z.]{1,10}$")
    timeframe: Timeframe = "15Min"
    expression: str = Field(min_length=1, max_length=500)
    limit: int = Field(default=400, ge=10, le=1000)


class ScreenRequest(BaseModel):
    condition: str = Field(min_length=1, max_length=500)
    universe: Literal["in_play", "watchlist", "liquid"] = "in_play"
    symbols: List[str] = Field(default_factory=list, max_length=200)
    timeframe: Timeframe = "15Min"
    columns: List[str] = Field(default_factory=list, max_length=screener.MAX_COLUMNS)


class BacktestRequest(BaseModel):
    entry: str = Field(min_length=1, max_length=500)
    exit: str = Field(default="", max_length=500)
    name: str = Field(default="custom", max_length=40)
    side: Literal["long", "short"] = "long"
    timeframe: Timeframe = "15Min"
    stop_atr: Optional[float] = Field(default=None, gt=0, le=100)
    target_atr: Optional[float] = Field(default=None, gt=0, le=100)
    trail_atr: Optional[float] = Field(default=None, gt=0, le=100)
    max_bars: Optional[int] = Field(default=None, ge=1, le=5000)
    day_trade: bool = True
    position_pct: float = Field(default=10.0, gt=0, le=100)
    max_positions: int = Field(default=5, ge=1, le=100)
    symbols: List[str] = Field(default_factory=list, max_length=60)
    days: Optional[int] = Field(default=None, ge=2, le=5500)
    slippage_bps: float = Field(default=3.0, ge=0, le=500)
    # Try several stops and targets, and judge the best one on days it was not chosen on.
    sweep: bool = False


class LegsRequest(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z.]{1,10}$")
    strategy: Optional[Literal[options.STRATEGIES]] = None  # type: ignore[valid-type]
    legs: List[Dict[str, Any]] = Field(default_factory=list, max_length=options.MAX_LEGS)
    expiry: Optional[str] = Field(default=None, pattern=r"^\d{4}-\d\d-\d\d$")
    delta: float = Field(default=0.30, gt=0, lt=0.6)
    width: int = Field(default=1, ge=1, le=10)
    qty: int = Field(default=1, ge=1, le=options.MAX_CONTRACTS)


class OptionOrder(BaseModel):
    legs: List[Dict[str, Any]] = Field(min_length=1, max_length=options.MAX_LEGS)
    # Per share for one unit: positive is what you pay, negative what you receive.
    limit: float


class AlertRequest(BaseModel):
    symbol: str = Field(pattern=r"^[A-Za-z.]{1,10}$")
    above: Optional[float] = None
    below: Optional[float] = None
    when: Optional[str] = Field(default=None, max_length=500)
    timeframe: Timeframe = "15Min"
    note: str = Field(default="", max_length=200)
    repeats: bool = False
    investigate: bool = False


class HaltRequest(BaseModel):
    halted: bool
    reason: str = Field(default="", max_length=300)
    # Also sell what the news bot and the autopilot hold on Alpaca.
    close: bool = False


class ApproveRequest(BaseModel):
    confirm_live: bool = False


class AskRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    symbol: Optional[str] = Field(default=None, pattern=r"^[A-Za-z.]{1,10}$")
    timeframe: Optional[Timeframe] = None


def _thin(points: List[Dict[str, Any]], limit: int = MAX_CURVE_POINTS) -> List[Dict[str, Any]]:
    if len(points) <= limit:
        return points
    step = (len(points) - 1) / (limit - 1)
    return [points[round(i * step)] for i in range(limit)]


def _refused(exc: Exception) -> HTTPException:
    return HTTPException(400, str(exc))


def cancel_open_buys() -> Dict[str, List[str]]:
    """Cancel every open buy this project sent. Protective sell orders are left alone."""
    out: Dict[str, List[str]] = {"cancelled": [], "errors": []}
    for order in alpaca.orders(limit=500, status="open"):
        ours = str(order.get("client_order_id") or "").startswith(OUR_PREFIXES)
        # Multi-leg options orders have no side of their own, and only ever open a position here.
        if not ours or order.get("side") == "sell":
            continue
        name = f"{order.get('symbol') or 'options'} {order.get('qty') or ''}".strip()
        filled = float(order.get("filled_qty") or 0)
        if filled and order.get("order_class") in ("bracket", "oto"):
            # Its stop belongs to the same order and would go with it, leaving the shares without one.
            out["errors"].append(f"{name}: {filled:g} already bought and the rest is still being bought. Cancelling it "
                                 "would cancel its stop too, so it was left. Cancel it in the order list if you want")
            continue
        try:
            alpaca.cancel_order(str(order["id"]))
            out["cancelled"].append(name)
        except Exception as exc:
            out["errors"].append(f"{name}: {exc}")
    return out


class CopilotDesk:
    """The copilot on its own thread, one question at a time. Alerts can queue a few more."""

    def __init__(self, desk: tools.Desk, send: Callable[[Dict[str, Any]], None]) -> None:
        self.bot = copilot.Copilot(desk, memory=copilot.Memory(desk.journal.path))
        self.send = send
        self._jobs: "queue.Queue[Any]" = queue.Queue(maxsize=6)
        self._waiting = 0
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    @property
    def busy(self) -> bool:
        return self._waiting > 0

    def submit(self, text: str, context: Optional[Dict[str, Any]] = None, queue_up: bool = False) -> bool:
        with self._lock:
            if (self.busy and not queue_up) or self._jobs.full():
                return False
            self._waiting += 1
            self._jobs.put_nowait((text, context or {}))
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="copilot", daemon=True)
                self._thread.start()
        return True

    def _work(self) -> None:
        while True:
            text, context = self._jobs.get()
            try:
                self.bot.ask(text, lambda event: self.send({"type": "copilot", "data": event}), context)
            except Exception:
                logger.exception("Copilot failed")
            finally:
                with self._lock:
                    self._waiting -= 1

    def stop(self) -> None:
        """Stop the answer being written and drop what is queued behind it."""
        with self._lock:
            while not self._jobs.empty():
                self._jobs.get_nowait()
                self._waiting -= 1
        self.bot.stop()

    def status(self) -> Dict[str, Any]:
        return {**self.bot.status(), "busy": self.busy}


class Workbench:
    def __init__(self, hub: Any, journal: Journal, portfolios: Portfolios) -> None:
        self.hub = hub
        self.journal = journal
        self.portfolios = portfolios
        self.alerts = Alerts(journal.path)
        self.proposals = proposals.Proposals(journal.path)
        self.copilot = CopilotDesk(tools.Desk(journal, portfolios, self.alerts, self.proposals), hub.send_threadsafe)
        self.testing = asyncio.Lock()
        self._shown: Optional[str] = None

    # --- what a page needs when it connects ---------------------------------------------------

    def hello(self) -> Dict[str, Any]:
        return {"halt": halt.status(), "alerts": self.alerts.list(), "proposals": self.proposals.list(),
                "copilot": self.copilot.status()}

    # --- background ----------------------------------------------------------------------------

    def loops(self) -> List[Callable[[], Any]]:
        return [self._alert_loop, self._condition_loop, self._proposal_loop, self._score_loop]

    async def _forever(self, what: str, seconds: Callable[[], float], step: Callable[[], Any]) -> None:
        while True:
            try:
                await step()
            except Exception:
                logger.exception("%s failed", what)
            await asyncio.sleep(seconds())

    async def _alert_loop(self) -> None:
        await self._forever("Price alerts", lambda: 5.0 if alpaca_configured() or market_feed.demo_mode_enabled() else 15.0,
                            self.check_price_alerts)

    async def _condition_loop(self) -> None:
        await self._forever("Condition alerts", lambda: CONDITION_SECONDS, self.check_condition_alerts)

    async def _proposal_loop(self) -> None:
        await self._forever("Proposals", lambda: PROPOSAL_SECONDS, self.share_proposals)

    async def _score_loop(self) -> None:
        await self._forever("Scoring", lambda: SCORE_SECONDS, self.score)

    async def check_price_alerts(self) -> None:
        def check() -> List[Dict[str, Any]]:
            symbols = sorted({a["symbol"] for a in self.alerts.list(active_only=True) if a["kind"] != "when"})
            return self.alerts.check_prices(market_feed.get_quotes(symbols)) if symbols else []
        await self.announce(await run_in_threadpool(check))

    async def check_condition_alerts(self) -> None:
        await self.announce(await run_in_threadpool(self.alerts.check_conditions))

    async def announce(self, fired: List[Dict[str, Any]]) -> None:
        for a in fired:
            detail = a["message"]
            if a.get("investigate"):
                asked = self.copilot.submit(
                    f"My alert fired: {a['message']}. Look into it now: what is behind it, what the evidence says about a trade "
                    "from here, and whether the account has room. File a proposal only if the case is good; otherwise say why not.",
                    {"symbol": a["symbol"], "timeframe": a.get("timeframe")}, queue_up=True)
                detail += " · copilot is looking into it" if asked else " · copilot is too busy to look into it"
            await run_in_threadpool(lambda: self.journal.log_event(
                ALERT_EVENT, tool="alert", symbol=a["symbol"], price=a.get("price"), detail=detail, payload={"alert_id": a["id"]}))
            await self.hub.broadcast({"type": "alert", "data": {**a, "message": detail}})
        if fired:
            await self.share_alerts()

    async def share_alerts(self) -> None:
        await self.hub.broadcast({"type": "alerts", "data": await run_in_threadpool(self.alerts.list)})

    async def share_proposals(self) -> None:
        """Send the queue when it changed. Other processes (the MCP server) add to it too."""
        rows = await run_in_threadpool(self.proposals.list)
        seen = json.dumps([(p["id"], p["status"]) for p in rows])
        if seen != self._shown:
            self._shown = seen
            await self.hub.broadcast({"type": "proposals", "data": rows})

    async def score(self) -> None:
        if market_feed.demo_mode_enabled():
            return
        done = await run_in_threadpool(performance.score, self.journal)
        if done["scored"]:
            self.hub.system_event(f"Scored {done['scored']} decisions against what the market did (RESULTS)")

    # --- routes --------------------------------------------------------------------------------------

    def routes(self) -> APIRouter:
        api = APIRouter(prefix="/api/desk")

        @api.get("/studies")
        async def language():
            return {**studies.reference(), "universes": ["in_play", "watchlist", "liquid"], "strategies": {
                name: {k: getattr(p, k) for k in ("entry", "exit", "side", "timeframe", "stop_atr", "target_atr", "trail_atr", "max_bars",
                                                  "day_trade")} for name, p in backtest.STRATEGIES.items()},
                    "option_strategies": list(options.STRATEGIES)}

        @api.post("/studies/plot")
        def plot(req: StudyRequest):
            """One study over the chart's bars: numbers for a line, or the bars where a condition is true."""
            try:
                parsed = studies.parse(req.expression)
                feed = market_feed.get_bars(req.symbol.upper(), req.timeframe, req.limit)
                bars = feed.get("bars") or []
                values = parsed.series(bars) if bars else []
            except ValueError as exc:
                raise _refused(exc)
            return {"condition": parsed.is_condition, "values": [
                {"time": b["time"], "value": v} for b, v in zip(bars, values) if v is not None and v is not False]}

        @api.post("/screen")
        def screen(req: ScreenRequest):
            try:
                names = ([s.strip() for s in req.symbols if s.strip()] or None)
                if names is None and market_feed.demo_mode_enabled() and req.universe != "liquid":
                    from trader import desk
                    names = desk.default_watchlist()
                return screener.screen(req.condition, screener.universe(req.universe, names), req.timeframe, req.columns)
            except ValueError as exc:
                raise _refused(exc)

        def run_test(req: BacktestRequest) -> Dict[str, Any]:
            plan = backtest.Plan(**{k: getattr(req, k) for k in (
                "entry", "exit", "name", "side", "timeframe", "stop_atr", "target_atr", "trail_atr", "max_bars", "position_pct",
                "max_positions")}, day_trade=req.day_trade and req.timeframe != "1Day").check()
            costs = backtest.Costs(slippage_bps=req.slippage_bps).check()
            names = screener.universe(symbols=req.symbols) if req.symbols else list(backtest.DEFAULT_SYMBOLS)
            history = backtest.load(names, plan.timeframe, req.days or backtest.default_days(plan.timeframe))
            if req.sweep:
                grid = {"stop_atr": (1.0, 1.5, 2.0, 3.0), "target_atr": (1.5, 3.0, 5.0)}
                return {"sweep": backtest.sweep(plan, grid, history["bars"], costs, source=history["source"])}
            result = backtest.backtest(plan, history["bars"], costs, source=history["source"])
            return {**result, "equity": _thin(result["equity"]), "trades": result["trades"][-MAX_TRADES_SHOWN:],
                    "errors": history.get("errors") or []}

        @api.post("/backtest")
        async def test(req: BacktestRequest):
            if self.testing.locked():
                raise HTTPException(429, "A backtest is already running")
            async with self.testing:
                try:
                    return await run_in_threadpool(run_test, req)
                except ValueError as exc:
                    raise _refused(exc)

        @api.get("/options/{symbol}")
        def option_chain(symbol: str, expiry: Optional[str] = None):
            try:
                return options.chain(symbol, expiry)
            except (ValueError, RuntimeError) as exc:
                raise _refused(exc)

        @api.post("/options/analyze")
        def analyze_options(req: LegsRequest):
            try:
                if req.strategy:
                    found = options.chain(req.symbol, req.expiry)
                    raw, spot = options.build(req.strategy, found, qty=req.qty, delta=req.delta, width=req.width), found["spot"]
                else:
                    raw, spot = req.legs, (market_feed.get_quotes([req.symbol.upper()]).get(req.symbol.upper()) or {}).get("last")
                if not spot:
                    raise ValueError(f"No price for {req.symbol.upper()}")
                return {"legs": raw, **options.analyze(options.make_legs(raw), spot)}
            except (ValueError, RuntimeError) as exc:
                raise _refused(exc)

        @api.post("/options/order")
        def order_options(req: OptionOrder):
            try:
                if market_feed.demo_mode_enabled():
                    raise ValueError("Demo mode shows simulated prices: no orders are sent to Alpaca")
                placed = options.place(req.legs, req.limit)
            except Exception as exc:
                raise _refused(exc)
            self.journal.log_event("desk_order", tool="desk", detail=f"options order at {req.limit:g} sent",
                                   payload={"submitted": True, "request": req.model_dump(), "order": placed.get("order")})
            return placed

        @api.get("/alerts")
        def list_alerts():
            return self.alerts.list()

        @api.post("/alerts")
        async def add_alert(req: AlertRequest):
            try:
                made = await run_in_threadpool(lambda: self.alerts.add(**req.model_dump()))
            except ValueError as exc:
                raise _refused(exc)
            await self.share_alerts()
            return made

        @api.delete("/alerts/{alert_id}")
        async def delete_alert(alert_id: int):
            if not await run_in_threadpool(self.alerts.delete, alert_id):
                raise HTTPException(404, f"No alert {alert_id}")
            await self.share_alerts()
            return {"deleted": alert_id}

        @api.get("/performance")
        def results(days: Optional[int] = None, cost_bps: float = performance.COST_BPS):
            if (days is not None and not 1 <= days <= 3650) or not 0 <= cost_bps <= 500:
                raise HTTPException(400, "days must be 1 to 3650 and cost_bps 0 to 500")
            return performance.report(self.journal, days, cost_bps)

        @api.post("/performance/score")
        def score_now():
            return performance.score(self.journal)

        @api.post("/orders/preview")
        def preview(ticket: Dict[str, Any]):
            destination = str(ticket.pop("destination", None) or "alpaca")
            try:
                return proposals.preview_order(ticket, destination, self.portfolios)
            except Exception as exc:
                raise _refused(exc)

        @api.get("/proposals")
        def list_proposals():
            return self.proposals.list()

        @api.post("/proposals/{proposal_id}/approve")
        async def approve(proposal_id: int, req: ApproveRequest):
            try:
                done = await run_in_threadpool(lambda: proposals.approve(
                    self.proposals, proposal_id, self.portfolios, confirm_live=req.confirm_live))
            except proposals.ProposalError as exc:
                await self.share_proposals()
                raise _refused(exc)
            await run_in_threadpool(lambda: self.journal.log_event(
                PROPOSAL_EVENT, tool="desk", symbol=done["symbol"], price=done["price"],
                detail=f"approved {done['author']}'s proposal {done['id']} for {done['destination']}: sent",
                payload={"proposal_id": done["id"], "submitted": True, "result": done["result"]}))
            await self.share_proposals()
            return done

        @api.post("/proposals/{proposal_id}/reject")
        async def reject(proposal_id: int):
            try:
                done = await run_in_threadpool(self.proposals.reject, proposal_id)
            except proposals.ProposalError as exc:
                raise _refused(exc)
            await self.share_proposals()
            return done

        @api.get("/copilot")
        def copilot_status():
            return self.copilot.status()

        @api.post("/copilot/ask")
        def ask(req: AskRequest):
            why = None if self.copilot.bot._client else copilot.unavailable()
            if why:
                raise HTTPException(400, why)
            if not self.copilot.submit(req.text.strip(), {"symbol": (req.symbol or "").upper() or None, "timeframe": req.timeframe}):
                raise HTTPException(409, "The copilot is still answering: wait, or press STOP")
            return {"started": True}

        @api.post("/copilot/stop")
        def stop():
            self.copilot.stop()
            return {"stopping": True}

        @api.post("/copilot/reset")
        async def reset():
            if self.copilot.busy:
                raise HTTPException(409, "The copilot is still answering: press STOP first")
            self.copilot.bot.reset()
            status = await run_in_threadpool(self.copilot.status)
            await self.hub.broadcast({"type": "copilot_status", "data": status})
            return status

        @api.get("/halt")
        def halt_status():
            return halt.status()

        def set_halt(req: HaltRequest) -> Dict[str, Any]:
            out: Dict[str, Any] = {"cancelled": [], "closed": [], "errors": []}
            if not req.halted:
                return {**halt.resume(), **out}
            state = halt.halt(req.reason, "desk")       # first, so nothing new slips in while the rest runs
            if alpaca_configured() and not market_feed.demo_mode_enabled():
                try:
                    out.update(cancel_open_buys())
                except Exception as exc:
                    out["errors"].append(f"Open buy orders were not cancelled: {exc}")
                for prefix in (newsbot.ORDER_PREFIX, autotrader.ORDER_PREFIX) if req.close else ():
                    try:
                        out["closed"] += [str(o.get("symbol")) for o in alpaca.flatten_owned(prefix)]
                    except Exception as exc:
                        out["errors"].append(str(exc))
            return {**state, **out}

        @api.post("/halt")
        async def change_halt(req: HaltRequest):
            state = await run_in_threadpool(set_halt, req)
            detail = f"trading halted: {state['reason']}" if state["halted"] else "trading resumed"
            for word in ("cancelled", "closed", "errors"):
                if state[word]:
                    detail += f" · {word}: {', '.join(state[word])}"
            await run_in_threadpool(lambda: self.journal.log_event(HALT_EVENT, tool="desk", detail=detail))
            await self.hub.broadcast({"type": "halt", "data": state})
            return state

        return api


def install(app: FastAPI, bench: Workbench, dependencies: List[Any]) -> None:
    app.include_router(bench.routes(), dependencies=dependencies)
    app.state.workbench = bench
