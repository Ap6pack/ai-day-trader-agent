# AI Day Trader

A trading workbench you run yourself: charts, a scanner, alerts, a backtester, options
analysis and a Claude copilot in one browser page, with agents that trade on their own if
you let them. It works with Alpaca, and with Robinhood through Claude Code.

> **Read this first.** Tested on real prices, the built-in day-trading rule **loses
> money** and does worse than buying at random moments. The tools are useful; the strategy
> is not. Keep it on paper. [docs/EVALUATION.md](docs/EVALUATION.md) has the numbers, a
> graded review of every part, and what to do next.

What is in it:

- **A workbench** ([more](#the-workbench)): one small language for chart studies, scans,
  alerts and backtests; every order type with cost and risk shown before you send; options
  chains, spreads and risk graphs; results per agent, measured on real prices.
- **A copilot** that uses all of it. It can look things up, test ideas and file proposals.
  It cannot trade: each order waits for you to approve it.
- **A kill switch**: HALT stops every new position, by every agent and by hand. You can
  always still sell.
- **An order guard** that Claude cannot skip. A Claude Code hook checks every Robinhood
  order against hard limits before it reaches the permission prompt, and blocks all
  orders while the project is in review-only mode.
- **Jev news judgments.** Each headline is scored by TypeSafe's Jev model for relevance,
  direction, materiality and event type, then aggregated with recency weighting.
- **A trade journal** that records every decision (including passes) with its thesis and
  entry price, then replays it on real bars, so you can see whether the strategy works
  before risking money.
- **A playbook** (`.claude/skills/day-trader`) that tells Claude how to analyze, size,
  review and journal a trade.
- **A news bot** (`trader.newsbot`) that trades Alpaca's news stream on its own: Jev
  judges each headline, rules in code decide, and a bracket order (entry, stop, target)
  goes in with no approval step. Paper by default; real money only if you opt in
  (see [Real money](#real-money-alpaca-live)).
- **A live desk** (`trader.desk`) that shows all of it as it happens, runs the
  technical + sentiment + dividend analysis on demand, switches the desk autopilot and
  the news bot's trading on and off, and keeps local paper portfolios.

The previous standalone version (multi-provider data fetching, the original FastAPI
server) is preserved under the `v1-legacy` tag.

## How it fits together

```
you ──► Claude Code ──► Robinhood MCP tools (quotes, indicators, account, orders)
             │               ▲
             │               └── .claude/hooks/order_guard.sh ─► trader.guard
             │                   (runs before every order; fails closed)
             ├──► python -m trader.scan    (candidates: Alpaca movers + Jev triage)
             ├──  python -m trader.newsbot (on its own: Alpaca news ─► Jev ─► paper bracket orders)
             ├──► python -m trader.news    (Jev headline judgments)
             ├──► python -m trader.sizing  (quantity and stop from account figures)
             ├──► python -m trader.journal (decisions, outcomes)
             └──► trader MCP server (scan, backtest, options, results, proposals)
                                      │
browser ──► python -m trader.desk ◄───┘ proposals wait here for your approval
              ├── charts, ticket, scanner, backtest, options, alerts, results
              ├── copilot (Claude with the same tools)
              ├── news bot and autopilot, on and off
              └── HALT
```

## Setup

```bash
git clone https://github.com/Ap6pack/ai-day-trader-agent.git
cd ai-day-trader-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then add your keys; leave TRADER_MODE=review
```

To look around first, with simulated prices and no keys:

```bash
python -m trader.desk demo     # then open http://127.0.0.1:8000/desk
```

For the copilot, sign in to Claude (it uses a Claude Console account, billed by use):

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Start Claude Code in the project directory (`claude`). It asks about two MCP servers from
`.mcp.json`. `trader` is this project's own tools: start Claude Code with the virtual
environment active so it is found. `robinhood-trading` is Robinhood's: enable it for this
project and sign in. Order placement needs a Robinhood account with agentic trading enabled.

Check the setup without exposing secrets:

```bash
python -m trader.status
```

Then ask Claude, for example: *"Scan my watchlist for day-trade setups"* or
*"Analyze NVDA for a day trade"*. The day-trader skill guides the rest.

Python 3.11 or newer is required.

### Jev model version

`TYPESAFE_MODEL` is pinned to `jev-1.16.0`, TypeSafe's first long-term-support release
(supported until at least December 2028). Avoid `jev-latest` for trading: it moves to new
releases on its own, which shifts the probabilities your `NEWSBOT_*` thresholds are set
against. The journal records the version behind every signal. Before switching, compare:

```bash
python -m trader.newsbot replay NVDA --hours 48 --model jev-1.14.0
python -m trader.newsbot replay NVDA --hours 48 --model jev-1.16.0
```

## Review-only mode first

`TRADER_MODE=review` is the default. In this mode the guard blocks every
`place_*_order` call; Claude reviews the order with `review_equity_order` and records
what it would have done. The desk scores finished days on its own; without it, run
`python -m trader.performance score`, then `report`. Switch `.env` to `TRADER_MODE=live`
yourself, and only once the record justifies it.

## The order guard

Configured in `.claude/settings.json`; logic in `trader/guard.py`. In live mode an
order passes only if:

- it is an equity order (options and crypto are off unless enabled),
- the symbol is on `TRADER_ALLOWED_SYMBOLS` when that list is set,
- it is sizeable from its own fields (a limit or stop price with a quantity, or a
  dollar amount), and a buy is at most `TRADER_MAX_ORDER_USD`,
- fewer than `TRADER_MAX_ORDERS_PER_DAY` orders passed today, and
- the same symbol and side were reviewed within `TRADER_REVIEW_WINDOW_MINUTES`.

The same rules cover OCO orders (`place_advanced_order`), sized at their higher leg. Any
other `place_*` tool Robinhood adds is blocked until the guard supports it.

**Options** (`TRADER_ALLOW_OPTIONS=true`) follow the daily limit and these rules:

- Buying to open is sized at price x contracts x 100 and capped like any buy. Closing is
  not capped. Both need a limit price (a stop price is enough to close).
- Selling to open is blocked, covered calls and spreads included: the premium does not
  show how much the position can lose. So are rolls (close first, then open) and exercising.
- A review is not required, but your approval still is.
- With `TRADER_ALLOWED_SYMBOLS` set, look the contract up with `get_option_instruments`
  first: orders name contracts by id only. The guard sees lookups only if the
  `PostToolUse` matcher in `.claude/settings.json` includes that tool. Claude may not edit
  that file, so change the matcher yourself, then restart Claude Code:

  ```json
  "matcher": "mcp__.*[Rr]obinhood.*__(review_.*_order|preview_crypto_order|place_.*_order|exercise_option|get_option_instruments)$",
  ```

  Until then an options order is blocked while that list is set. The same line also
  records option and OCO reviews.

Passing the guard does not approve an order: Claude Code still asks you. Any error in
the guard blocks the order. The project settings also stop Claude's file tools from
reading `.env` or editing the guard's configuration.

**Limits of this protection:** hooks run only in Claude Code. Robinhood tools used from
Claude Desktop or claude.ai chat are not guarded by this project. Use Claude Code for
anything that can place an order.

## The news bot

`python -m trader.newsbot run` streams Alpaca news, judges each headline with Jev and
applies the `NEWSBOT_*` rules in `.env`: a relevance, materiality and bullish-probability
threshold per headline, a maximum headline age, and roundups skipped. A bullish signal
becomes a market-entry bracket order with a take-profit and a stop-loss, subject to a
dollar size per trade, a daily trade cap, a per-symbol cooldown, a minimum price and no
new entries near the close. It is long only; bearish signals are journaled as `sell`
decisions so they are scored, but never shorted.

- `NEWSBOT_EXECUTION=off` (the default) journals signals without ordering. Set it to
  `paper` to trade the Alpaca paper account, or `live` to trade real money — which
  additionally requires the opt-in in [Real money](#real-money-alpaca-live). The mode
  must match the configured account or `run` refuses to start.
- Order functions refuse any base URL but `https://paper-api.alpaca.markets` (the
  default), or `https://api.alpaca.markets` with `ALPACA_LIVE_TRADING=true`. Anything
  else, including the live host without that flag, refuses every order.
- A flatten that Alpaca refuses for any position is reported and retried until the close.
- The Claude Code order guard does not see these orders; the limits live in the bot.
- `python -m trader.newsbot replay SYMBOL --hours 24` applies the rules to recent
  headlines, never trading or journaling, for tuning thresholds.
- `run` flattens `NEWSBOT_FLATTEN_MINUTES` before the close, read from Alpaca's clock,
  so early-close days are covered: it closes only the shares the bot itself bought, on
  paper and live alike. `python -m trader.newsbot flatten` does the same by hand or as a
  cron backup; `flatten --all` closes everything in a paper account.
- While the desk runs, it also sells before the close what the news bot and the autopilot bought
  that day, if you stopped one of them, switched the autopilot to signals or restarted the desk
  without them. An agent that still runs gets two minutes to do it itself. If the desk is off at
  the close too, nothing sells them: use HALT TRADING first, or `newsbot flatten` for the news bot.
- The bot picks its own stocks with `NEWSBOT_SYMBOLS=auto`: every
  `NEWSBOT_UNIVERSE_REFRESH_MINUTES` it rebuilds today's in-play list from Alpaca's
  most-active stocks and top movers (above `TRADER_MIN_PRICE`) plus `TRADER_WATCHLIST`,
  and skips headlines for anything else before calling Jev. If the list cannot be loaded
  it judges nothing; a failed refresh keeps the previous list. A fixed list or empty (all
  market news, one Jev call per one- or two-ticker headline) also work.
- Its decisions share the journal with Claude's (`mode` is `newsbot-off`, `newsbot-paper`
  or `newsbot-live`). RESULTS and `python -m trader.performance report` keep them apart;
  `journal summary` does not.

If the desk runs, it already starts the bot and scores the results. Without the desk, a
suggested schedule (weekdays, `CRON_TZ=America/New_York`):

```
25 9  * * 1-5  cd /path/to/ai-day-trader-agent && mkdir -p logs && timeout 7h10m .venv/bin/python -m trader.newsbot run >> logs/newsbot.log 2>&1
50 15 * * 1-5  cd /path/to/ai-day-trader-agent && mkdir -p logs && .venv/bin/python -m trader.newsbot flatten >> logs/newsbot.log 2>&1
20 16 * * 1-5  cd /path/to/ai-day-trader-agent && mkdir -p logs && .venv/bin/python -m trader.autopilot score >> logs/autopilot.log 2>&1
40 16 * * 1-5  cd /path/to/ai-day-trader-agent && mkdir -p logs && .venv/bin/python -m trader.autopilot review >> logs/autopilot.log 2>&1
```

`python -m trader.autopilot cron` prints these lines with your real paths.

### Claude's daily review

After the close, `trader.autopilot` starts Claude Code unattended (`claude -p`, with
`--permission-mode dontAsk` and a short tool allowlist that never includes order placement):

- `score` replays each finished decision on 5-minute bars until its stop, its target or the
  close, and records SPY's return over the same minutes. No AI is involved.
- `review` reads the journal and writes `data/runs/<time>-review/report.md`: signals,
  trades, hit rate and return by event type and probability bucket, latency, and proposed
  `NEWSBOT_*` changes with their evidence and sample size. It never edits `.env`; you apply
  changes you agree with.
- `run` (optional) has Claude analyze the scan shortlist in review mode.
- `check` shows the setup and the MCP server names Claude Code sees.

## Real money (Alpaca live)

> **The built-in rule loses money, and nothing here is proven with real money.** See
> [docs/EVALUATION.md](docs/EVALUATION.md). Two independent reviews found defects in stopping,
> closing, limits and access. Those listed in
> [`FINDINGS.md`](tests/regressions/FINDINGS.md) are fixed and tested, but only against
> a simulated broker.
> Run on the paper account first, until you have watched it trade, stop and close
> correctly and the scored results beat simply holding the same stocks.

Everything runs on the Alpaca **paper** account unless you opt in. To trade real money:

```bash
# .env: both are required; either one alone refuses every order
ALPACA_TRADING_BASE_URL=https://api.alpaca.markets
ALPACA_LIVE_TRADING=true
# Your LIVE account's keys (Alpaca issues separate keys for paper and live)
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
```

Then each agent opts in on its own:

- **News bot**: `NEWSBOT_EXECUTION=live`. `paper` or `live` must match the account, or
  `run` refuses to start.
- **Desk ticket**: the desk shows a red **LIVE MONEY** badge, and every order must be
  confirmed by typing `LIVE`.
- **Desk autopilot**: the AUTOPILOT tab offers *Send LIVE orders — REAL MONEY* instead
  of paper orders, and starting it needs you to type `LIVE`. It sizes on the live
  account's equity, caps each buy at `ALPACA_LIVE_MAX_ORDER_USD`, only sells shares it
  bought itself, and closes its own positions `AUTOPILOT_FLATTEN_MINUTES` before the
  close (as it now does in paper mode too).

Hard limits on every live buy, checked in `trader.alpaca` at the moment of sending, so
no agent can skip them: `ALPACA_LIVE_MAX_ORDER_USD` (default $500 per order),
`ALPACA_LIVE_MAX_ORDERS_PER_DAY` (default 3) and `ALPACA_LIVE_MAX_DAILY_LOSS_USD`
(default $200; new buys stop for the day once the account is down that much). Sells
are never blocked, so you can always get out.

The daily count is shared by the news bot, the autopilot and the desk ticket: each live
buy takes its place in `data/live_orders.db` before it is sent. If Alpaca's answer is
lost, that buy keeps its place for the day, since it may have gone through. The count
covers one computer: do not trade the same live account from two at once.

Your own holdings are kept out of it: the news bot and the autopilot sell and flatten
only shares they bought that day, on paper and live alike, tracked by their order ids. Only
`newsbot flatten --all` closes everything, and only on paper. Before selling, they cancel their own open orders in that
symbol, wait until each has finished, recount, and never sell more than the account holds.
If that does not finish in time nothing is sold, the desk or log says so, and the
pre-close flatten tries again. This is tested against a simulated broker, not yet against
a real Alpaca account, so watch the first closes.

Start small, watch the desk, and run `python -m trader.newsbot replay SYMBOL` on recent
headlines first. Robinhood real-money trading is separate: it goes through Claude Code
with `TRADER_MODE=live` and the order guard (see above).

## Live trading desk

![The desk with a chart, a study, the ticket and the copilot](docs/images/live-desk.png)

Demo mode: the prices are simulated and the copilot's answer is a scripted example.

```bash
python -m trader.desk          # then open http://127.0.0.1:8000/desk
```

### The workbench

| Tab | What it does |
|---|---|
| **DESK** | Charts with your own studies (type `ema(close, 50)` or `rsi(14) < 30` above the chart), quotes, agent activity, positions and the ticket: market, limit, stop, stop limit and trailing orders, with a target and a stop loss. It shows cost and risk before you send |
| **SCANNER** | Which stocks meet a condition now, for example `close crosses above vwap and rvol(20) > 2` |
| **BACKTEST** | Would that rule have made money? After costs, against random entries, against just holding, and on days it was not tuned on. The answer is in plain words |
| **OPTIONS** | Chain with volatility and Greeks, ten ready-made strategies or your own legs, risk graph, chance of profit. Orders go to the paper account only, and only when the worst case is known |
| **ALERTS** | A price, or any condition. Tick a box and the copilot looks into it when it fires |
| **RESULTS** | Each agent's record on real prices: after costs, against SPY, and how likely it is to be luck |

SCANNER and BACKTEST need prices: your Alpaca keys, or Yahoo's free data after
`pip install yfinance`.

![Backtest of a rule, with its verdict](docs/images/backtest.png)

![An iron condor with its risk graph](docs/images/options.png)

Everything shares one language. `python -m trader.backtest --studies` prints it, and it is
beside every box that takes it.

**COPILOT** opens at the right of any tab. Ask it something, or give it a job. It reads
quotes, news, your account and the agents' results, runs scans and backtests, and files
proposals with its reasons and an honest probability. A proposal expires after 15 minutes.
On approval the price is checked again, and it can be sent only once. Good to know:

- It needs a Claude account with API access and stops at `COPILOT_MAX_USD_PER_DAY`
  (default $5).
- The default model, Claude Opus 5.6, needs an account that allows 30-day data retention.
  If it declines a request, another Claude model answers instead. Change it with
  `COPILOT_MODEL`.
- It runs on your computer, next to your broker keys, and never sends them to Claude. What
  its tools return (positions, results, news) does go to Claude.
- The conversation is kept in the journal database on your computer, so it is still there after
  a restart. Claude reads all of it again with each question, so a long one costs more. **NEW**
  erases it and starts fresh.
- Claude Code gets the same tools through the `trader` MCP server. Its proposals land in the
  same queue.
- Approval binds these tools only. An agent with a shell on the same computer could call
  the desk's local address itself.

**HALT TRADING** blocks every buy: news bot, autopilot, copilot, ticket, and Robinhood buys
in Claude Code. It also cancels this project's waiting Alpaca buys, and can sell what the
bot and the autopilot hold. A partly filled buy with a stop attached is left, because its stop
would go too, and HALT tells you. Exits always work. `python -m trader.halt on "reason"` blocks
the same buys from a terminal, but cancels and sells nothing.

### The agents run on their own

Starting the desk starts the agents, so they trade without you; the dashboard is where
you watch them, step in, or trade yourself:

- **News bot**: started as its own process and restarted if it ever stops (5 s, backing
  off to 5 min). A setup problem such as missing keys, or `NEWSBOT_EXECUTION` not
  matching the Alpaca account, is shown on the NEWS BOT tab and not retried. Its output
  goes to `logs/newsbot.log`. START / STOP BOT and PAUSE / RESUME TRADING are on the tab.
  Don't also run `python -m trader.newsbot run` in a terminal: Alpaca allows one news
  stream per account.
- **Autopilot**: started with `DESK_AUTOPILOT_MODE` (default `signals`: analyze and
  report, no trades; set `paper` to trade the paper account) on `DESK_AUTOPILOT_SYMBOLS`
  (default `auto`: today's in-play stocks from `TRADER_WATCHLIST` plus Alpaca's most-active
  and movers, refreshed every cycle, up to `AUTOPILOT_MAX_SYMBOLS`, plus anything it holds).
  The watchlist on screen is separate. To use only that one, stop the autopilot, empty its
  SYMBOLS box and start it again. That lasts until the desk restarts.

The desk writes what happens to `logs/desk.log`: starts, orders, refusals, warnings and errors.
Demo mode has its own `logs/desk-demo.log`. A log that reaches 5 MB is renamed to `.log.1`, keys
are replaced by `***`, and a warning that keeps coming back is written once every ten minutes. `TRADER_LOG_DIR` in `.env` puts the logs somewhere else.

To keep them running around the clock, even after a reboot or crash, install the desk as
a background service (Linux, systemd):

```bash
python -m trader.desk service     # prints the service file and the three commands to install it
```

It runs `python -m trader.desk` at boot and restarts it if it stops. Market hours are
handled by the agents themselves: they keep watching and analyzing at any hour, and trade
only when Alpaca's clock says the market is open.

The desk is the window onto the agents, and lets you switch the automation on and off.
Everything streams live:

- **Agent activity**: every headline the news bot judged (with Jev's probabilities and
  latency, and why it traded or passed), its bracket orders and the end-of-day flatten,
  every step of the desk autopilot (each strategy's signal, the call, orders and why an
  order was skipped), Claude's decisions and the order guard's reviews.
- **Agent signal**: the latest call on the loaded symbol, with entry, stop and target
  drawn on the chart.
  - **ANALYZE** (or `SYM AN`): the multi-strategy view. Technical (RSI, MACD, price
    against SMA20/EMA20), Jev sentiment on recent headlines and dividend capture are
    combined into BUY / SELL / HOLD with a confidence, then sized: quantity, ATR stop
    and target, risk/reward, position value and the dollars and percent at risk. It is
    sized on where the ticket routes (a local portfolio or the Alpaca paper account).
  - **JUDGE** (or `SYM JG`): Jev judges the symbol's recent headlines with the news
    bot's own rules, so you see what the bot would decide.
- **AUTOPILOT tab**: start and stop hands-off trading from the desk. Pick the symbols
  (the watchlist by default), how often (1 min to 1 hr) and the mode: *signals only*,
  *record trades in a local portfolio*, or *send Alpaca paper orders* (bracket buys with
  the analysis's stop and target, market sells of held shares; long only). Limits from
  `AUTOPILOT_*` apply before every buy: minimum confidence, daily cap, per-symbol cooldown,
  minimum price, open positions, total exposure, a daily loss stop and no entries near the
  close. Exits are never held back. `AP ON` / `AP OFF` also work.
- **NEWS BOT tab**: mode, today's stocks, trades against the daily cap, latency and
  rules, and a **PAUSE / RESUME** switch. Paused, the bot keeps judging and journaling
  headlines but places no orders. The bot itself runs on its own; change its rules in
  `.env`.
- **Local paper portfolios**: simulated accounts with cash, holdings and P&L, kept in the
  journal database. Create as many as you like (**+ PORTFOLIO**, or
  `python -m trader.portfolios create NAME --cash 10000`) to compare approaches, view one
  in POSITIONS, route the ticket to it, or have the autopilot record into it.
- **Market and account**: watchlist, ticker tape and candlestick chart (Alpaca, or
  `python -m trader.desk demo` for simulated data), news, and the Alpaca paper account's
  equity, positions and orders (tagged bot, autopilot, copilot or manual). In demo mode the
  desk and its autopilot send nothing to Alpaca; local portfolios still work, in a journal
  of their own (`journal-demo.db`), so simulated trades never count as results. Prices are
  polled every two seconds. Set `DESK_STREAM_SYMBOLS=30` to stream them from Alpaca as well
  (30 is the free plan's limit). This is new and has not met a real account yet.
- **Manual ticket**: any order type to the Alpaca account, or a fill recorded at the
  last price in a local portfolio. Manual orders are journaled as desk orders, so the
  daily review can tell them apart from the agents'.

It binds to `127.0.0.1`. To open it from another machine set `DESK_TOKEN` and
`DESK_HOST`; the desk refuses a non-local bind without a token. Without a token it answers only its own
page at `localhost` or `127.0.0.1` and refuses requests from other websites open in your
browser; behind a reverse proxy or another host name, set `DESK_TOKEN`.

Charts are drawn with [TradingView](https://www.tradingview.com/) Lightweight Charts™
(Apache 2.0, bundled in `static/vendor/lightweight-charts`).

## Commands

| Command | Purpose |
|---|---|
| `python -m trader.status` | Mode, limits, credential status |
| `python -m trader.scan [--all]` | Today's candidates: watchlist + Alpaca most-active and movers, ranked with Jev (material news first) |
| `python -m trader.news SYMBOL [--json] [--sample]` | Jev judgments of recent headlines |
| `python -m trader.sizing --symbol S --side buy --price P --equity E [...]` | Max quantity and stop-loss |
| `python -m trader.journal decide ...` / `list` / `events` / `pending` / `outcome` / `summary` | Journal |
| `python -m trader.newsbot run` / `replay SYMBOL [--hours H] [--model M]` / `flatten` | Autonomous Alpaca paper news bot |
| `python -m trader.autopilot score` / `review` / `run` / `check` / `cron` | Claude's scheduled runs |
| `python -m trader.desk` / `demo` | Live trading desk at http://127.0.0.1:8000/desk; `demo` uses simulated prices |
| `python -m trader.backtest --all` / `--strategy NAME` / `--entry "..." [--sweep stop_atr=1,2,3]` / `--studies` | Test a rule on past prices; `--studies` prints the language |
| `python -m trader.screener "rsi(14) < 30" [--universe liquid] [--timeframe 1Day]` | Stocks that meet a condition |
| `python -m trader.alerts add SYMBOL --above P` / `--when "..."` / `list` / `check` | Alerts (the desk checks them while it runs) |
| `python -m trader.options chain SYMBOL` / `build SYMBOL STRATEGY` | Option chain, and a strategy's cost and risk |
| `python -m trader.performance score` / `report [--days N]` | Replay finished decisions on real bars; results per agent |
| `python -m trader.copilot "question"` | Ask the copilot from the terminal |
| `python -m trader.halt on "reason"` / `off` / `status` | Stop every new position, or allow them again |
| `python -m trader.analysis SYMBOL [--capital C] [--held N]` | Technical + sentiment + dividend analysis with sizing and risk |
| `python -m trader.portfolios list` / `create NAME [--cash C]` / `show NAME` / `delete NAME` | Local paper portfolios |

## Tests

```bash
python -m pytest
```

## Plan

[docs/EVALUATION.md](docs/EVALUATION.md) grades every part and says what to do next.
[docs/PLAN.md](docs/PLAN.md) has the phases and the original design.

## Disclaimer

Educational software. Trading involves risk of loss. You are responsible for every
order placed from your account.
