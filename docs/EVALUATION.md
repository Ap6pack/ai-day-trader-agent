# Evaluation

An honest look at this project as of 30 December 2026: what is good, what is not, what
real prices say about the strategies, and whether it can be "an agentic thinkorswim".
Each number below says where it came from. Nothing here is investment advice.

## The short version

- **The engineering is good. The trading is not.** Orders, limits and kill switches are
  careful. The strategy they protect loses money.
- **The rule that shipped has no edge.** On real 15-minute bars it lost 23 basis points a
  trade after costs, 18 before them, and did worse than buying at random moments.
- **Before this work nothing would have told you.** There was no backtester, and the
  autopilot's "record" mode ignored its own stops and targets, so it measured nothing.
- **It can now test, scan, alert, price options, score itself and work with an agent.**
  That makes it a real workbench. It does not make it profitable.
- **Do not run it with real money.** No rule here has earned that.

## Grades

"Was" is the project as found. "Now" is after the changes in this branch.

| Area | Was | Now | Why |
|---|---|---|---|
| Order safety (guard, live opt-in, shared limits, closing only its own shares) | great | great | Fails closed, survives crashes and lost answers, tested for each past defect |
| Regression discipline (`tests/regressions`) | great | great | Every defect has a named test. Few hobby projects do this |
| Candour of the README | good | good | It already said "not proven with real money" |
| Desk look and speed | good | good | Fast, dense, no framework. The chart reset its zoom every minute (fixed) |
| News pipeline (Alpaca stream, Jev, brackets) | good | good | Solid plumbing. Whether its signals pay is **unknown**: no keys here to test with |
| Exits | **crap** | good | Sells were blocked by limits meant for buys. An open position could be stuck |
| Record mode | **crap** | good | Ignored stops, targets and the close. Every number it produced was meaningless |
| Position limits | bad | good | Could buy the same stock again and again. No cap on exposure, no daily loss stop |
| Signals | bad | ok | Read the bar still forming: 16% of signals differed once the bar closed |
| Technical strategy | bad | **bad** | Tested properly now. Still loses |
| Dividend strategy | **crap** | ok | Needs an overnight hold, inside a system that never holds overnight. It can no longer start a day trade |
| Measuring results | bad | good | Claude typed in closing prices by hand and mixed all agents together. Now replayed on real bars, per agent, against SPY, with costs |
| "Agentic" | ok | good | Claude lived only in a terminal. Now a copilot in the desk with 18 tools and an approval queue |
| Scanner, alerts, backtests, options, order types | missing | ok to good | New. One language runs all of them |
| Market data | ok | ok | Free Alpaca data covers one exchange with [about 2.5% of volume](https://docs.alpaca.markets/us/docs/historical-stock-data-1). Money fixes this, code does not |
| Charting | ok | ok | Custom studies added. No drawings, no multi-chart layouts |

## What real prices say

Yahoo Finance bars, 40 liquid US stocks and ETFs, up to 30 December 2026. Signals on
completed bars, fills at the next open, 3 bps cost each way, stop assumed first when a bar
touches both stop and target. A basis point (bp) is 0.01%. "Beat random" is the share of
runs with random entries and the same exits that the rule beat.

### Day trading, 60 days of 15-minute bars

| Rule | Trades | Average trade, after costs | Before costs | Beat random | Verdict |
|---|---|---|---|---|---|
| **desk** (the shipped rule) | 344 | **−23.4 bps** | −17.6 | 0% | loses |
| breakout | 489 | −15.8 bps | −10.3 | 0% | loses |
| oversold bounce | 455 | −13.3 bps | −7.5 | 60% | loses |
| VWAP reclaim | 602 | −3.5 bps | +2.2 | 95% | loses to costs |
| opening range | 362 | −2.2 bps | +3.4 | 100% | loses to costs |
| gap and go | 145 | +14.6 bps | +20.1 | 100% | not convincing: chance does this well too often (t = 0.7) |

In fairness to the rule: these were 60 bad days. Simply holding the 40 stocks lost 13.5%,
more than the rule's 7.8%, because the rule was mostly in cash. That is why the comparison
that matters is with random entries, which had the same bad days: they lost 15.7 bps a trade
against the rule's 23.4. Each comparison is 20 random runs. The loss is unlikely to be chance
(t = −2.2), though not beyond doubt.

A longer and better period says the same. The shipped rule on hourly bars over two years: 919 trades, −15.7 bps each, −13.7% in
total while holding the same stocks made +93.7%.

### Daily bars, 15 years

| Rule | Trades | Return | Holding the same stocks |
|---|---|---|---|
| RSI(2) pullback | 2,124 | +141% | +3,200% |
| trend following | 73 | +1,441% | +3,200% |
| 55-day breakout | 450 | +1,164% | +3,200% |

All three made money and none beat doing nothing. The 40 names were also picked knowing
they survived and grew, which flatters every number in this table.

### Dividend capture

Real ex-dividend dates over ten years, 546 events with a yield of 6% or more (the shipped
rule). Buying the day before and selling at the ex-date open made 23 bps before costs and
taxes. Holding to that day's close lost 7 bps, 30 bps worse than SPY. The product flattened
before the close, so it could not even have collected the dividend.

### What was not tested

- The news bot's signals. That needs Alpaca and Jev keys and weeks of paper trading.
- The copilot's judgment. It is new, and has never run against the real Claude API here.
- Real money. Alpaca orders have met a real account on paper only (item 4 of `HANDOFF.md`).

### Repeat it

```bash
python -m trader.backtest --all
python -m trader.backtest --strategy desk --timeframe 1Hour --days 700
```

The commands use 26 symbols, and Alpaca prices if you have keys, else Yahoo's
(`pip install yfinance`), so expect somewhat different numbers.

## Is this normal?

Yes, and it is worth knowing before spending more on it.

- Under 1% of day traders earn reliable profits after costs, in the best study of a whole
  market ([Barber, Lee, Liu and Odean](https://faculty.haas.berkeley.edu/odean/papers/day%20traders/Day%20Trading%20Skill%20110523.pdf)).
- Trading strategies run by language models look good in short tests and
  [fade when tested over longer periods and more stocks](https://arxiv.org/abs/2505.07078).
- Language models can read news well enough to predict returns, but the effect is
  [concentrated in small stocks and bad news](https://arxiv.org/abs/2304.07619v4), and it is
  sensitive to costs. This bot buys large stocks on good news: the hard end of that result.
- Trying many settings and keeping the best one finds luck. The backtester corrects for that
  with the [Deflated Sharpe Ratio](https://papers.ssrn.com/abstract=2460551).

## "Why can't we be an agentic thinkorswim, or better?"

For one person, on one computer: you can, and much of it now runs here. For comparison,
Schwab's [thinkorswim desktop](https://www.schwab.com/trading/thinkorswim/desktop) page
describes custom scripting, scanning, analysis and paper trading.

| thinkorswim-style tool | Here |
|---|---|
| Custom studies and scripts | yes: one language for charts, scans, alerts and backtests |
| Stock scanner | yes |
| Alerts | yes, and an alert can put the copilot on the case |
| Backtesting | yes, and it tells you when a result is luck |
| Options chain, risk graph, spreads | yes. Orders on paper only, and only with a known worst case |
| Order types, brackets, trailing stops | yes |
| Paper trading | yes |
| An agent that uses all of it | yes, with every order waiting for your approval |
| Drawing tools, many charts at once | **no** |
| Futures, forex, bonds | **no** |
| Full real-time US prices | **no**, unless you pay for Alpaca's [$99 a month plan](https://docs.alpaca.markets/us/docs/about-market-data-api) |
| Price ladder, level 2 | **no** |
| Mobile app | **no**. The page works on a phone |

**As a product for other people, "Claude can trade for you" is not enough.** The brokers
are already there: Schwab is
[piloting an MCP server](https://pressroom.aboutschwab.com/press-releases/press-release/2026/Schwab-Announces-Platform-Enhancements-Including-MCP-Server-to-Connect-Clients-AI-Platforms-With-Their-Schwab-Accounts/default.aspx)
that connects Claude to its accounts,
[Robinhood opened to agents](https://robinhood.com/us/en/newsroom/robinhood-is-now-open-to-agents/)
in May 2026, and [Alpaca ships its own MCP server](https://docs.alpaca.markets/us/docs/alpaca-mcp-server).
Open-source projects cover similar ground too (Vibe-Trading and TradingAgents came up in
search; they were not examined).

**What could be better than all of them is honesty.** Brokers mostly earn when you trade, so
they have little reason to tell you a trade is not worth making. This one tests an idea before you risk
money, compares it with doing nothing, makes the agent put a probability on every proposal,
and then keeps score. That is the part worth building on.

Offering it to others is a legal project as well. A tool that gives investment advice or
places trades for people for pay
[could need registration as an adviser or a broker](https://www.debevoise.com/insights/publications/2025/10/agentic-ai-in-retail-investing-navigating-regulato).
Talk to a lawyer first.

## What to do next, in order

1. **Run the news bot on paper for at least 20 trading days** and read RESULTS. It is the
   only part whose edge is still an open question.
2. **If it shows nothing, stop trying to day trade large stocks on free data.** Use the desk
   as a research and discipline tool, where it is already useful.
3. **Decide the sizing rule.** Confidence is applied twice when sizing a position
   (`FINDINGS.md`, "Not covered here"). It is a product decision, so it was left alone.
4. **Pay for full market data** before trusting any volume-based signal.
5. Then drawings, saved layouts and several charts at once.

## Known weak spots

- Approval stops the copilot and the MCP tools from trading. It does not stop an agent with
  a shell on the same computer, which could call the desk's local address itself. Set
  `DESK_TOKEN` and keep it from agents if that matters to you.
- The copilot cannot search the web.
- Backtests use today's survivors and one simple cost per trade. Real fills are worse.
- Option prices from the free feeds can be late or missing. The chance of profit is what
  prices imply, not a forecast.
- Prices are polled every two seconds. They can be streamed from Alpaca as well
  (`DESK_STREAM_SYMBOLS`), but that has only been tried briefly on a paper account.
