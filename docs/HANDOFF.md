# Handoff: what is left to fix

Written 31 December 2026, for whoever picks this up next, a person or a Claude session. Updated
the same day: item 1 is done, and so are the two parts of item 8 that could be built without the
owner's keys. Items 2 to 7 need the owner. All 737 tests pass on Python 3.11, 3.12 and 3.13.

[EVALUATION.md](EVALUATION.md) has the grades, the strategy results and the reasons.
[FINDINGS.md](../tests/regressions/FINDINGS.md) lists every defect already fixed, with its test.

| # | Item | Who | Size | State |
|---|---|---|---|---|
| 1 | Update FastAPI | anyone | minutes | **done** |
| 2 | One line in `.claude/settings.json` | **owner only** | minutes | ready, tested |
| 3 | Re-check the news bot's thresholds | needs the owner's keys | an hour | ready |
| 4 | First real paper orders | needs the owner's keys | one trading day | ready |
| 5 | First real copilot conversation | needs a Claude API account | an hour | ready |
| 6 | Paper trial of the news bot | needs the owner's keys | 20+ trading days | after 3 and 4 |
| 7 | An agent with a shell can approve its own trade | needs a decision | days | design below |
| 8 | Smaller gaps | anyone | varies | copilot memory and streamed prices built, the rest optional |

Three more items are [left out for now](#left-out-for-now) by the owner's choice. Do not start them.

## Rules for this work

- Stay on paper: `ALPACA_LIVE_TRADING=false`, `DESK_AUTOPILOT_MODE=signals`. The autopilot's rule
  loses money.
- Agents may not read `.env` or edit `.claude/settings.json` or `.claude/hooks/`. If a step needs
  that, stop and ask the owner. Do not work around it.
- Every fix gets a test that fails without it. A defect also gets a row in `FINDINGS.md`.
- Never skip a test to make the suite pass. Add changes to `CHANGELOG.md`.

```bash
python -m pytest
node --check static/js/desk.js && node --check static/js/desk-api.js && node --check static/js/workbench.js
python -m trader.desk demo     # simulated prices, no keys needed
```

## The fixes

### 1. Update FastAPI

**Done.** `requirements.txt` pins `fastapi==0.170.8`. In fresh installs the tests pass on Python
3.11, 3.12 and 3.13, and in demo mode the page connects (LIVE at the top right) and prices move.

### 2. Record every Robinhood review

The hook that records what Claude Code reviewed only listens for `review_equity_order`. Reviews of
options and of two-part exit (OCO) orders are not recorded. With `TRADER_ALLOWED_SYMBOLS` set, every
options order is blocked, because the guard never sees the contract lookup.

- **Do (owner):** in `.claude/settings.json`, under `PostToolUse`, replace the matcher with this
  line, then restart Claude Code:

  ```json
  "matcher": "mcp__.*[Rr]obinhood.*__(review_.*_order|preview_crypto_order|place_.*_order|exercise_option|get_option_instruments)$",
  ```

- **Checked:** the new line catches everything the old one did, plus `review_advanced_order`,
  `review_option_order`, `preview_crypto_order` and `get_option_instruments`. `trader.guard` already
  handles all of them.
- **Then:** remove the first point under "Known gaps" in `docs/PLAN.md`, and the "Until then"
  wording in the README's order guard section.
- **Done when:** after reviewing an OCO order, `python -m trader.journal events` shows it.

### 3. Re-check the news bot's thresholds

The `NEWSBOT_*` thresholds were set before `jev-1.16.0`, and a new model version can shift its
probabilities. Alpaca's news publishers have changed as well.

- **Do:** replay the same headlines through both versions, for five or more symbols that had news.
  It never trades and never writes to the journal:

  ```bash
  python -m trader.newsbot replay NVDA --hours 48 --model jev-1.14.0
  python -m trader.newsbot replay NVDA --hours 48 --model jev-1.16.0
  ```

- **Compare:** `relevance`, `materiality`, `p_bullish` and `p_bearish` per headline, and how many
  headlines pass each threshold.
- **Done when:** the owner has kept or changed the thresholds in `.env`, and `PLAN.md` says so.
  Do not tune them on a handful of headlines: that fits luck.

### 4. First real paper orders

Nothing that sends an order has ever run against a real Alpaca account, only a simulated broker.
On the **paper** account, during market hours, check each of these on Alpaca's own page as well:

- [ ] Limit, stop, stop limit and trailing orders from the ticket, and cancelling them.
- [ ] A buy with a target and a stop loss. Both exits appear, and one cancels the other.
- [ ] The news bot closes its own shares before the close, and leaves alone a position bought by hand.
- [ ] HALT cancels waiting buys, blocks a new one, and still lets you sell.
- [ ] An options spread at a limit price.
- [ ] Stopping the desk while an order is open, then starting it again.
- [ ] With `DESK_STREAM_SYMBOLS=30`, the desk's event log says "Prices are streaming from Alpaca",
      prices move more often than every two seconds, and the news bot stays connected.

**Done when** all pass. Write any difference up as a finding, with a test.

### 5. First real copilot conversation

The copilot has only talked to a local stand-in for the Claude API. The README's Setup section has
the sign-in. The default model needs an account that allows 30-day data retention.

- **Check:** an ordinary question, a backtest, a proposal that you reject and one that you approve
  into a local portfolio, STOP in the middle of an answer, a question after restarting the desk
  that refers to an earlier answer, and that the day's cost on screen is close to the Claude
  Console's.
- **Done when:** all of that works and the daily limit stops it. Set `COPILOT_MAX_USD_PER_DAY` low
  to test that.

### 6. Paper trial of the news bot

The only part whose edge is still unknown. Set `NEWSBOT_EXECUTION=paper` and leave the desk running.

- It scores finished days itself. RESULTS shows the outcome, after costs and against SPY.
- It gives no verdict before 30 trades on 20 days. Do not change thresholds during the trial, or
  start counting again if you do.
- **Done when:** RESULTS gives a verdict. If there is no edge, it does not go to real money.

### 7. An agent with a shell can approve its own trade

**Confirmed:** in demo mode, a plain local request to `/api/desk/proposals/{id}/approve`, with no
browser and no token, approved and filled a proposal. The copilot and the MCP tools cannot do this.
A Claude Code session, or any program running as the same user, can. On a live account it would
only have to add `confirm_live`.

- **What helps today:** with `DESK_TOKEN` set, the same request gets a 401. But the token is in
  `.env`, which a program running as the same user can read.
- **What does not help:** a confirmation code on the page, or a check on the browser's headers. The
  same program can read or fake both.
- **What would close it:** run agents as a different system user from the desk, or approve
  somewhere the agent cannot reach, such as a second device with its own key.
- **Decision for the owner:** is this worth solving while everything is on paper? It should be
  settled before any real money.
- **Where:** `DeskAccess` and `browser_refusal` in `trader/desk.py`, the approve route in
  `trader/workbench.py`, `approve` in `trader/proposals.py`.

### 8. Smaller gaps

- **Copilot memory: built.** The conversation is in the journal database (`copilot_memory`) and is
  sent again unchanged after a restart. If an update changed the instructions or tools, Claude's
  private reasoning is left out, because the API refuses it under new ones. Item 5 is its first
  real test.
- **Copilot web search:** not available. Results would be untrusted text sitting beside order tools,
  so keep the approval step as it is.
- **Streaming prices: built, off by default.** `DESK_STREAM_SYMBOLS=30` streams up to
  [30 symbols on the free plan](https://docs.alpaca.markets/us/docs/about-market-data-api) on top
  of the polls (`trader/price_stream.py`). It has only met a stand-in: item 4 is its first real
  test. Alpaca limits connections, and its documentation does not say whether the news bot's
  stream counts towards the same limit.
- **Market data:** the free feed covers one exchange, about 2.5% of volume. Only the paid plan
  fixes that.
- **Order guard:** it works only inside Claude Code. Robinhood tools used from Claude Desktop or
  claude.ai are not checked. Nothing in this repository can change that.
- **Not built:** chart drawings, several charts at once, saved layouts, futures, forex, level 2, a
  mobile app.

## Left out for now

The owner chose on 31 December 2026 to leave these. The facts are here so that nobody has to work
them out again.

- **The built-in trading rule loses money.** Tested on real prices, in `EVALUATION.md`. There is no
  bug to fix. The autopilot warns before sending orders but can still be switched on.
- **Position size counts confidence twice.** `position_size` in `trader/analysis.py` picks a tier
  from the confidence, then multiplies by it again:

  | Confidence | 0.30 | 0.49 | 0.50 | 0.69 | 0.70 | 0.95 |
  |---|---|---|---|---|---|---|
  | Share of capital today, before the volatility cut | 0.6% | 1.0% | 3.0% | 4.1% | 7.0% | 9.5% |

  So size jumps at 0.50 and 0.70, and falls below `MIN_POSITION_PERCENTAGE` (2%), which the
  settings say cannot happen. **Counting it once makes some trades bigger.** The mildest version is
  `max(MIN, MAX × confidence)`: nothing changes from 0.70 up, and 0.50 goes from 3% to 5%.
  `tests/test_analysis.py` pins today's numbers.
- **`journal summary` mixes all agents together.** RESULTS and `python -m trader.performance report`
  keep them apart. The simplest fix is to make `summary` point there.

## To start a Claude session on this

> Read docs/HANDOFF.md and follow its rules. Tell me what you need from me for items 2 to 6, and
> help me with the one I pick. Do not start anything under "Left out for now".
