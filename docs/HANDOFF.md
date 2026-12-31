# Handoff: what still needs to be done

Written 31 December 2026, for whoever picks this up next, a person or a Claude session. It replaces
the version of earlier that day: finished items are out, what a full read of the code turned up is in,
and the numbers have changed.

[FINDINGS.md](../tests/regressions/FINDINGS.md) lists every defect fixed so far, with its test.
[EVALUATION.md](EVALUATION.md) has the grades and the strategy results.

| # | What | Who | Time |
|---|---|---|---|
| 1 | Replace the NewsAPI key | **owner** | 5 minutes, today |
| 2 | Update the computer the desk runs on, and look at the new log | owner, or Claude Code there | 5 minutes |
| 3 | See whether the desk sells before the close | owner, or Claude Code there | first trading day after 2 |
| 4 | One line in `.claude/settings.json` | **owner only** | 5 minutes |
| 5 | Settle the news bot's thresholds | **owner** | 5 minutes, before 6 |
| 6 | Paper trial of the news bot | runs by itself | 20 or more trading days |
| 7 | First real copilot conversation | owner's Claude account | an hour |
| 8 | Close an options position from the desk | Claude can build it | a day |
| 9 | Sell shares left over from an earlier day | owner decides, Claude builds | half a day |
| 10 | The order guard blocks sales at the daily limit | owner decides, Claude builds | an hour |
| 11 | An agent with a shell can approve its own trade | **owner**, before real money | days |
| 12 | Smaller things | Claude | varies |

Three more are [left out for now](#left-out-for-now) by the owner's choice. Do not start them.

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

## For the owner

### 1. Replace the NewsAPI key

The desk printed the key in its warnings, because it was part of the web address. That is fixed, but
the old key is in earlier terminal output and may be in `data/newsbot.log`.

- **Do:** get a new key at newsapi.org and put it in `.env` as `NEWS_API_KEY`, or leave that line
  empty. The free plan's news is about a day old, and Alpaca's news does not need it.
- **Done when:** the old key no longer works.

### 2. Update the computer the desk runs on

Nothing changes there until it has the new code and the desk is started again.

- **Do:** `git checkout main && git pull`, stop the desk, start it again.
- **Done when:** it prints `Log: .../logs/desk.log`, and that file has a line with "Starting on Python".
- **Left from the old program, and unused:** `logs/ai_day_trader.log`, and any `core/`, `utils/`,
  `config/` and `scripts/` folders that git does not know. Look inside before deleting them.

### 3. See whether the desk sells before the close

Before every close the desk sells what the news bot and the autopilot bought that day. The tests cover
it, but it has not been seen on a real Alpaca account.

- **Check, on a day when the news bot bought something:** at about 15:50 New York time its shares are
  sold, and a position bought by hand stays.
- **Done when:** seen once. It is in the activity list and in `logs/desk.log`. If it goes wrong, close
  the position on Alpaca's page and write a finding.

### 4. Record every Robinhood review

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

### 5. Settle the news bot's thresholds

The `NEWSBOT_*` thresholds were set before `jev-1.16.0`. The same headlines went through both versions
on 31 December 2026, up to 50 per stock from the last 30 days: 24 large stocks (860 headlines), and 28
from the bot's own AUTO lists (233).

| Headlines that pass | Large, 1.14.0 | Large, 1.16.0 | AUTO, 1.14.0 | AUTO, 1.16.0 |
|---|---|---|---|---|
| `relevance` ≥ 0.8 | 766 | 640 | 129 | 107 |
| `materiality` ≥ 0.6 | 157 | 65 | 65 | 33 |
| `p_bullish` ≥ 0.75 | 371 | 205 | 100 | 70 |
| `p_bearish` ≥ 0.75 | 207 | 185 | 51 | 41 |
| All rules: buy / bearish | 69 / 65 | 27 / 28 | 13 / 17 | 8 / 9 |

Materiality is about 0.10 lower on 1.16.0. Asking twice moved it by 0.01 (median), so the shift is real.

- **Recommended:** `NEWSBOT_MIN_MATERIALITY=0.5`, the rest unchanged. It gives 59 / 52 and 14 / 11.
  That does not show that more signals make money, only that there are about as many as before.
- **Goes with it:** the scan has the same limit written in the code, `MATERIAL_MATERIALITY = 0.5` in
  `trader/scan.py`. The same shift would make it 0.4. It only decides which stocks come first.
- **Done when:** `.env` has the value the owner wants, and "Known gaps" in `docs/PLAN.md` says so.

### 6. Paper trial of the news bot

The only part whose edge is still unknown. It can start on Monday 4 January 2027, once 2 and 5 are done.

- Set `NEWSBOT_EXECUTION=paper` and leave the desk running through every close.
- The desk scores finished days itself. RESULTS shows the outcome, after costs and against SPY. It
  gives no verdict before 30 trades on 20 days.
- Do not change the thresholds during the trial, or start counting again if you do.
- **Done when:** RESULTS gives a verdict. If there is no edge, it does not go to real money.

### 7. First real copilot conversation

The copilot has only talked to a local stand-in for the Claude API. The README's Setup section has
the sign-in. The default model needs an account that allows 30-day data retention.

- **Check:** an ordinary question, a backtest, a proposal that you reject and one that you approve
  into a local portfolio, STOP in the middle of an answer, a question after restarting the desk
  that refers to an earlier answer, and that the day's cost on screen is close to the Claude
  Console's. A stopped answer counts too, but its cost is an estimate.
- **Done when:** all of that works and the daily limit stops it. Set `COPILOT_MAX_USD_PER_DAY` low
  to test that.

## To build

### 8. Close an options position from the desk

**Suggested first.** The desk can open an options position but not close it: `order_payload` in
`trader/options.py` sends every leg as `_to_open`. Until this is built, close one on Alpaca's page.

- **Needed:** the options positions the account holds, a button that builds the opposite order, its
  price and result shown first, and HALT letting it through.
- **Then:** fill a spread on the paper account and close it. This is the last real order check left.

### 9. Sell shares left over from an earlier day

Every automatic sale looks only at orders of the current day (`owned_positions` in `trader/alpaca.py`).
If the desk is off at the close, what the agents bought stays in the account, without a stop, and
nothing sells it later. Confirmed by running it with a buy from the day before.

- **Today:** look at your positions after a day when the desk was off, and sell by hand.
- **Decide:** should the desk only warn about such shares, or sell them when the market opens? Suggested:
  warn first, because an old agent buy is harder to tell from your own shares of the same stock.

### 10. The order guard blocks sales at the daily limit

Once `TRADER_MAX_ORDERS_PER_DAY` is reached, the guard for Robinhood orders in Claude Code blocks a
sale as well as a buy (`_check_daily_cap` in `trader/guard.py`). Confirmed by running it. A
position could then not be closed there until the next day, only in Robinhood itself.

- **Decide:** should sales be free of the limit, as they are on Alpaca? Suggested: yes. It loosens a
  safety check, so it needs the owner's word.

### 11. An agent with a shell can approve its own trade

**Confirmed:** in demo mode, a plain local request to `/api/desk/proposals/{id}/approve`, with no
browser and no token, approved and filled a proposal. The copilot and the MCP tools cannot do this.
A Claude Code session, or any program running as the same user, can. On a live account it would
only have to add `confirm_live`.

- **What helps today:** with `DESK_TOKEN` set, the same request gets a 401. But the token is in
  `.env`, which a program running as the same user can read.
- **What does not help:** a confirmation code on the page, or a check on the browser's headers. The
  same program can read or fake both.
- **What would close it:** run the desk as a different system user from the agents, or approve
  on a second device with its own key.
- **Recommended:** leave it while everything is on paper, and run the desk as its own user before any
  real money.
- **Where:** `DeskAccess` and `browser_refusal` in `trader/desk.py`, the approve route in
  `trader/workbench.py`, `approve` in `trader/proposals.py`.

### 12. Smaller things

- **A long copilot conversation gets expensive.** All of it is sent with every question until you press
  NEW. It could shorten old parts itself.
- **Market data:** the free feed covers one exchange, about 2.5% of volume. Only the paid plan
  fixes that.
- **Robinhood outside Claude Code:** tools used from Claude Desktop or claude.ai are not checked by the
  order guard. Nothing in this repository can change that.
- **Copilot web search:** not available. Results would be untrusted text next to order tools.
- **Not built:** chart drawings, several charts at once, saved layouts, futures, forex, level 2, a
  mobile app.

## What was checked, and what was not

On 31 December 2026 every program file was read, and each suspicion was run before it was called a
defect. That gave findings K7 to K20, all fixed with a test.

- **Checked:** the whole test suite on Python 3.11 to 3.14; each fix taken out again to see a test fail;
  the desk in demo mode on 3.14, using every tab, with no errors in the browser or the log.
- **Checked on a real paper account earlier that day:** limit, stop, stop limit, trailing and bracket
  orders, cancelling, HALT, a restart with an open order, streamed prices.
- **Not checked:** the fixes of K7 to K20 on a real Alpaca account, a real Claude conversation, anything
  on a live account, Windows, macOS, and the desk running for days without a restart.
- Right after a sale, Alpaca's lists disagree for about half a second. The desk may refuse the next
  sale with "already in open sell orders". Trying again works.

## Where to look when something is wrong

| File | What is in it |
|---|---|
| `logs/desk.log` | The desk: starts, orders, refusals, warnings, errors, the autopilot |
| `logs/newsbot.log` | The news bot's own output |
| `logs/desk-demo.log` | The desk in demo mode |

A file that reaches 5 MB is renamed to `.log.1`. Keys are replaced by `***`. A warning that keeps
coming back is written once every ten minutes, with its count. `python -m trader.status` shows the
settings and names one that cannot be used.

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

> Read docs/HANDOFF.md and follow its rules. Do items 2 and 3 if this is the computer the desk runs on.
> Then tell me what you need from me, and start on item 8. Do not start anything under "Left out for now".
