# Finding → regression test map

Regression tests for defects found in two independent reviews of commit
`d6e0768`. Every test here is **deterministic and offline**: `conftest.py`
installs an autouse kill switch that turns any real HTTP call into a failure,
and strips every trader environment variable so a developer's shell cannot
change an outcome. No test reads a credential, a real account or a `.env`.

## How to read a row

- **FIXED** — the test passes and guards the fix. A regression turns it red.
- **OPEN** — the test carries `xfail(strict=True)` and asserts the *intended
  safe behaviour*. It fails today for the reason named in the marker.

`strict=True` matters: when the defect is fixed the test reports **XPASS** and
the build goes **red** until the marker is removed. That is deliberate — it
forces the marker off in the same commit as the fix, so this table cannot drift
out of date silently.

Always verify a new xfail fails for the *right* reason:

```bash
python -m pytest tests/regressions/ --runxfail -q    # see every real failure message
```

## Open findings

None. Add new ones here as a table of ID, defect, test and severity.

## Fixed, guarded elsewhere

| ID | Defect | Fix | Test |
|---|---|---|---|
| H2 | A 207 multi-status flatten counted refused positions as closed, then suppressed retries for the session | `da3ce1d` | `test_h2_a_partially_failed_flatten_is_not_counted_as_closed` |
| A1 | `stop()` could not reach the worker thread, which finished the cycle and kept submitting orders | stop/start fixes | `test_a1_no_order_is_placed_after_stop` |
| A1b | Two concurrent `start()`s orphaned a `_loop` task that no `stop()` could reach | stop/start fixes | `test_a1b_concurrent_starts_leave_no_orphan_task` |
| E1 | Two concurrent STARTs launched two news bots; STOP killed one and reported stopped | stop/start fixes | `test_e1_concurrent_starts_launch_one_process` |
| E2 | A failed respawn left a state no later `check()` could act on | stop/start fixes | `test_e2_a_failed_respawn_schedules_another_attempt` |
| D1a | `analyze()` dropped the source of its prices | demo price fix | `test_d1a_analysis_result_carries_its_market_data_provenance` |
| D1b | Demo prices built and sent real bracket orders | demo price fix | `test_d1b_broker_modes_refuse_demo_sourced_prices` |
| F1a | `/ws/desk` never validated `Origin`; any page could read the live account stream | desk access fix | `test_f1a_websocket_rejects_a_hostile_origin` |
| F1b | No `Host` validation: DNS rebinding reached every endpoint | desk access fix | `test_f1b_requests_for_a_foreign_host_are_refused` |
| F1c | A cross-origin bodyless POST could cancel a stop-loss | desk access fix | `test_f1c_bodyless_cross_origin_cancel_is_refused` |
| H1 | The `pending` cutoff excluded the session the 16:20 ET scoring run exists to score | wrong numbers fix | `test_h1_the_pending_command_lists_same_day_decisions_after_the_close` |
| I1 | `fuse()` ignored a conflicting signal whenever another one agreed | wrong numbers fix | `test_i1_a_conflicting_signal_never_raises_confidence` |
| P1 | Concurrent fills could overspend a local portfolio | wrong numbers fix | `test_p1_concurrent_fills_cannot_overspend_the_cash_balance` |
| B1 | `flatten_owned` could sell shares an exit had already sold, out of the operator's own | closing positions fix | `test_b1_flatten_does_not_sell_an_already_exited_position` |
| B2 | `flatten_owned` left an unfilled BUY entry working | closing positions fix | `test_b2_flatten_cancels_a_working_buy_entry` |
| B3 | A flatten retry after a lost answer could sell twice | closing positions fix | `test_b3_flatten_retry_reuses_one_idempotency_key` |
| C1a | The live daily cap was checked and used in two separate steps | daily limit fix | `test_c1a_concurrent_live_buys_cannot_exceed_the_daily_cap` |
| C1a-xproc | The same cap across OS processes | daily limit fix | `test_c1a_cross_process_live_buys_cannot_exceed_the_daily_cap` |
| C1b | A buy canceled after a partial fill dropped out of the daily count | daily limit fix | `test_c1b_a_partially_filled_then_cancelled_buy_still_counts` |
| T1 | Suite red: a hard-coded fixture date aged past the 24h judge window | `ca32922` | `tests/test_desk.py::test_judge_headline_age_is_measured_against_an_injected_clock` |
| S1 | `market_clock()` shipped the API key and secret to any configured host | `df4866a` | `tests/test_alpaca.py::test_market_clock_never_sends_credentials_to_an_unapproved_host` |
| N1 | `nan`/`inf` limits parsed fine and then never enforced | `8d282a7` | `tests/test_config_numbers.py` |
| O1 | Enabling options/crypto skipped the dollar cap, allowlist and sizeability | `f52a782` | `tests/test_guard.py` (`test_option_buy_respects_the_dollar_cap` and neighbours) |
| O2 | Option *reviews* missed the 100x contract multiplier, so one order was journalled as $6 at review and $600 at placement | follow-up | `tests/test_guard.py::test_option_review_and_placement_record_the_same_notional` |
| N2 | An unusable `dollar_amount` (`nan`, `inf`, `0`, negative) short-circuited the cap, waving through whatever quantity and price sat beside it | follow-up | `tests/test_guard.py::test_an_unusable_dollar_amount_does_not_short_circuit_the_cap` |
| N3 | `portfolios.default_capital()` read `TRADING_CAPITAL` without the finite validator that `analysis` applies to the same variable | follow-up | `tests/test_config_numbers.py` |
| J1 | An exit was refused by the cooldown and the daily cap, limits meant for buys | exits and exposure fix | `test_j1_an_exit_ignores_the_cooldown_and_the_daily_cap` |
| J2 | Record mode ignored its stops, targets and the close, so its results meant nothing | exits and exposure fix | `test_j2_record_mode_obeys_its_stop_and_target` |
| J3 | A symbol already held was bought again and again | exits and exposure fix | `test_j3_a_held_symbol_is_not_bought_again` |
| J4 | No limit on open positions or total exposure | exits and exposure fix | `test_j4_open_positions_and_exposure_are_capped` |
| J5 | No daily loss stop outside the live account | exits and exposure fix | `test_j5_a_losing_day_stops_new_buys_but_not_exits` |
| J6 | On paper, the news bot's flatten closed every position in the account | exits and exposure fix | `test_j6_the_news_bot_closes_only_its_own_paper_positions` |
| J7 | Signals read the bar still forming; 16% changed once it closed | exits and exposure fix | `test_j7_signals_ignore_the_bar_still_forming` |
| J8 | A dividend could start a day trade that never holds overnight, so never collects it | exits and exposure fix | `test_j8_a_dividend_cannot_lead_a_day_trade` |
| K1 | A local fill could use a cached price of any age | workbench | `tests/test_workbench.py::test_an_old_cached_price_is_never_used_for_a_fill` |
| K2 | Demo trades went into the real journal and would have been scored as real | workbench | `tests/test_workbench.py::test_demo_trades_go_to_their_own_journal` |
| K3 | After an update, a browser could show the new page with old styles and scripts: broken layout, and HALT TRADING did nothing | stale page fix | `tests/test_desk.py::test_an_updated_desk_never_shows_with_old_styles_and_scripts` |
| K4 | `TRADER_MIN_PRICE` was not applied to Alpaca's most-active stocks, whose list has no prices, so penny stocks took the agents' places in AUTO | penny stock fix | `tests/test_scan.py::test_a_most_active_penny_stock_is_left_out` |
| K5 | An options spread showed in the desk's order list with no symbol and no side: Alpaca puts them on the legs only. Found with real paper orders | paper order checks | `tests/test_desk.py::test_the_blotter_names_an_options_spread` |
| K6 | Shares the autopilot or the news bot had bought were held overnight with no stop if it was stopped, or the autopilot switched to signals, before the close: only a running agent sold them, and their stops are day orders | end-of-day fix | `tests/test_day_end.py` |

## Deliberate properties pinned here

Not defects — behaviour that must not regress while the above are fixed:

- `test_live_sells_are_never_blocked_by_the_buy_limits` — an exit must always be possible.
- `test_portfolio_rejects_an_oversized_buy_when_uncontended` — the sequential ledger path is correct.
- `test_conflict_penalty_does_apply_when_nothing_confirms` — the penalty branch works when `confirming == 0`, so an I1 fix is visibly a change to the confirming case alone.
- `test_f1d_confirm_live_is_a_human_confirmation_not_an_access_control` — `confirm_live` is a fat-finger guard, not a security boundary.
- `test_d1c_a_freshness_check_alone_cannot_detect_simulated_data` — a constraint on how D1a/D1b may be fixed: demo bars legitimately carry current timestamps, so a bar-age guard would admit them and the execution boundary must consult `source`.
- `test_unscored_decisions_returns_rows_strictly_before_its_cutoff` — the query contract H1's fix must not loosen.

## Not covered here

- **I1 sizing.** `position_size` applies confidence twice (tier threshold, then
  multiplier), so notional is roughly quadratic in confidence. The I1 test
  asserts only the *sign* — a conflicting signal must never raise confidence —
  because the intended sizing curve is an open product decision. Settle that
  before changing `position_size`.
- **Browser-level exploitability.** `TestClient` is not a browser. The F1 tests
  prove the *server* refuses; what a given browser permits (Private
  Network Access, preflight behaviour) varies and is not asserted.
- **`.claude/settings.json` hardening.** The deny-list and PostToolUse matcher
  changes cannot be made or tested from inside this repo's own tooling — the
  project denies edits to that file, correctly. See the handoff notes.
