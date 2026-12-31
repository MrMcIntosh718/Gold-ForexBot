# CODEX JOB 7 — Forex review verification

Reviewed 8 claims in the canonical ForexGoldBot tree. **3 VERIFIED and fixed, 4 FALSE, 1 STALE.** Verdicts describe the pre-edit behavior. Source references below use the saved files under `forex/src/forexgoldbot/` unless marked “before”.

| Claim | Verdict | Evidence and action |
|---|---|---|
| Signals take O(n²) in a backtest | VERIFIED | Before, `backtest.py:45,49,75` repeated full-history work per bar through `signals.py:18,41,60`. Now `signals.py:16-27` caches each requested indicator for a fixed history and `backtest.py:35-36,50-51` computes ATR once and indexes by bar. This addresses indicator work only. |
| Wilder ATR is misaligned | FALSE | `indicators.py:21-30` shifts the previous close by one row and retains the input index for aligned OHLC. Period 14 yields 13 warmup rows and the first value on row 14. The existing EWM initialization was left unchanged. |
| Backtest uses future bars | VERIFIED | Before, `backtest.py:40-46` ignored the requested index after warmup and `signals.py:23-24,42-43,61-63` read the final rows. Now `signals.py:36-37,55-56,74-76,91-118` reads the requested bar. `backtest.py:49-75` uses the previous completed bar's signal and ATR, fills at the next open and checks that bar's range. Historical results can change. |
| Only one position is supported | FALSE | `broker.py:126,182,198` stores and processes multiple positions. `backtest.py:52-68` has no single-position limit. The separate daily breakout strategy intentionally limits each symbol to one position at `daily_breakout.py:44,72`. |
| MT5 can miss disconnect | VERIFIED | Before, `live_trader.py:124,229-237,272` disconnected only through timeout cleanup. Now `live_trader.py:104-111` disconnects in a finally block after successful connection, including stop, interrupt and exception paths. The existing close-all policy remains limited to timeout. `broker_mt5.py:75-77,134-141` also handles the absent optional module and repeated disconnects. |
| Truncated “Robi” | STALE | Interpreted as a partial Robinhood configuration or export. `config.py:135-148` defines the complete RobinhoodConfig and `__init__.py:2,20` imports and exports it. `broker.py:54` identifies the broker as future work. No partial token found. The original excerpt and prior version were unavailable. |
| Simultaneous SL/TP hits conflict | FALSE | `broker.py:204-226` checks the stop first for both directions and queues one exit. Exact intrabar ordering cannot be inferred from OHLC. |
| No volume support | FALSE | `broker_mt5.py:211-212` maps both tick-volume spellings to Volume. `data.py:6,37,45,68` requires only OHLC and preserves extra columns. The strategies in `signals.py:29-89` do not use volume. No filter added. |

## Verification

Tests ran from the project root with `forex/src` on PYTHONPATH and fresh pytest temporary directories. Post-edit runs directed the default trade journal to a temporary directory.

| Suite | Before | After |
|---|---:|---:|
| forex/tests | 115 passed | 129 passed |
| Entire project including forex | 210 passed, 10 skipped | 224 passed, 10 skipped |

Zero final failures or errors. All 10 skips require unavailable Polars. The 14 new cases in `forex/tests/test_forex_review.py` check prefix equivalence across four strategies (25), indicator call counts (33), ATR alignment (43), next-open execution (51), dual hits (71), absent MT5 (79) and four live exit paths (88).

Six saved files include the four modified modules `signals.py`, `backtest.py`, `live_trader.py`, `broker_mt5.py`, the new test file and this report. No live terminal or real market data was used. Live execution remains unverified.
