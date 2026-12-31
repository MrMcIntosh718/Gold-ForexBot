# CODEX JOB 13 — Gold-ForexBot repo

Compared on 2026-12-31 against [main at 96bd520](https://github.com/MrMcIntosh718/Gold-ForexBot/tree/96bd52006a19e2c7194e62d9c0cfe032766210fc) (Initial commit). The canonical workspace is `D:\Projects&Ideas\ForexGoldBot`.

**GitHub contains only two tracked files and no bot code or tests.** The entire local forex package is missing. There are no older source versions to compare.

## Tests

| Location | Test files | Collected | Passed | Skipped | Failed or errored |
|---|---:|---:|---:|---:|---:|
| Local forex | 10 | 129 | 129 | 0 | 0 |
| Local root research suite | 6 | 105 | 95 | 10 | 0 |
| Local total | 16 | 234 | 224 | 10 | 0 |
| GitHub main | 0 | 0 | 0 | 0 | 0 |

The forex suite matches the Job 7 baseline. Ten research tests require Polars, which was unavailable. GitHub pytest exited with code 5 (no tests collected).

Used Python 3.15.0 and pytest 9.2.0 in separate temporary copies. Ran `python -B -m pytest -p no:cacheprovider -o addopts= -q tests` from the local forex and research roots with fresh `--basetemp` paths after the shared pytest folder denied access. Ran `python -B -m pytest -p no:cacheprovider -q` from the GitHub checkout root.

## File comparison

Of 80 local project files, 79 are absent from GitHub and one differs. No shared path matches. GitHub has one additional path.

| Path or group | Finding |
|---|---|
| `README.md` | GitHub contains only the Gold ForexBot heading. The local root documents options research. Forex instructions are in `forex/README-forex-package.md`. |
| `.gitattributes` | GitHub only at the project root. Sets automatic text normalization. |
| `forex/` | All 40 absent, comprising 19 Python source files, 10 test files, 10 documentation or configuration files and one runtime journal. |
| Other local paths | 39 absent, comprising 12 root files, 6 research test files and 21 documentation or archive files. |

Counts use relative paths before saving this report. Excluded `.env`, caches, CodeGraph metadata and the nested `Gold ForexBot/` checkout. That checkout points to the same commit and its two files match GitHub after line-ending normalization. The journal is runtime data, listed for inventory only.

## All 79 local paths absent from GitHub

### forex (40)

~~~text
forex/CHANGES.md
forex/DAILY_BREAKOUT_REPORT.md
forex/data/trade_journal.jsonl
forex/FOREX_REVIEW.md
forex/pyproject.toml
forex/QUICK_START.md
forex/README-forex-package.md
forex/requirements-forex.txt
forex/src/forexgoldbot/__init__.py
forex/src/forexgoldbot/backtest.py
forex/src/forexgoldbot/broker.py
forex/src/forexgoldbot/broker_adapter.py
forex/src/forexgoldbot/broker_mt5.py
forex/src/forexgoldbot/config.py
forex/src/forexgoldbot/daily_breakout.py
forex/src/forexgoldbot/data.py
forex/src/forexgoldbot/indicators.py
forex/src/forexgoldbot/journal.py
forex/src/forexgoldbot/live_trader.py
forex/src/forexgoldbot/main.py
forex/src/forexgoldbot/risk.py
forex/src/forexgoldbot/rl/__init__.py
forex/src/forexgoldbot/rl/data_loader.py
forex/src/forexgoldbot/rl/forex_walk_forward.py
forex/src/forexgoldbot/rl/README.md
forex/src/forexgoldbot/rl/requirements.txt
forex/src/forexgoldbot/rl/rl_env.py
forex/src/forexgoldbot/rl/train_forex_rl.py
forex/src/forexgoldbot/signals.py
forex/SUMMARY.md
forex/tests/test_backtest.py
forex/tests/test_broker.py
forex/tests/test_broker_adapter.py
forex/tests/test_broker_mt5.py
forex/tests/test_daily_breakout.py
forex/tests/test_data.py
forex/tests/test_forex_review.py
forex/tests/test_indicators.py
forex/tests/test_risk.py
forex/tests/test_signals.py
~~~

### tests (6)

~~~text
tests/test_enrich_options_greeks.py
tests/test_options_probability_calibration.py
tests/test_options_rl.py
tests/test_options_walk_forward.py
tests/test_plan_options_sample.py
tests/test_validate_options_sample.py
~~~

### docs (21)

~~~text
docs/archive-2023/CodexBotX.txt
docs/archive-2023/CodexTradingBotEdit.txt
docs/archive-2023/ForexBot Notes2-4-23.txt
docs/archive-2023/ForexBot1.py
docs/archive-2023/ForexBot2.py
docs/archive-2023/ForexPicker.txt
docs/archive-2023/ForexTradingBot.txt
docs/archive-2023/Guide-to-ETF.jpg
docs/archive-2023/Introduction-To-Python.pdf
docs/archive-2023/StartofJarvis.txt
docs/archive-2023/StockPicker101.txt
docs/archive-2023/StockPicker2.0.txt
docs/archive-2023/StockPickerX.txt
docs/archive-2023/tensorflowGPU.txt
docs/archive-2023/trading bot reqi for GPT3.txt
docs/CHEAP_UNDERLYING_SCREEN.md
docs/source/BLUEPRINT-COMPACT.md
docs/source/BOT-EVERYTHING.md
docs/source/BOT-PLAN.md
docs/source/BOT-STACK-REVIEW.md
docs/source/OPTIONS-RL-ADDENDUM.md
~~~

### Root (12)

~~~text
enrich_options_greeks.py
ingest_parquet_lake.py
OPTIONS_ENRICHMENT_SCHEMA.md
options_probability_calibration.py
options_rl_env.py
options_rl_rules.py
options_walk_forward.py
plan_options_sample.py
requirements-research.txt
risk_guard.py
train_options_rl.py
validate_options_sample.py
~~~
