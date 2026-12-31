# Bot Stack Review — Compare & Optimized Plan

_Reviewed 2026-12-26. Covers every module shared/saved so far.
Companion: BOT-PLAN.md (the plan), this file (the audit + optimized order)._

## Module inventory & status
| Module | Status | Verdict |
|---|---|---|
| `BOT-PLAN.md` | Saved, Downloads | Canonical plan. 3 lanes, hardening layer. |
| `BLUEPRINT-COMPACT.md` | Saved, Downloads | Forex lane detail. Sound. |
| `OPTIONS-RL-ADDENDUM.md` | Saved, Downloads | Options lane detail. Sound. |
| `ingest_parquet_lake.py` | Saved, fixed | Alpaca stocks/options + Dukascopy → Parquet. Needs Alpaca keys. |
| `enrich_options_greeks.py` | **MISSING** | Blocker: trainer needs delta/theta/IV/underlying_close. Alpaca bars don't include them. Must build (Black-Scholes + underlying join). |
| `train_rl_trader.py` | Saved, reviewed | Forex starter. 5 known bugs (double cost, random walk, no split, entry reset, MlpPolicy). Smoke test only. |
| `train_options_rl.py` | Saved, fixed, compile-checked | Options env + PPO. Contract persistence + spread friction good. Needs enriched data. |
| `risk_guard.py` | Saved, fixed, **tested** | Kill-switch, spread caps, cooldown, SQLite idempotency. Strongest module. |
| `export_and_benchmark_onnx.py` | Shared, not yet saved | Actor-only export + parity check + latency bench. Sound design; save with I:/ paths. |
| Broker adapters (RH MCP / OANDA) | Templates only | OANDA adapter sound. Robinhood payload shape unverified — write against real MCP schema later. |
| `run_bot.py` live loop | Not built | Correctly last. Paper/shadow first. |
| Walk-forward harness | Not built | Required before trusting any backtest number. |

## Compare: what overlaps, what conflicts
- **Two trainers, one pattern.** Forex + options envs share action shape
  (Flat/Long/Short vs Flat/Call/Put), drawdown-penalized log reward,
  stationary features. Good consistency — one mental model, two lanes.
- **Spread discipline appears 3×** (selector <5%, env 3% friction,
  risk guard hard-block). Not redundancy: train-time friction teaches
  restraint, guard enforces it live. Keep all three.
- **Notional cap appears 2×** (env 15% allocation, guard 15%). Consistent.
  But note vs Danavan's real rules: $250 account, 5–10 contracts,
  $250–300 total. A 15% cap on $250 = $37.50 — **cannot buy even one
  $0.50 contract ×100 = $50.** Env/guard defaults assume $5k–10k equity.
  Decide: paper-train at $10k, then set live caps to his actual rules
  (max premium per trade, max contracts) before any live wiring.
- **DTE conflict:** plan says 14–30 DTE swing first; trainer allows
  0.5–30 DTE. Training on near-expiry contracts teaches 0DTE behavior.
  Optimized: train min_dte=7, max_dte=30 first; widen only with evidence.
- **Path drift:** shared scripts say E:/TradingData; reality is I: (models
  already there), C: at 9.12 GB free. All saved copies corrected to I:/.
- **MlpPolicy everywhere:** flattened 64×9 window, no time sense.
  Acceptable v1; GRU/1D-CNN extractor is the known upgrade, both lanes.
- **Confidence gating (ONNX probs ≥0.55)** is a genuinely good addition —
  filters borderline flips without retraining. Keep in live loop design.

## Optimized build order (single chain, no skipping)
1. **Alpaca free account + keys** in `.env` (never chat/GitHub).
2. **Ingest 1 month** SPY/QQQ stocks + options; verify Parquet on I:.
3. **Build `enrich_options_greeks.py`** — Black-Scholes Greeks/IV +
   underlying join → `options_enriched_1m`. Label synthetic Greeks.
4. **Train options PPO v1** — min_dte=7/max_dte=30, paper equity $10k.
5. **Walk-forward harness** — rolling months, out-of-sample Sharpe /
   win rate / max drawdown. No live talk before this.
6. **ONNX export + parity + latency bench** (<2 ms p99, 1 thread).
7. **Shadow parity 2 weeks** — Alpaca Paper + OANDA Practice,
   compare fills vs backtest assumptions.
8. **Forex lane in parallel** — OANDA Practice downloader, fix the
   5 starter bugs, intraday before scalping.
9. **Live loop last** — ONNX → selector → `risk_guard.py` → broker,
   caps rewritten to Danavan's $250 / 5–10 contract rules,
   every order confirmed by him until shadow parity is proven.

## Risk notes
- Robinhood Agentic MCP: single-leg only (fits his style), no paper
  sandbox (hence shadow parity), payload schema unverified.
- PDT: he was restricted before. Check account type before live;
  cash avoids PDT but locks settlement funds.
- Free Alpaca options data is delayed/limited: training only,
  live quotes/Greeks via Robinhood MCP.
- Cerebro 16 GB RAM: pause LM Studio during training; contract_lookup
  dict and month-chunked ingestion keep footprint bounded.
- Kill-switch defaults (−2.5%/day, 15% notional) must be re-tuned
  to account size before live — see conflict note above.
