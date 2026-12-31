# Trading Bot — Everything Combined

_Combined 2026-12-26 at Danavan's request. Contains: BOT-PLAN, BOT-STACK-REVIEW, BLUEPRINT-COMPACT, OPTIONS-RL-ADDENDUM, and all scripts (ingest, risk guard, forex starter, options trainer)._

---

<!-- ===== BOT-PLAN.md ===== -->

# Trading Bot Plan — ForexGoldBot + Options RL

_Saved 2026-12-26 at Danavan's request. Merges the compact ForexGoldBot
blueprint, the options RL addendum, and the ingestion script.
Files in this folder: BLUEPRINT-COMPACT.md · OPTIONS-RL-ADDENDUM.md ·
train_rl_trader.py · ingest_parquet_lake.py · BOT-PLAN.md (this file)._

## Three lanes, never mixed
1. **ForexGoldBot** — RL forex/gold bot, OANDA execution, long-term build.
2. **Options RL** — single-leg calls/puts via Robinhood Agentic MCP,
   trained on Alpaca historical options data.
3. **Robinhood restart** — $250, options scaling 5–10 contracts,
   ~$250–300 total, ≥28–30% est. chance of profit, small max loss;
   dividend holds Ford (F) + Coca-Cola (KO) for the long run.
   Watchlisted: NIO Jan/Feb 2027 $2.50 calls, Ford Jan 2027 $12.50 call,
   PSEC on "Highest Dividend Rate".
Bot lanes paper-trade first. Every live order confirmed by Danavan.

---

## Lane 1: ForexGoldBot (OANDA, not MT5)
- Python-native REST v20, headless; 1-unit exact sizing;
  sub-accounts isolate SCALP / INTRADAY / SWING under US FIFO.
- Start OANDA Practice. Standard spread ~1.4 pips EUR/USD kills scalping;
  Core Pricing only if live later. US: no CFDs, no hedging,
  50:1 majors / 20:1 minors.
- Mode priority: Intraday → Swing → Scalping last.

### Build order (do not skip ahead)
1. **Data first.** Dukascopy free history + OANDA Practice candles.
   Parquet on I:/D:, never C: (9.12 GB free on 2026-12-26).
2. **Fast filter.** VectorBT sweeps kill weak ideas cheaply.
3. **Realistic sim.** NautilusTrader event-driven replay:
   spread, commission, slippage, latency.
4. **Supervised warm-start.** Triple-barrier labels
   (+2 ATR TP / −1 ATR SL / time stop), GRU or 1D-CNN+Attention encoder.
5. **RL policy.** PPO (Flat/Long/Short) or SAC (sizing −1..+1),
   Gymnasium + Stable-Baselines3.
6. **Validate.** Purged walk-forward + embargo; domain randomization
   (spread 1.0–2.5×, slippage). Never shuffle time series.
7. **Paper trade.** ONNX policy on OANDA Practice 2–4 weeks;
   live only after fill parity checks out.

### Features (stationary only)
Log returns · ATR(14)/price · (Close−EMA50)/ATR · (Close−EMA200)/ATR ·
RSI centered · spread/ATR · sin/cos session time.
Portfolio: position, unrealized PnL (ATR multiples), bars held.

### Reward
`Reward = Δlog(Equity) − λ1·TxCost − λ2·max(0, Drawdown − 2%)²`

### Starter script fixes (`train_rl_trader.py`)
- [ ] Double-counted transaction cost (equity AND reward) — keep one.
- [ ] Random-walk data = smoke test only — replace with real data.
- [ ] No train/test split, fixed start — randomize starts, walk-forward.
- [ ] Entry price resets on flip — track per-position entry.
- [ ] MlpPolicy on flattened window — GRU/1D-CNN extractor.

---

## Lane 2: Options RL (Robinhood MCP + Alpaca data)
Verified 2026-12-26: Muse's Robinhood connector exposes option chains,
instruments, historicals, positions, order review/cancel.
Agents are single-leg only — which matches Danavan's style anyway
(long calls/puts, max loss = premium).

### Architecture: policy + deterministic selector
- RL action space: 0 = Flat, 1 = Buy Call, 2 = Buy Put.
  Never let the net pick from 500 raw contracts.
- Contract selector (plain Python, outside the net): highest-liquidity
  contract matching 0.40–0.50 delta, bid-ask spread <5% of mid,
  **14–30 DTE swing first** (0DTE decays too fast for his budget/odds).
- Observation: stationary underlying features + IV rank + DTE +
  bid-ask spread %. Agent must see spread width before entering.
- Reward: same drawdown/cost shape as Lane 1, plus full spread
  slippage subtracted on entry AND exit, theta decay priced in.

### Data
- Alpaca free historical options bars (liquid names: SPY, QQQ, NVDA,
  TSLA, AAPL) + paper trading. Free tier is delayed/limited —
  training only; live Greeks/quotes via Robinhood MCP.
- Black-Scholes reconstruction from underlying 1-min bars as filler;
  validate final policy on real OPRA chains. Label synthetic Greeks.
- Ingestion: `ingest_parquet_lake.py` — Polars, Hive-partitioned
  Parquet (symbol/year/month), Float32, dedupe on (symbol, timestamp),
  lazy `scan_parquet` reads. Data root on I:/D:, never C:.
  Alpaca keys in `.env`, never in chat or GitHub.

### Options build order
1. Alpaca free account + keys in `.env`.
2. Ingest 1 month SPY/QQQ stocks + a few contracts; verify Parquet.
3. Contract selector as rules; test read-only vs Robinhood chains
   (`review_option_order`, no placement).
4. OptionsTradingEnv with spread slippage + theta in reward.
5. Paper trade 2–4 weeks (Alpaca paper / Robinhood review-only).
6. Live single-leg only within $250 / 5–10 contract rules,
   each order confirmed by Danavan. Check PDT/account type first —
   he was restricted before; cash avoids PDT but locks settlement funds.

---

## Cerebro budget (16 GB DDR4 / RX 9060 XT 16 GB VRAM)
- Bottleneck = system RAM. RL nets <1.5 GB VRAM.
- Windows ~4.5 GB · Postgres/OMS ~1.5 GB · training ~4 GB
  (max 4 SubprocVecEnv workers, float32, memory-mapped) · ~6 GB headroom.
- Pause LM Studio during training.
- PyTorch: torch-directml or CPU small batches. Live inference ONNX <1–2 ms.

---

## Hardening layer (added 2026-12-26)
1. **Meta-regime router above the policy.** Lightweight classifier
   (ADX(14), ATR percentile, session clock) routes states to specialized
   policies/sub-accounts: high-ADX London–NY overlap → fast policy,
   trending daily → swing, force Flat in illiquid rollover / pre-FOMC-CPI.
   Stops scalping overnight chop or holding short-dated options over gaps.
   Note: router is a later layer — one intraday/swing policy first,
   split only when it demonstrably struggles across regimes.
2. **Deterministic contract + liquidity guardrail (options).** Net never
   outputs tickers; selector enforces 0.40–0.50 delta, 14–30 DTE swing
   (1–3 DTE only later), hard-block spread >5% of mid or thin open interest.
3. **Pre-trade risk + kill-switch daemon** between ONNX inference and
   broker APIs (Robinhood MCP + OANDA v20): daily loss/drawdown lockout
   (e.g. −2.5% realized+unrealized → liquidate, pause entries 24h);
   idempotent order ledger — log intent with unique client order ID
   before sending, so reconnects never double-fire.
4. **ONNX export for live execution.** onnxruntime, <2 ms inference,
   tens of MB RAM; frees Cerebro's RX 9060 XT + 16 GB RAM for training.
   A $10–20/mo VPS is an option later — only once paper parity passes,
   and keep API keys off it until then.
5. **2-week shadow parity audit before live capital.** Robinhood Agentic
   MCP has no paper sandbox, so: Stage 1 run ONNX live against Alpaca
   Paper (stocks/options) + OANDA Practice (forex) on real quotes;
   Stage 2 compare paper fills vs backtest predictions on the same
   timestamps. Fund live sub-accounts only when slippage matches
   backtest assumptions.

---

## Deployment split: local training, cloud execution (added 2026-12-26)
- **Local (Cerebro):** historical Parquet lake + training. Polars on local
  NVMe, PPO on owned compute, zero cloud storage/GPU fees. Reality check:
  no 2 TB drive confirmed — models/data live on I: (1 TB games drive),
  C: nearly full. A dedicated data NVMe is a future purchase, not current.
- **Cloud VPS (live only):** ONNX policy + `risk_guard.py` + broker
  connectors, ~2 vCPU / 2–4 GB RAM, rolling buffer of recent bars in
  memory/SQLite — no historical lake on the server. 24/7 uptime, no home
  power/internet/Windows-update risk to open positions.
- **Repo boundary:** `training/` (local: reads Parquet, outputs
  `policy.onnx` + `scaler.json`) vs `live/` (server: policy, scaler,
  risk guard, streaming feature builder). Note: no scaler exists yet —
  features are stationary/clipped by construction; add scaler.json only
  if normalization is introduced, and version it with the policy.
- **Sync discipline:** every retrain ships `.onnx` + scaler as one
  versioned bundle; parity-check on the VPS before it trades.
  API keys live only on the VPS (env vars, never repo) — that is the
  trade: uptime vs keys off your own machine. Paper/shadow first.

---

## Storage sizing (added 2026-12-26)
- Danavan asked about 20 years of data / 8 TB HDD. Reality: free 1-min
  options history (Alpaca) covers roughly the last 5–10 years at best;
  2006-era 1-min chains need paid institutional feeds. Stocks/forex
  20 years is feasible (Dukascopy from ~2003–2007 by pair).
- Filtered options (0.20–0.80 delta, 0–45 DTE, 15–25 tickers) is what
  makes any of this fit; unfiltered 20-yr options = multi-TB.
- 8 TB HDD = cold archive only. Train/enrich off NVMe; HDD random I/O
  stalls Polars joins and episode sampling. Tiered cold→hot workflow
  if he buys one. Keep 20–25% free on the working drive.
- Start small regardless: 1 month SPY/QQQ first, prove the pipeline,
  then scale years/tickers. Storage follows evidence, not ambition.
- Still open: D:/F:/I: speed test to pick the best current drive.

## Not now
Blood language (pre-alpha) — watch only. 0DTE scalping — later if ever.
Multi-leg spreads via agent — not supported, not his style.

---

<!-- ===== BOT-STACK-REVIEW.md ===== -->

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

---

<!-- ===== BLUEPRINT-COMPACT.md ===== -->

# ForexGoldBot — Compact Blueprint

_Optimized 2026-12-26 from Danavan's RL architecture recap + starter PPO script review._

## Decision: OANDA, not MT5
- Python-native REST v20 API, headless. MT5 = MQL5 or fragile desktop-terminal bridge.
- 1-unit exact position sizing (MT5 min 0.01 lot = 1,000 units — too coarse for small account).
- Up to 19 sub-accounts → isolate SCALP / INTRADAY / SWING so US FIFO never closes a swing trade early.
- Start on **OANDA Practice** (free, same API). Standard US spread ~1.4 pips EUR/USD kills scalping; Core Pricing only if live later.
- US rules: no CFDs (spot FX + metals only), no hedging, leverage 50:1 majors / 20:1 minors.

## Build order (do not skip ahead)
1. **Data first.** Dukascopy free tick history (15+ yrs, real bid/ask) + OANDA Practice candles for broker parity. Store Parquet on D:, keep C: clean.
2. **Fast filter.** VectorBT parameter sweeps to kill weak ideas cheaply.
3. **Realistic sim.** NautilusTrader (or Backtesting.py) event-driven replay: spread, commission, slippage, latency.
4. **Supervised warm-start.** Triple-barrier labels (+2 ATR TP / −1 ATR SL / time stop), train GRU or 1D-CNN+Attention encoder.
5. **RL policy.** PPO (discrete Flat/Long/Short) or SAC (continuous sizing −1..+1). Gymnasium + Stable-Baselines3.
6. **Validate.** Purged walk-forward splits + embargo; domain randomization (spread spikes 1.0–2.5×, slippage). Never shuffle time series.
7. **Paper trade.** ONNX-exported policy on OANDA Practice 2–4 weeks. Live capital only after fill parity checks out.

## Mode priority
Intraday → Swing → Scalping last. Scalping has thinnest edge, worst spread sensitivity, fastest RL overfit.

## Features (stationary only — never raw price)
Log returns · ATR(14)/price · (Close−EMA50)/ATR · (Close−EMA200)/ATR · RSI centered · spread/ATR · sin/cos session time. Portfolio state: position, unrealized PnL (ATR multiples), bars held.

## Reward
`Reward = Δlog(Equity) − λ1·TxCost − λ2·max(0, Drawdown − 2%)²`
Penalize costs + drawdown, not raw profit — otherwise agent overtrades and blows up.

## Starter script fixes (`train_rl_trader.py`)
- [ ] **Double-counted cost:** subtracted from equity AND reward → agent learns trading costs 2× reality, sits flat. Keep one.
- [ ] **Random-walk training data** has no pattern by construction → smoke test only. Replace with Dukascopy/OANDA data (step 1).
- [ ] **No train/test split / fixed start** → memorized path. Randomize episode starts; walk-forward holdout.
- [ ] **Entry price resets on position flip** → unrealized PnL observation lies. Track per-position entry correctly.
- [ ] **MlpPolicy on flattened 64×6 window** has no time sense → custom GRU/1D-CNN feature extractor.

## Cerebro budget (16 GB DDR4 / RX 9060 XT 16 GB VRAM)
- Bottleneck = system RAM, not GPU. RL nets <1.5 GB VRAM.
- Windows ~4.5 GB · Postgres/OMS ~1.5 GB · training ~4 GB (max 4 SubprocVecEnv workers, float32, memory-mapped arrays) · keep ~6 GB headroom.
- **Pause LM Studio during training** — big MoE models + training = pagefile thrashing. (Same RAM ceiling causes tiny AUTO context in Bionic.)
- PyTorch on Windows: torch-directml, or CPU for small batches (env stepping is CPU-bound anyway).
- Live inference: ONNX Runtime, <1–2 ms/bar, no PyTorch overhead.

## Separate lanes
ForexGoldBot = long-term build. Robinhood restart ($250, options scaling 5–10 contracts, dividend holds F/KO) = nearer-term. Don't starve either.

## Not now
Blood language (pre-alpha, unaudited crypto) — watch only, never for trading engine. Python stays.

---

<!-- ===== OPTIONS-RL-ADDENDUM.md ===== -->

# Options RL Addendum (shared by Danavan 2026-12-26)

## Verified against his actual setup
- Robinhood MCP connector Muse uses already exposes: get_option_chains,
  get_option_instruments, get_option_historicals, get_option_positions,
  review_option_order, cancel_option_order. So chain discovery + Greeks
  quotes + single-leg order flow are real in his connected account.
- Single-leg only for agents fits Danavan's own style anyway: 5-10 contracts,
  ~$250-300 total, >=28-30% est. chance of profit, small max loss.
  Long calls/puts cap max loss at premium paid. Spreads were never his plan.
- Keep lanes separate: Robinhood options lane != ForexGoldBot OANDA lane !=
  dividend holds (F, KO). Bot paper-trades first, always.

## Design that is right
- Policy action (Flat / Buy Call / Buy Put) + deterministic contract selector
  outside the neural net. Never let RL pick from 500 raw contracts.
- Observation adds IV rank, DTE, bid-ask spread % to stationary features.
- Selector profile example: 0.40-0.50 delta, spread <5% of mid;
  14-30 DTE swing fits his budget/odds better than 0DTE.
- Reward subtracts full spread slippage on entry AND exit.
- Data: Alpaca historical options bars (free tier, liquid names) +
  Black-Scholes reconstruction from underlying bars as filler;
  validate on real OPRA chains. Dukascopy for forex.
- Ingestion: Polars + Hive-partitioned Parquet (symbol/year/month),
  Float32, scan_parquet lazy reads. Right call for 16 GB RAM.

## Watch-outs / fixes before building
1. 0DTE SPY/QQQ vs his rules: 0DTE premium decays in hours; 5-10 contracts
   under $250 at >=28% odds is hard there. Start 14-30 DTE swing on liquid
   names (his NIO/Ford watchlist style), intraday later if ever.
2. PDT: he was hit before. Cash account avoids PDT but settlement locks
   funds; margin needs $25k. Bot must respect account type - check first.
3. Alpaca free options data is delayed/limited vs OPRA real-time;
   fine for training, not for live signals. Live quotes via Robinhood MCP.
4. Ingestion script issues to fix when saving as ingest_parquet_lake.py:
   - DATA_LAKE_ROOT default E:/ - he has no E: data drive confirmed;
     point at I: (Games-1TB) or D:, NOT C: (9.12 GB free 2026-12-26).
   - pl.from_pandas defeats "zero-pandas" claim; acceptable, just know
     pandas is in the loop and RAM spikes on big pulls - chunk by month.
   - Dukascopy tick pulls for a full week EURUSD are huge; start with
     hourly candles, ticks only for final validation.
   - write_parquet partition overwrite_or_ignore can silently duplicate
     rows on re-runs; dedupe on (symbol, timestamp) before writing.
   - .env holds Alpaca keys - keep out of GitHub repo, .gitignore it.
5. Greeks in observation: use Robinhood live Greeks for execution;
   training Greeks from Black-Scholes are approximations - label them so.

## Build order (unchanged principle: data first, RL fifth)
1. Alpaca free account + keys in .env (never in chat/repo).
2. Ingest 1 month SPY/QQQ stocks + a few option contracts; verify Parquet.
3. Contract selector as plain Python rules; test against Robinhood chains
   read-only (review_option_order, no placement).
4. OptionsTradingEnv with spread slippage + theta decay in reward.
5. Paper trade (Alpaca paper / Robinhood review-only) 2-4 weeks.
6. Only then consider live single-leg, within his $250 / 5-10 contract rules,
   each order confirmed by Danavan.

---

## Script: `ingest_parquet_lake.py`

```python
"""Multi-asset ingestion: Alpaca stocks/options + Dukascopy forex -> Parquet lake.

Fixed version of the script Danavan shared 2026-12-26:
- Data root defaults to I:/TradingData (NOT C:, which had 9.12 GB free;
  override with DATA_LAKE_ROOT in .env).
- Dedupes on (symbol, timestamp) before writing so re-runs don't duplicate.
- Dukascopy defaults to hourly candles; tick pulls are opt-in (huge).
- Chunk pulls by month to protect 16 GB RAM (pandas is in the loop via
  alpaca-py's .df, so keep slices small).

Setup:
    pip install polars alpaca-py dukascopy-python python-dotenv pyarrow
    .env next to this script (never commit it):
        ALPACA_API_KEY=...
        ALPACA_SECRET_KEY=...
        DATA_LAKE_ROOT=I:/TradingData/parquet_catalog
"""

import os
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

load_dotenv()

ALPACA_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY", "")
LAKE_ROOT = Path(os.getenv("DATA_LAKE_ROOT", "I:/TradingData/parquet_catalog"))


def write_partitioned_parquet(df: pl.DataFrame, asset_class: str) -> None:
    """Dedupe, add year/month, write Hive-partitioned ZSTD Parquet."""
    if df.is_empty():
        print(f"[SKIP] Empty DataFrame for {asset_class}")
        return

    df = (
        df.unique(subset=["symbol", "timestamp"], keep="last")
        .sort(["symbol", "timestamp"])
        .with_columns(
            [
                pl.col("timestamp").dt.year().cast(pl.Int16).alias("year"),
                pl.col("timestamp").dt.month().cast(pl.Int8).alias("month"),
            ]
        )
    )

    target_dir = LAKE_ROOT / asset_class
    target_dir.mkdir(parents=True, exist_ok=True)

    df.write_parquet(
        target_dir,
        compression="zstd",
        compression_level=3,
        use_pyarrow=True,
        pyarrow_options={
            "partition_cols": ["symbol", "year", "month"],
            "existing_data_behavior": "overwrite_or_ignore",
        },
    )
    print(f"[OK] Wrote {df.height:,} rows to {target_dir}")


def ingest_alpaca_stocks(symbols: list[str], start: datetime, end: datetime) -> None:
    """1-minute U.S. stock bars from Alpaca -> stocks_1m partitions."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
    req = StockBarsRequest(
        symbol_or_symbols=symbols, timeframe=TimeFrame.Minute, start=start, end=end
    )
    bars_df = client.get_stock_bars(req).df.reset_index()

    pl_df = (
        pl.from_pandas(bars_df)
        .select(
            [
                pl.col("symbol").cast(pl.Utf8),
                pl.col("timestamp").dt.replace_time_zone("UTC"),
                pl.col("open").cast(pl.Float32),
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
                pl.col("vwap").cast(pl.Float32),
            ]
        )
        .sort(["symbol", "timestamp"])
    )
    write_partitioned_parquet(pl_df, asset_class="stocks_1m")


def ingest_alpaca_options(
    contract_symbols: list[str], start: datetime, end: datetime
) -> None:
    """1-minute historical options bars (OPRA) from Alpaca -> options_1m.

    Contract symbols are OCC format: SYMBOL + YYMMDD + C/P + 8-digit strike,
    e.g. SPY260109C00600000.
    """
    from alpaca.data.historical import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = OptionHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
    req = OptionBarsRequest(
        symbol_or_symbols=contract_symbols,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
    )
    bars_df = client.get_option_bars(req).df.reset_index()

    pl_df = (
        pl.from_pandas(bars_df)
        .select(
            [
                pl.col("symbol").cast(pl.Utf8),
                pl.col("timestamp").dt.replace_time_zone("UTC"),
                pl.col("open").cast(pl.Float32),
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
                pl.col("trade_count").cast(pl.UInt32),
            ]
        )
        .sort(["symbol", "timestamp"])
    )
    write_partitioned_parquet(pl_df, asset_class="options_1m")


def ingest_dukascopy_candles(
    instrument: str, clean_symbol: str, start: datetime, end: datetime
) -> None:
    """Dukascopy hourly bid/ask candles -> forex_1h. Free, no API key.

    Start with candles; tick history for even one week is enormous.
    Switch to ticks only for final validation of a trained policy.
    """
    import dukascopy_python as duka

    raw = duka.fetch(
        instrument=instrument,
        interval=duka.INTERVAL_HOUR_1,
        offer_side=duka.OFFER_SIDE_BID,
        start=start,
        end=end,
    )
    pl_df = pl.from_pandas(raw.reset_index())
    if "timestamp" not in pl_df.columns:
        pl_df = pl_df.rename({pl_df.columns[0]: "timestamp"})

    pl_df = (
        pl_df.select(
            [
                pl.lit(clean_symbol).alias("symbol"),
                pl.col("timestamp").dt.replace_time_zone("UTC"),
                pl.col("open").cast(pl.Float32),
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
            ]
        )
        .sort("timestamp")
    )
    write_partitioned_parquet(pl_df, asset_class="forex_1h")


def query_example() -> None:
    """Lazy scan: only reads matching partitions/columns from disk."""
    lazy = (
        pl.scan_parquet(str(LAKE_ROOT / "forex_1h/**/*.parquet"))
        .filter(
            (pl.col("symbol") == "EURUSD")
            & (pl.col("year") == 2026)
            & (pl.col("month") == 1)
        )
        .select(["timestamp", "close"])
    )
    print(lazy.collect().head())


if __name__ == "__main__":
    # Small first pull: one week. Widen month by month once verified.
    start_dt = datetime(2026, 1, 2, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 9, tzinfo=timezone.utc)

    if ALPACA_KEY and ALPACA_SECRET:
        ingest_alpaca_stocks(["SPY", "QQQ", "NVDA"], start=start_dt, end=end_dt)
        ingest_alpaca_options(["SPY260109C00600000"], start=start_dt, end=end_dt)
    else:
        print("[INFO] Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env first.")

    from dukascopy_python.instruments import INSTRUMENT_FX_MAJORS_EUR_USD

    ingest_dukascopy_candles(
        instrument=INSTRUMENT_FX_MAJORS_EUR_USD,
        clean_symbol="EURUSD",
        start=start_dt,
        end=end_dt,
    )
```

---

## Script: `risk_guard.py`

```python
"""Deterministic pre-trade risk guard + idempotent order ledger.

Sits between ONNX/RL policy inference and broker adapters
(Robinhood Trading MCP, OANDA REST v20). Enforces:
- daily drawdown lockout (default -2.5% of start-of-day equity)
- asset-specific bid-ask spread limits
- single-trade notional cap (default 15% of equity)
- per-symbol entry cooldown
- SQLite-backed idempotency: AUTHORIZED is journaled BEFORE the
  network call, so retries/restarts never double-fire an order.

Saved 2026-12-26 from material Danavan shared, with fixes:
- broken indentation in execute_guarded repaired
- ledger defaults to I:/TradingData (E: unconfirmed, C: nearly full)
- cooldown_seconds is now actually enforced (was defined, never used)
- journal insert uses INSERT OR IGNORE + rowcount check so two
  concurrent identical intents cannot both pass
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class OrderIntent:
    """Normalized order intent from RL/ONNX policy + contract selector."""

    broker: str  # "robinhood_mcp" | "oanda_v20"
    account_id: str  # e.g. "RH_AGENTIC" or "OANDA_SCALP_SUB"
    asset_class: str  # "option" | "stock" | "crypto" | "forex"
    symbol: str  # e.g. "SPY260109C00600000" or "EUR_USD"
    side: str  # "BUY" | "SELL"
    quantity: Decimal  # contracts, shares, or exact OANDA units
    bid: Decimal
    ask: Decimal
    bar_timestamp_utc: str  # ISO-8601 bar/tick timestamp (idempotency)
    strategy_tag: str = "ppo_v1"  # "scalp" | "intraday" | "swing"


@dataclass
class RiskConfig:
    """Hard deterministic limits enforced before any broker network I/O."""

    max_daily_loss_pct: Decimal = Decimal("0.025")  # 2.5% daily kill-switch
    max_position_notional_pct: Decimal = Decimal("0.15")  # 15% equity/trade
    max_option_spread_pct: Decimal = Decimal("0.05")  # (ask-bid)/mid > 5%
    max_stock_spread_pct: Decimal = Decimal("0.003")  # > 0.30%
    max_crypto_spread_pct: Decimal = Decimal("0.005")  # > 0.50%
    max_forex_spread_pips: Decimal = Decimal("1.8")  # > 1.8 pips
    cooldown_seconds: int = 15  # min seconds between entries per symbol


class PreTradeRiskGuard:
    """Deterministic pre-trade firewall and idempotent order ledger."""

    def __init__(
        self,
        db_path: str = "I:/TradingData/risk_ledger.db",
        config: Optional[RiskConfig] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = config or RiskConfig()
        self._manual_kill_switch = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_equity_anchors (
                    trading_date TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    start_equity TEXT NOT NULL,
                    locked_out INTEGER NOT NULL DEFAULT 0,
                    lockout_reason TEXT,
                    PRIMARY KEY (trading_date, account_id)
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS order_journal (
                    client_order_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    broker TEXT NOT NULL,
                    account_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity TEXT NOT NULL,
                    status TEXT NOT NULL,
                    broker_order_id TEXT,
                    rejection_reason TEXT,
                    payload_json TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def build_idempotency_key(intent: OrderIntent) -> str:
        canonical = (
            f"{intent.broker}|{intent.account_id}|{intent.symbol}|"
            f"{intent.side}|{intent.quantity}|{intent.bar_timestamp_utc}|"
            f"{intent.strategy_tag}"
        )
        return "rl_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]

    def trigger_kill_switch(self, reason: str = "Manual operator halt") -> None:
        self._manual_kill_switch = True
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            conn.execute(
                "UPDATE daily_equity_anchors SET locked_out = 1, "
                "lockout_reason = ? WHERE trading_date = ?;",
                (reason, today),
            )

    def check_daily_loss(
        self, account_id: str, current_equity: Decimal
    ) -> tuple[bool, str]:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                "SELECT start_equity, locked_out, lockout_reason "
                "FROM daily_equity_anchors "
                "WHERE trading_date = ? AND account_id = ?;",
                (today, account_id),
            ).fetchone()

            if row is None:
                conn.execute(
                    "INSERT INTO daily_equity_anchors "
                    "(trading_date, account_id, start_equity) VALUES (?, ?, ?);",
                    (today, account_id, str(current_equity)),
                )
                return True, "OK"

            start_equity = Decimal(row[0])
            if bool(row[1]):
                return False, f"ACCOUNT_LOCKED: {row[2]}"

            if start_equity > 0:
                drawdown_pct = (start_equity - current_equity) / start_equity
                if drawdown_pct >= self.cfg.max_daily_loss_pct:
                    reason = (
                        f"DailyMaxLoss tripped "
                        f"({drawdown_pct:.2%} >= {self.cfg.max_daily_loss_pct:.2%})"
                    )
                    conn.execute(
                        "UPDATE daily_equity_anchors SET locked_out = 1, "
                        "lockout_reason = ? "
                        "WHERE trading_date = ? AND account_id = ?;",
                        (reason, today, account_id),
                    )
                    return False, reason

        return True, "OK"

    def check_spread_and_size(
        self, intent: OrderIntent, current_equity: Decimal
    ) -> tuple[bool, str]:
        if intent.bid <= 0 or intent.ask <= 0 or intent.ask < intent.bid:
            return False, f"INVALID_QUOTE: bid={intent.bid}, ask={intent.ask}"

        mid = (intent.bid + intent.ask) * Decimal("0.5")
        spread = intent.ask - intent.bid
        spread_pct = spread / mid

        if intent.asset_class == "option":
            if spread_pct > self.cfg.max_option_spread_pct:
                return False, (
                    f"OPTION_SPREAD_TOO_WIDE: {spread_pct:.2%} > "
                    f"{self.cfg.max_option_spread_pct:.2%}"
                )
            notional = intent.ask * intent.quantity * Decimal("100")
        elif intent.asset_class == "stock":
            if spread_pct > self.cfg.max_stock_spread_pct:
                return False, (
                    f"STOCK_SPREAD_TOO_WIDE: {spread_pct:.3%} > "
                    f"{self.cfg.max_stock_spread_pct:.3%}"
                )
            notional = intent.ask * intent.quantity
        elif intent.asset_class == "crypto":
            if spread_pct > self.cfg.max_crypto_spread_pct:
                return False, (
                    f"CRYPTO_SPREAD_TOO_WIDE: {spread_pct:.3%} > "
                    f"{self.cfg.max_crypto_spread_pct:.3%}"
                )
            notional = intent.ask * intent.quantity
        elif intent.asset_class == "forex":
            pip_size = Decimal("0.01") if "JPY" in intent.symbol else Decimal("0.0001")
            spread_pips = spread / pip_size
            if spread_pips > self.cfg.max_forex_spread_pips:
                return False, (
                    f"FOREX_SPREAD_TOO_WIDE: {spread_pips:.2f} pips > "
                    f"{self.cfg.max_forex_spread_pips} pips"
                )
            notional = intent.quantity / Decimal("50")  # ~US 50:1 margin
        else:
            return False, f"UNSUPPORTED_ASSET_CLASS: {intent.asset_class}"

        max_notional = current_equity * self.cfg.max_position_notional_pct
        if notional > max_notional:
            return False, (
                f"POSITION_SIZE_EXCEEDED: notional={notional:.2f} > "
                f"cap={max_notional:.2f}"
            )

        return True, "OK"

    def check_cooldown(self, intent: OrderIntent) -> tuple[bool, str]:
        """Block entries on the same symbol inside the cooldown window."""
        if self.cfg.cooldown_seconds <= 0:
            return True, "OK"
        with self._connect() as conn:
            row = conn.execute(
                "SELECT MAX(created_at_utc) FROM order_journal "
                "WHERE account_id = ? AND symbol = ? "
                "AND status IN ('AUTHORIZED', 'SUBMITTED', 'FILLED');",
                (intent.account_id, intent.symbol),
            ).fetchone()
        if row and row[0]:
            last = datetime.fromisoformat(row[0])
            elapsed = (datetime.now(timezone.utc) - last).total_seconds()
            if elapsed < self.cfg.cooldown_seconds:
                return False, (
                    f"COOLDOWN_ACTIVE: {intent.symbol} entered "
                    f"{elapsed:.0f}s ago < {self.cfg.cooldown_seconds}s"
                )
        return True, "OK"

    def execute_guarded(
        self,
        intent: OrderIntent,
        current_equity: Decimal,
        dispatch_fn: Callable[[OrderIntent, str], dict[str, Any]],
    ) -> dict[str, Any]:
        if self._manual_kill_switch:
            return {"accepted": False, "reason": "GLOBAL_KILL_SWITCH_ACTIVE"}

        client_order_id = self.build_idempotency_key(intent)
        now_iso = datetime.now(timezone.utc).isoformat()

        # 1. Idempotency: reject duplicate client_order_id immediately
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT status, broker_order_id FROM order_journal "
                "WHERE client_order_id = ?;",
                (client_order_id,),
            ).fetchone()
            if existing is not None:
                return {
                    "accepted": False,
                    "reason": f"DUPLICATE_ORDER_BLOCKED (status={existing[0]})",
                    "client_order_id": client_order_id,
                    "broker_order_id": existing[1],
                }

        # 2. Daily drawdown circuit breaker
        ok_dd, reason_dd = self.check_daily_loss(intent.account_id, current_equity)
        if not ok_dd:
            self._record_journal(
                client_order_id, now_iso, intent, "REJECTED", None, reason_dd
            )
            return {
                "accepted": False,
                "reason": reason_dd,
                "client_order_id": client_order_id,
            }

        # 3. Spread & notional sizing filter
        ok_liq, reason_liq = self.check_spread_and_size(intent, current_equity)
        if not ok_liq:
            self._record_journal(
                client_order_id, now_iso, intent, "REJECTED", None, reason_liq
            )
            return {
                "accepted": False,
                "reason": reason_liq,
                "client_order_id": client_order_id,
            }

        # 4. Cooldown
        ok_cd, reason_cd = self.check_cooldown(intent)
        if not ok_cd:
            self._record_journal(
                client_order_id, now_iso, intent, "REJECTED", None, reason_cd
            )
            return {
                "accepted": False,
                "reason": reason_cd,
                "client_order_id": client_order_id,
            }

        # 5. Journal AUTHORIZED BEFORE network call (at-most-once).
        #    INSERT OR IGNORE + rowcount closes the concurrent race.
        inserted = self._record_journal(
            client_order_id, now_iso, intent, "AUTHORIZED", None, None
        )
        if not inserted:
            return {
                "accepted": False,
                "reason": "DUPLICATE_ORDER_BLOCKED (concurrent)",
                "client_order_id": client_order_id,
            }

        # 6. Dispatch to broker adapter
        try:
            broker_resp = dispatch_fn(intent, client_order_id)
            broker_id = str(broker_resp.get("id", ""))
            self._update_journal_status(client_order_id, "SUBMITTED", broker_id, None)
            return {
                "accepted": True,
                "client_order_id": client_order_id,
                "broker_order_id": broker_id,
                "response": broker_resp,
            }
        except Exception as exc:
            self._update_journal_status(client_order_id, "FAILED", None, str(exc))
            return {
                "accepted": False,
                "reason": f"BROKER_DISPATCH_ERROR: {exc}",
                "client_order_id": client_order_id,
            }

    def _record_journal(
        self,
        client_order_id: str,
        created_at_utc: str,
        intent: OrderIntent,
        status: str,
        broker_order_id: Optional[str],
        rejection_reason: Optional[str],
    ) -> bool:
        payload = json.dumps(
            {
                "broker": intent.broker,
                "account_id": intent.account_id,
                "asset_class": intent.asset_class,
                "symbol": intent.symbol,
                "side": intent.side,
                "quantity": str(intent.quantity),
                "bid": str(intent.bid),
                "ask": str(intent.ask),
                "bar_timestamp_utc": intent.bar_timestamp_utc,
                "strategy_tag": intent.strategy_tag,
            }
        )
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO order_journal (
                    client_order_id, created_at_utc, broker, account_id,
                    symbol, side, quantity, status, broker_order_id,
                    rejection_reason, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    client_order_id,
                    created_at_utc,
                    intent.broker,
                    intent.account_id,
                    intent.symbol,
                    intent.side,
                    str(intent.quantity),
                    status,
                    broker_order_id,
                    rejection_reason,
                    payload,
                ),
            )
            return cur.rowcount == 1

    def _update_journal_status(
        self,
        client_order_id: str,
        status: str,
        broker_order_id: Optional[str],
        rejection_reason: Optional[str],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE order_journal SET status = ?, broker_order_id = ?, "
                "rejection_reason = ? WHERE client_order_id = ?;",
                (status, broker_order_id, rejection_reason, client_order_id),
            )
```

---

## Script: `train_rl_trader.py`

```python
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv


def build_stationary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Converts raw OHLCV data into stationary, normalized features."""
    out = pd.DataFrame(index=df.index)
    close = df["close"]
    out["log_ret"] = np.log(close / close.shift(1)).fillna(0.0)
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - close.shift(1)).abs()
    low_close = (df["low"] - close.shift(1)).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().bfill()
    out["atr_norm"] = (atr / close).fillna(0.0)
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()
    out["dist_ema50_atr"] = ((close - ema50) / (atr + 1e-8)).clip(-10, 10)
    out["dist_ema200_atr"] = ((close - ema200) / (atr + 1e-8)).clip(-10, 10)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    out["rsi_norm"] = ((rsi - 50.0) / 100.0).fillna(0.0)
    spread = df["spread"] if "spread" in df.columns else close * 0.00012
    out["spread_atr_ratio"] = (spread / (atr + 1e-8)).clip(0, 2)
    return out.astype(np.float32)


class ForexTradingEnv(gym.Env):
    """Actions: 0 = Flat, 1 = Long (+1.0), 2 = Short (-1.0)"""
    metadata = {"render_modes": ["human"]}

    def __init__(self, df, window_size=64, initial_balance=10_000.0,
                 commission_per_turn=0.00005, lambda_cost=1.0,
                 lambda_dd=15.0, dd_threshold=0.02):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.features = build_stationary_features(self.df).values
        self.prices = self.df["close"].values.astype(np.float64)
        self.spreads = (self.df["spread"].values.astype(np.float64)
                        if "spread" in self.df.columns else self.prices * 0.00012)
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.commission = commission_per_turn
        self.lambda_cost = lambda_cost
        self.lambda_dd = lambda_dd
        self.dd_threshold = dd_threshold
        self.action_space = spaces.Discrete(3)
        n_feats = self.features.shape[1]
        obs_dim = (self.window_size * n_feats) + 3
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(obs_dim,), dtype=np.float32)

    def _get_obs(self):
        market_window = self.features[
            self.current_step - self.window_size:self.current_step].flatten()
        unrealized = 0.0
        if self.position != 0:
            unrealized = (self.position *
                          (self.prices[self.current_step] - self.entry_price)
                          / self.entry_price)
        portfolio_state = np.array([float(self.position),
                                    float(unrealized * 100.0),
                                    min(self.bars_held / 100.0, 1.0)],
                                   dtype=np.float32)
        return np.concatenate([market_window, portfolio_state])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = self.window_size
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0
        self.entry_price = 0.0
        self.bars_held = 0
        return self._get_obs(), {}

    def step(self, action):
        target_pos = {0: 0, 1: 1, 2: -1}[int(action)]
        prev_equity = self.equity
        price_now = self.prices[self.current_step]
        price_next = self.prices[self.current_step + 1]
        spread_now = self.spreads[self.current_step]
        pos_delta = abs(target_pos - self.position)
        tx_cost_pct = 0.0
        if pos_delta > 0:
            half_spread_pct = (spread_now * 0.5) / price_now
            tx_cost_pct = pos_delta * (half_spread_pct + self.commission)
            self.entry_price = price_now
            self.bars_held = 0
        elif target_pos != 0:
            self.bars_held += 1
        self.position = target_pos
        bar_return = (price_next - price_now) / price_now
        net_step_return = (self.position * bar_return) - tx_cost_pct
        self.equity = max(self.equity * (1.0 + net_step_return), 1e-6)
        self.peak_equity = max(self.peak_equity, self.equity)
        log_ret = np.log(self.equity / prev_equity)
        drawdown = (self.peak_equity - self.equity) / self.peak_equity
        dd_penalty = self.lambda_dd * (max(0.0, drawdown - self.dd_threshold) ** 2)
        reward = float(log_ret - (self.lambda_cost * tx_cost_pct) - dd_penalty)
        self.current_step += 1
        terminated = self.current_step >= len(self.prices) - 2 or self.equity < (
            self.initial_balance * 0.5)
        return self._get_obs(), reward, terminated, False, {
            "equity": self.equity, "drawdown": drawdown}


if __name__ == "__main__":
    np.random.seed(42)
    n_bars = 10_000
    returns = np.random.normal(0, 0.0008, size=n_bars)
    close = 1.1000 * np.exp(np.cumsum(returns))
    df_sample = pd.DataFrame({
        "open": close,
        "high": close * (1 + np.abs(np.random.normal(0, 0.0004, n_bars))),
        "low": close * (1 - np.abs(np.random.normal(0, 0.0004, n_bars))),
        "close": close,
        "spread": np.full(n_bars, 0.00010),
    })
    env = DummyVecEnv([lambda: ForexTradingEnv(df_sample)])
    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048,
                batch_size=256, gamma=0.99, ent_coef=0.01, verbose=1)
    model.learn(total_timesteps=50_000)
    model.save("ppo_forex_agent")
    print("Training complete. Saved model to ppo_forex_agent.zip")
```

---

## Script: `train_options_rl.py`

```python
"""Options RL training: PPO over single-leg 0.40-0.50 delta calls/puts.

Reads the options_enriched_1m Hive-partitioned Parquet lake, pre-selects
the best liquid call/put per minute bar (deterministic selector outside
the neural net), and trains Stable-Baselines3 PPO with spread slippage
and drawdown penalties. Actions: 0=Flat, 1=Buy Call, 2=Buy Put.

Saved 2026-12-26 from material Danavan shared, with fixes:
- broken indentation in _open_position/step/__main__ repaired
- lake root E:/ -> I:/TradingData (E: unconfirmed, C: nearly full)
- model checkpoint saved under I:/TradingData/models/checkpoints

DEPENDENCY NOT YET BUILT: enrich_options_greeks.py must first produce
options_enriched_1m with columns [underlying, symbol, timestamp, close,
volume, underlying_close, tte_years, opt_type, iv, delta, gamma, theta,
vega]. Alpaca bars alone do not include Greeks/IV/underlying_close.

Known limitations to fix before trusting results:
- contract_lookup dict holds every (timestamp, symbol) row in RAM;
  fine for one month, grows fast beyond that.
- C_price/P_price forward_fill can carry stale prices across gaps.
- MlpPolicy on a flattened 64-bar window has no time-order sense;
  GRU/1D-CNN extractor is the planned upgrade (see BOT-PLAN.md).
- No train/test split here; walk-forward harness is the next piece.

Install: pip install gymnasium stable-baselines3 polars numpy torch
"""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import polars as pl
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

LAKE_ROOT = Path("I:/TradingData/parquet_catalog")


def prepare_options_rl_dataset(
    underlying: str,
    year: int,
    month: int,
    delta_min: float = 0.40,
    delta_max: float = 0.50,
    min_dte: float = 0.5,  # avoid final-hours pin risk
    max_dte: float = 30.0,  # 1-3 DTE intraday .. 14-30 DTE swing
) -> dict:
    glob_path = str(LAKE_ROOT / "options_enriched_1m" / "**" / "*.parquet")

    lf = (
        pl.scan_parquet(glob_path)
        .filter(
            (pl.col("underlying") == underlying)
            & (pl.col("year") == year)
            & (pl.col("month") == month)
            & (pl.col("close") > 0.05)
            & (pl.col("volume") > 0)
        )
        .with_columns(
            [
                (pl.col("tte_years") * 365.0).alias("dte"),
                pl.col("delta").abs().alias("abs_delta"),
            ]
        )
        .filter(
            (pl.col("abs_delta").is_between(delta_min, delta_max))
            & (pl.col("dte").is_between(min_dte, max_dte))
        )
    )

    df = lf.collect()
    if df.is_empty():
        raise ValueError(
            f"No contracts matched Delta [{delta_min}, {delta_max}] "
            f"for {underlying} {year}-{month:02d}."
        )

    timeline = (
        df.group_by("timestamp")
        .agg(
            [
                pl.col("underlying_close").first().alias("u_close"),
                pl.col("iv").mean().alias("mean_iv"),
            ]
        )
        .sort("timestamp")
    )

    timeline = timeline.with_columns(
        [
            (pl.col("u_close") / pl.col("u_close").shift(1))
            .log()
            .fill_null(0.0)
            .alias("u_log_ret"),
            pl.col("u_close").ewm_mean(span=50).alias("ema50"),
            pl.col("u_close").ewm_mean(span=200).alias("ema200"),
            pl.col("u_close")
            .pct_change()
            .abs()
            .rolling_mean(14)
            .fill_null(0.001)
            .alias("realized_vol"),
            (
                (pl.col("mean_iv") - pl.col("mean_iv").rolling_mean(60))
                / (pl.col("mean_iv").rolling_std(60) + 1e-6)
            )
            .fill_null(0.0)
            .clip(-5.0, 5.0)
            .alias("iv_zscore"),
        ]
    ).with_columns(
        [
            (
                (pl.col("u_close") - pl.col("ema50"))
                / (pl.col("u_close") * pl.col("realized_vol") + 1e-6)
            )
            .clip(-10.0, 10.0)
            .alias("dist_ema50"),
            (
                (pl.col("u_close") - pl.col("ema200"))
                / (pl.col("u_close") * pl.col("realized_vol") + 1e-6)
            )
            .clip(-10.0, 10.0)
            .alias("dist_ema200"),
        ]
    )

    def pick_best_side(opt_type: str) -> pl.DataFrame:
        return (
            df.filter(pl.col("opt_type") == opt_type)
            .with_columns((pl.col("abs_delta") - 0.45).abs().alias("delta_err"))
            .sort(
                ["timestamp", "volume", "delta_err"],
                descending=[False, True, False],
            )
            .unique(subset=["timestamp"], keep="first")
            .select(
                [
                    pl.col("timestamp"),
                    pl.col("symbol").alias(f"{opt_type}_symbol"),
                    pl.col("close").alias(f"{opt_type}_price"),
                    pl.col("delta").alias(f"{opt_type}_delta"),
                    pl.col("theta").alias(f"{opt_type}_theta"),
                    pl.col("iv").alias(f"{opt_type}_iv"),
                    pl.col("dte").alias(f"{opt_type}_dte"),
                ]
            )
        )

    calls = pick_best_side("C")
    puts = pick_best_side("P")

    aligned = (
        timeline.join(calls, on="timestamp", how="left")
        .join(puts, on="timestamp", how="left")
        .sort("timestamp")
        .with_columns(
            [
                pl.col("C_price").forward_fill(),
                pl.col("P_price").forward_fill(),
                pl.col("C_delta").fill_null(0.45),
                pl.col("P_delta").fill_null(-0.45),
                pl.col("C_theta").fill_null(-0.05),
                pl.col("P_theta").fill_null(-0.05),
                pl.col("C_iv").forward_fill().fill_null(0.20),
                pl.col("P_iv").forward_fill().fill_null(0.20),
                pl.col("C_dte").forward_fill().fill_null(7.0),
                pl.col("P_dte").forward_fill().fill_null(7.0),
            ]
        )
        .drop_nulls(subset=["C_price", "P_price"])
    )

    contract_prices = {
        (row[0], row[1]): float(row[2])
        for row in df.select(["timestamp", "symbol", "close"]).iter_rows()
    }

    feature_cols = [
        "u_log_ret",
        "dist_ema50",
        "dist_ema200",
        "realized_vol",
        "iv_zscore",
        "C_delta",
        "P_delta",
        "C_theta",
        "P_theta",
    ]

    return {
        "timestamps": aligned["timestamp"].to_list(),
        "features": aligned.select(feature_cols).to_numpy().astype(np.float32),
        "c_symbols": aligned["C_symbol"].fill_null("").to_list(),
        "p_symbols": aligned["P_symbol"].fill_null("").to_list(),
        "c_prices": aligned["C_price"].to_numpy().astype(np.float32),
        "p_prices": aligned["P_price"].to_numpy().astype(np.float32),
        "contract_lookup": contract_prices,
    }


class OptionsTradingEnv(gym.Env):
    """Single-leg options RL env. 0=Flat, 1=Buy Call, 2=Buy Put."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        dataset: dict,
        window_size: int = 64,
        initial_balance: float = 10_000.0,
        half_spread_slippage_pct: float = 0.015,  # 3% full spread
        contract_fee: float = 0.04,
        max_allocation_pct: float = 0.15,
        lambda_dd: float = 15.0,
        dd_threshold: float = 0.025,
    ):
        super().__init__()
        self.timestamps = dataset["timestamps"]
        self.features = dataset["features"]
        self.c_symbols = dataset["c_symbols"]
        self.p_symbols = dataset["p_symbols"]
        self.c_prices = dataset["c_prices"]
        self.p_prices = dataset["p_prices"]
        self.contract_lookup = dataset["contract_lookup"]

        self.window_size = window_size
        self.initial_balance = initial_balance
        self.slippage_pct = half_spread_slippage_pct
        self.contract_fee = contract_fee
        self.max_alloc = max_allocation_pct
        self.lambda_dd = lambda_dd
        self.dd_threshold = dd_threshold

        self.action_space = spaces.Discrete(3)
        n_feats = self.features.shape[1]
        obs_dim = (self.window_size * n_feats) + 3
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

    def _mark_active_contract(self, step_idx: int) -> float:
        if self.active_symbol is None:
            return 0.0
        ts = self.timestamps[step_idx]
        px = self.contract_lookup.get((ts, self.active_symbol))
        if px is not None and px > 0.0:
            self.last_contract_price = px
        return self.last_contract_price

    def _get_obs(self) -> np.ndarray:
        window = self.features[
            self.current_step - self.window_size : self.current_step
        ].flatten()
        unrealized_pct = 0.0
        if self.pos_side != 0 and self.entry_price > 0:
            curr_px = self._mark_active_contract(self.current_step)
            unrealized_pct = (curr_px - self.entry_price) / self.entry_price
        state = np.array(
            [
                float(self.pos_side),
                float(np.clip(unrealized_pct, -1.0, 5.0)),
                min(self.bars_held / 120.0, 1.0),
            ],
            dtype=np.float32,
        )
        return np.concatenate([window, state])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = self.window_size
        self.cash = self.initial_balance
        self.equity = self.initial_balance
        self.peak_equity = self.initial_balance
        self.pos_side = 0
        self.active_symbol = None
        self.contracts = 0
        self.entry_price = 0.0
        self.last_contract_price = 0.0
        self.bars_held = 0
        return self._get_obs(), {}

    def _close_position(self, step_idx: int) -> None:
        if self.pos_side == 0 or self.contracts == 0:
            return
        mid_px = self._mark_active_contract(step_idx)
        fill_px = max(mid_px * (1.0 - self.slippage_pct), 0.01)
        proceeds = (fill_px * 100.0 * self.contracts) - (
            self.contract_fee * self.contracts
        )
        self.cash += max(proceeds, 0.0)
        self.pos_side = 0
        self.active_symbol = None
        self.contracts = 0
        self.entry_price = 0.0
        self.last_contract_price = 0.0
        self.bars_held = 0

    def _open_position(self, side: int, step_idx: int) -> None:
        symbol = self.c_symbols[step_idx] if side == 1 else self.p_symbols[step_idx]
        mid_px = float(
            self.c_prices[step_idx] if side == 1 else self.p_prices[step_idx]
        )
        if not symbol or mid_px <= 0.05:
            return
        fill_px = mid_px * (1.0 + self.slippage_pct)
        cost_per_contract = (fill_px * 100.0) + self.contract_fee
        budget = min(self.cash * 0.95, self.equity * self.max_alloc)
        qty = int(budget // cost_per_contract)
        if qty < 1:
            return
        self.cash -= qty * cost_per_contract
        self.pos_side = side
        self.active_symbol = symbol
        self.contracts = qty
        self.entry_price = fill_px
        self.last_contract_price = mid_px
        self.bars_held = 0

    def step(self, action: int):
        desired_side = {0: 0, 1: 1, 2: -1}[int(action)]
        prev_equity = self.equity

        if desired_side != self.pos_side:
            if self.pos_side != 0:
                self._close_position(self.current_step)
            if desired_side != 0:
                self._open_position(desired_side, self.current_step)
        elif self.pos_side != 0:
            self.bars_held += 1

        self.current_step += 1
        position_val = 0.0
        if self.pos_side != 0 and self.contracts > 0:
            next_mid = self._mark_active_contract(self.current_step)
            liq_px = max(next_mid * (1.0 - self.slippage_pct), 0.0)
            position_val = liq_px * 100.0 * self.contracts
        self.equity = max(self.cash + position_val, 1.0)
        self.peak_equity = max(self.peak_equity, self.equity)

        log_ret = np.log(self.equity / prev_equity)
        drawdown = (self.peak_equity - self.equity) / self.peak_equity
        dd_penalty = self.lambda_dd * (
            max(0.0, drawdown - self.dd_threshold) ** 2
        )
        reward = float(log_ret - dd_penalty)

        terminated = (
            self.current_step >= len(self.timestamps) - 2
            or self.equity < (self.initial_balance * 0.50)
        )
        return self._get_obs(), reward, terminated, False, {
            "equity": self.equity,
            "drawdown": drawdown,
            "active_contract": self.active_symbol,
        }


if __name__ == "__main__":
    ds = prepare_options_rl_dataset(
        underlying="SPY",
        year=2026,
        month=1,
        delta_min=0.40,
        delta_max=0.50,
        min_dte=0.5,
        max_dte=30.0,
    )
    env = DummyVecEnv([lambda: OptionsTradingEnv(ds, window_size=64)])
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=2.5e-4,
        n_steps=2048,
        batch_size=256,
        gamma=0.99,
        ent_coef=0.015,
        verbose=1,
    )
    model.learn(total_timesteps=100_000)
    checkpoint = LAKE_ROOT.parent / "models" / "checkpoints" / "ppo_spy_options_v1"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(checkpoint))
    print(f"[OK] Saved trained options PPO agent to {checkpoint}.zip")
```
