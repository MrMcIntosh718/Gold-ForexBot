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
