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
