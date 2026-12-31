# RL Trading Lane (ForexGoldBot)

## Overview

RL trading environment, data loader, walk-forward harness, and training script for forex.

**Paper / research only.** No broker wiring, no orders, no live trading.

## Files

| File | Purpose |
|---|---|
| `rl_env.py` | Fixed RL environment (no double-cost, proper entry tracking, session sin/cos) |
| `data_loader.py` | Dukascopy CSV loader + feature engineering (stationary features, session-aware) |
| `forex_walk_forward.py` | Purged walk-forward harness (parallel to options_walk_forward.py) |
| `train_forex_rl.py` | Training script with walk-forward validation |

## Fixes vs Original `train_rl_trader.py`

| Bug | Fix |
|---|---|
| Double-counted transaction cost | Cost only in equity, not in reward |
| Random-walk training data | Real Dukascopy CSV data |
| No train/test split | Purged walk-forward splits |
| Entry price resets on flip | Per-position entry tracking |
| `MlpPolicy` on flattened window | GRU/1D-CNN extractor (planned) |

## Usage

```bash
# Real data
python -m forexgoldbot.rl.train_forex_rl --data-path /path/to/eurusd.csv --symbol EURUSD

# Synthetic smoke test
python -m forexgoldbot.rl.train_forex_rl --synthetic --n-bars 10000

# Walk-forward (5 folds)
python -m forexgoldbot.rl.train_forex_rl --data-path /path/to/eurusd.csv --n-folds 5
```

## Requirements

```bash
pip install gymnasium stable-baselines3 polars numpy pandas scipy
```

## Next Steps

1. Train policy on real Dukascopy data
2. Export to ONNX (`export_policy.py` — gated on trained policy)
3. Shadow parity check (`shadow_parity.py` — gated on ONNX export)
4. Live loop (gated on parity pass + Danavan approval)
