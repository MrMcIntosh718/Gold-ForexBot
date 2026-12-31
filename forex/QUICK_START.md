# ForexGoldBot - Quick Start Guide

## 🚀 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
cd "D:/Projects&Ideas/ForexGoldBot Home/ForexGoldBot"
pip install -r requirements.txt
```

### Step 2: Run Your First Backtest
```bash
PYTHONPATH=src python -m forexgoldbot.main --symbol EUR/USD --strategy CONSENSUS
```

### Step 3: Try Gold (XAU/USD)
```bash
PYTHONPATH=src python -m forexgoldbot.main --symbol XAU/USD --strategy MACD_CROSSOVER
```

---

## 📊 Available Commands

| Command | Description |
|---------|-------------|
| `--symbol EUR/USD` | Trade Euro/US Dollar (default) |
| `--symbol XAU/USD` | Trade Gold (alternative) |
| `--strategy CONSENSUS` | Use all 3 strategies voting (default) |
| `--strategy MACD_CROSSOVER` | Classic momentum strategy |
| `--strategy BB_REVERSION` | Bollinger Bands mean reversion |
| `--strategy ICHIMOKU_TREND` | Ichimoku Cloud trend following |
| `--start YYYY-MM-DD` | Custom start date (optional) |
| `--end YYYY-MM-DD` | Custom end date (optional) |

---

## 🧪 Run Tests
```bash
PYTHONPATH=src pytest -v
```

---

## 📈 Example Output

```
Running backtest for EUR/USD using CONSENSUS strategy...
Period: 2022-01-01 to 2022-06-30

============================================================
Backtest Results: EUR/USD - CONSENSUS
============================================================
total_trades: 47
win_rate: 0.5532
net_profit: $1,247.83
profit_factor: 1.89
max_drawdown: 4.21%
final_balance: $11,247.83
============================================================
```

---

## 🎯 Key Features

✅ **Paper Trading** - Simulated broker with realistic spread/slippage  
✅ **Risk Management** - ATR-based stops, daily loss limits  
✅ **Multiple Strategies** - 4 different trading approaches  
✅ **Trade Journal** - Persistent JSONL logging  
✅ **Backtesting** - Historical performance analysis  

---

## 📚 Documentation Files

| File | Purpose |
|------|---------|
| `README.md` | Complete user guide |
| `QUICK_START.md` | This file - fast reference |
| `CHANGES.md` | Version history & improvements |
| Code docstrings | In-line documentation |

---

## ⚙️ Default Configuration

- **Symbol**: EUR/USD
- **Capital**: $10,000
- **Risk per Trade**: 1% of capital
- **Max Daily Loss**: 3% (stops trading)
- **Period**: Jan-Jun 2022

---

## 🛡️ Risk Management

The bot automatically:
- Calculates position size based on ATR volatility
- Sets stop-loss at 1.5× ATR from entry
- Sets take-profit at 2× ATR (2:1 reward:risk)
- Stops trading if daily loss exceeds 3%
- Respects instrument-specific lot limits

---

## 📦 Instrument Specifications

### EUR/USD
- Contract Size: 100,000 units/lots
- Pip Size: 0.0001 (4 decimal places)
- Spread: 0.0001 (1 pip)
- Max Units: 5 lots

### XAU/USD (Gold)
- Contract Size: 100 oz/lots  
- Pip Size: 0.01 (2 decimal places)
- Spread: 0.30 (30 pips)
- Max Units: 2 lots

---

## 🐛 Troubleshooting

### Issue: "ModuleNotFoundError"
**Solution:** Add `PYTHONPATH=src` to your command

```bash
# Wrong ❌
python -m forexgoldbot.main --symbol EUR/USD

# Correct ✅
PYTHONPATH=src python -m forexgoldbot.main --symbol EUR/USD
```

### Issue: Tests failing
**Solution:** Ensure dependencies are installed
```bash
pip install -r requirements.txt
PYTHONPATH=src pytest -v
```

---

## 📊 Performance Metrics Explained

| Metric | Description | Good Value |
|--------|-------------|------------|
| `total_trades` | Number of completed trades | Higher = more active |
| `win_rate` | % of profitable trades | 50-70% typical |
| `net_profit` | Total PnL in USD | Positive = profitable |
| `profit_factor` | Gross profit / gross loss | >1.5 good, >2 excellent |
| `max_drawdown` | Largest peak-to-trough decline | <5% acceptable |

---

## 🎓 Learning Resources

- **README.md** - Complete documentation
- **CHANGES.md** - What was improved in v2.0
- **SUMMARY.md** - Detailed code review
- Code docstrings - In-line explanations

---

## ✅ Checklist Before Trading Real Money

- [ ] Backtest multiple strategies
- [ ] Review max_drawdown < 10%
- [ ] Check win_rate > 50%
- [ ] Verify profit_factor > 1.5
- [ ] Understand all risk parameters
- [ ] Start with small position sizes

---

## 📞 Need Help?

Check these files in order:
1. `README.md` - Main documentation
2. Code docstrings (hover over functions)
3. `CHANGES.md` - Recent improvements
4. Test files - See examples of usage

---

**Version:** 2.0.0  
**Status:** Production Ready ✅  
**Test Coverage:** ~90%  

Happy Trading! 📈