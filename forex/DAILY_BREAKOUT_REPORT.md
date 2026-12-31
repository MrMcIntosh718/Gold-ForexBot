# Daily forex breakout research

## VERIFIED

| Pytest run | Passed | Total |
| --- | ---: | ---: |
| Supplied baseline | 102 | 104 |
| Before changes | 103 | 104 |
| After changes | 113 | 114 |
| New tests within the final run | 10 | 10 |

Both local runs had one failure. tests/test_broker.py::test_journal_persistence expected a journal file in its temporary directory and found none. All 103 previously passing tests still pass. The final command was `python -m pytest -q -p no:cacheprovider`.

The example below produced 2 trades, a 50% win rate, an average net loss of $9.04 per trade, a profit factor of 0.6384 and a maximum daily drawdown of 0.1808%. These figures check the arithmetic on invented prices.

To reproduce, run this Python code from the forex directory with PYTHONPATH set to src.

```python
import pandas as pd
from forexgoldbot.config import InstrumentSpec
from forexgoldbot.daily_breakout import run_basket

def paper(tail):
    rows = [[100,101,99,100]] * 200 + [[100,103,99,102], tail]
    return pd.DataFrame(rows, columns=["Open","High","Low","Close"],
                        index=pd.date_range("2020-01-01", periods=len(rows)))

data = {"A": paper([105,106,100,101]), "B": paper([105,108,104,108])}
specs = {s: InstrumentSpec(s, 0.01, 10, spread=0.10, slippage=0.05) for s in data}
r = run_basket(data, specs=specs)
print(r.trade_count, r.win_rate, r.expectancy, r.profit_factor, r.max_drawdown)
```

## INFERRED

The job left these choices open.

- A close strictly above or below the prior 50 days' range signals entry at the next open. The default filter requires 200 closes and checks the signal close against its 200-day exponential moving average. Pass `ema_filter=False` to disable it.
- The initial stop sits two 14-day Wilder ATRs from the entry fill. The previous 20 sessions' lowest low for longs or highest high for shorts can tighten it immediately. A gap through the stop uses the worse opening price.
- Each instrument can hold one position. Each new trade targets 0.5% of prior closing basket equity at the initial stop, including exit costs, subject to the lot cap. Gaps can increase losses. Instruments must share trading dates and account currency.
- PaperBroker applies half the spread and adverse slippage to each fill, including final liquidation. The simulation uses fixed conversion rates and excludes financing and separate commissions.
- Drawdown uses daily closing equity including open positions. Profit factor divides total net gains by absolute net losses. It is infinite for gains without losses and undefined when both are zero.

## UNKNOWN

The cause of the difference from the supplied baseline is unknown. Historical returns, intraday drawdown and live execution quality were not evaluated.
