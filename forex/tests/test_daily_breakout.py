"""Synthetic daily prices only."""
from dataclasses import replace

import pandas as pd
import pytest

from forexgoldbot.config import InstrumentSpec
from forexgoldbot.daily_breakout import run_basket, signals


SPEC = InstrumentSpec("A", 0.01, 10, spread=0.10, slippage=0.05)


def sample(direction=1, history=50, tail=None):
    rows = [[100, 101, 99, 100]] * history + [[100, 103, 99, 102]]
    rows += tail or [[103, 104, 102, 103]]
    if direction == -1:
        rows = [[200-o, 200-l, 200-h, 200-c] for o, h, l, c in rows]
    return pd.DataFrame(rows, columns=["Open", "High", "Low", "Close"],
                        index=pd.date_range("2020-01-01", periods=len(rows)))


def run(frame, spec=SPEC):
    return run_basket({"A": frame}, specs={"A": spec}, ema_filter=False)


@pytest.mark.parametrize("direction", [1, -1])
def test_entry_and_final_costs(direction):
    bars = sample(direction)
    assert signals(bars, False).direction.iloc[-2] == 0
    result = run(bars)
    trade, = result.trades
    assert trade.open_time == bars.index[-1]
    assert trade.side == ("BUY" if direction == 1 else "SELL")
    assert trade.entry_price == pytest.approx(100 + direction * 3.1)
    assert trade.exit_price == pytest.approx(100 + direction * 2.9)
    assert result.expectancy == pytest.approx(-0.2 * trade.units * 10)
    assert result.profit_factor == 0


def test_ema_and_strict_channel():
    assert signals(sample()).direction.iloc[-1] == 0
    bars = sample(history=200)
    assert signals(bars).direction.iloc[-1] == 1
    bars.iloc[:150] += 30
    assert signals(bars).direction.iloc[-1] == 0
    assert signals(bars, False).direction.iloc[-1] == 1
    bars.iloc[-2, 3] = 101
    assert signals(bars, False).direction.iloc[-1] == 0


@pytest.mark.parametrize("direction", [1, -1])
def test_two_atr_stop_and_risk(direction):
    bars = sample(direction, tail=[[105, 106, 100, 101]])
    result = run(bars)
    trade, = result.trades
    assert abs(trade.entry_price - trade.stop_loss) == pytest.approx(2 * (2 + 2/14))
    assert trade.pnl == pytest.approx(-50)
    assert result.max_drawdown == pytest.approx(0.005)


@pytest.mark.parametrize("direction", [1, -1])
def test_twenty_day_trail(direction):
    bars = sample(direction, tail=[[105, 107, 104, 106]] * 20 + [[106, 107, 103, 106]])
    trade, = run(bars).trades
    assert trade.close_reason == "SL"
    assert trade.close_time == bars.index[-1]
    assert trade.exit_price == pytest.approx(100 + direction * 3.9)


def test_gap():
    trade, = run(sample(tail=[[105, 106, 104, 105], [95, 97, 94, 96]])).trades
    assert trade.exit_price == pytest.approx(94.9)
    assert trade.pnl < -50


def test_basket():
    result = run_basket({"A": sample(tail=[[105, 106, 100, 101]]),
                         "B": sample(tail=[[105, 108, 104, 108]])},
                        specs={"A": SPEC, "B": replace(SPEC, symbol="B")}, ema_filter=False)
    assert result.trade_count == 2
    assert result.win_rate == 0.5
    assert result.trades[0].units == result.trades[1].units
    profit = 2.8 * result.trades[1].units * 10
    assert result.profit_factor == pytest.approx(profit / 50)
    assert result.expectancy == pytest.approx((profit - 50) / 2)
    assert result.equity.iloc[-1] == pytest.approx(9950 + profit)


def test_requires_slippage():
    with pytest.raises(ValueError, match="slippage"):
        run(sample(), replace(SPEC, slippage=0))
