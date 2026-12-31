"""Synthetic and mock regressions for the forex review."""
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from forexgoldbot.backtest import Backtester
from forexgoldbot.broker import PaperBroker
from forexgoldbot.broker_mt5 import MT5Broker
from forexgoldbot.config import BotConfig, INSTRUMENTS
from forexgoldbot.indicators import wilder_atr
from forexgoldbot.live_trader import LiveTrader
from forexgoldbot.signals import SignalGenerator


def bars():
    close = 1.1 + .002 * np.sin(np.arange(120) / 3)
    return pd.DataFrame(dict(Open=close, High=close + .001, Low=close - .001,
                             Close=close), index=pd.date_range("2020", periods=120, freq="h"))


@pytest.mark.parametrize("strategy", ["MACD_CROSSOVER", "BB_REVERSION",
                                      "ICHIMOKU_TREND", "CONSENSUS"])
def test_indexed_signal_matches_completed_history(strategy):
    data, config = bars(), BotConfig()
    gen = SignalGenerator(data, config)
    for i in range(75, 120):
        prefix = SignalGenerator(data.iloc[:i + 1], config)
        assert gen.generate(strategy, i) == prefix.generate(strategy)


def test_indicators_computed_once():
    gen = SignalGenerator(bars(), BotConfig())
    engine = Mock(wraps=gen.ind)
    gen.ind = engine
    for i in range(60, 120):
        gen.generate("CONSENSUS", i)
    for method in (engine.macd, engine.bollinger, engine.ichimoku):
        method.assert_called_once_with()


def test_atr_keeps_bar_labels_and_warmup():
    data = bars()
    atr = wilder_atr(data.High, data.Low, data.Close)
    assert atr.index.equals(data.index)
    assert atr.first_valid_index() == data.index[13]
    assert atr.iloc[13] == pytest.approx(.002)


def test_breakout_fills_on_next_open_with_prior_atr(tmp_path):
    data = bars().iloc[:70].copy()
    data.loc[:, :] = [1.1, 1.101, 1.099, 1.1]
    data.iloc[-2] = [1.1, 1.111, 1.099, 1.11]
    data.iloc[-1] = [1.105, 1.15, 1.08, 1.1]
    cfg = BotConfig()
    cfg.JOURNAL_PATH = str(tmp_path / "journal.jsonl")
    bt = Backtester(data, config=cfg)
    with patch.object(bt.risk, "compute_sl_tp_from_atr",
                      wraps=bt.risk.compute_sl_tp_from_atr) as size:
        bt.run("BB_REVERSION")
    prior = data.iloc[:-1]
    atr = wilder_atr(prior.High, prior.Low, prior.Close).iloc[-1]
    size.assert_called_once_with("SELL", 1.105, atr)
    trade, = bt.broker.trades
    assert trade.open_time == trade.close_time == data.index[-1]
    assert trade.close_reason == "SL"


@pytest.mark.parametrize("side,stop,target", [("BUY", 1, 1.2), ("SELL", 1.2, 1)])
def test_dual_hit_stops_first(side, stop, target):
    broker = PaperBroker(INSTRUMENTS["EUR/USD"])
    broker.market_order(side, .1, 1.1, stop, target)
    broker.update_market(dict(High=1.21, Low=.99, Close=1.1))
    trade, = broker.trades
    assert trade.close_reason == "SL"


def test_missing_mt5():
    with patch("forexgoldbot.broker_mt5.mt5", None):
        broker = MT5Broker(INSTRUMENTS["EUR/USD"])
        assert not broker.connect()
        broker.disconnect()
        assert not broker.is_connected()


@pytest.mark.parametrize("exit_path", ["interrupt", "error", "timeout", "stop"])
def test_live_disconnect(exit_path):
    with patch("forexgoldbot.live_trader.MT5Broker") as factory:
        broker = factory.return_value
        trader = LiveTrader(max_hours=0 if exit_path == "timeout" else 1, loop_interval_s=0)
        broker.get_account_info.return_value = None
        if exit_path == "error":
            broker.get_data.side_effect = RuntimeError("feed failed")
            with pytest.raises(RuntimeError, match="feed failed"):
                trader.start()
        else:
            def stop_feed(**kwargs):
                trader.stop()
                return pd.DataFrame()

            broker.get_data.side_effect = stop_feed if exit_path == "stop" else KeyboardInterrupt
            assert trader.start()
        broker.disconnect.assert_called_once_with()
        assert broker.close_all.call_count == int(exit_path == "timeout")
        assert not trader._running
