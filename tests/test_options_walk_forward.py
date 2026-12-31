from datetime import datetime, timedelta, timezone

import pytest

from options_walk_forward import ClosedTrade, Quote, Window, score_trades, simulate_long, walk_forward


START = datetime(2026, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)
MINUTE = timedelta(minutes=1)


def test_walk_forward_excludes_overlapping_information_and_embargo():
    windows = [
        Window(START + (i - 2) * DAY, START + i * DAY, START + (i + 2) * DAY)
        for i in range(2, 21)
    ]
    folds = list(walk_forward(
        windows, start=START, train_span=10 * DAY, test_span=5 * DAY,
        embargo=DAY, end=START + 20 * DAY,
    ))
    assert len(folds) == 2
    assert folds[0] == ([0, 1, 2], [8, 9, 10])
    assert folds[1] == ([0, 1, 2, 3, 4, 5, 6, 7], [13, 14, 15])


def test_quote_fill_includes_both_sides_fees_and_slippage():
    entry = Quote(START + MINUTE, "test", .49, .51)
    exit_ = Quote(START + 3 * MINUTE, "test", .59, .61)
    settings = dict(
        decision_at=START, exit_decision_at=START + 2 * MINUTE, contracts=5,
        max_premium_loss=270, max_total_spend=280, fee_per_contract=.04,
        adverse_slippage=.01, estimated_profit_probability=.65,
    )
    trade = simulate_long(entry, exit_, **settings)
    assert trade.pnl == pytest.approx(29.60)
    with pytest.raises(ValueError, match="later quotes"):
        simulate_long(entry, exit_, **{**settings, "decision_at": entry.timestamp})
    with pytest.raises(ValueError, match="over 60%"):
        simulate_long(entry, exit_, **{**settings, "estimated_profit_probability": .60})
    with pytest.raises(ValueError, match="permitted"):
        simulate_long(entry, exit_, **{**settings, "max_premium_loss": 200})


def test_metrics_include_drawdown_and_only_report_intervals_with_enough_data():
    trades = [ClosedTrade(START + i * DAY, START + i * DAY + MINUTE, pnl)
              for i, pnl in enumerate([25.0, -10.0, 0.0, 5.0] * 10)]
    short = score_trades(trades[:4], starting_equity=300)
    assert short["trade_count"] == 4
    assert short["win_rate"] == .5
    assert short["expectancy_dollars"] == 5
    assert short["max_drawdown"] == pytest.approx(10 / 325)
    assert short["win_rate_ci95"] is None
    full = score_trades(trades, starting_equity=300)
    assert full["trade_count"] == 40
    lower, upper = full["win_rate_ci95"]
    assert lower <= .5 <= upper
    lower, upper = full["expectancy_ci95_dollars"]
    assert lower <= 5 <= upper
