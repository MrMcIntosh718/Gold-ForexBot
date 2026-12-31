from datetime import datetime, timedelta, timezone
import json

from decimal import Decimal

import numpy as np
import pytest

from options_rl_env import Decision, OptionsTradingEnv, snapshot_hash
from options_rl_rules import MarketPolicy, RiskLimits
from train_options_rl import evaluate_walk_forward, prepare_options_rl_dataset


START = datetime(2026, 1, 5, 15, tzinfo=timezone.utc)
EXPIRY = datetime(2026, 1, 23, 21, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
CALL = "SPY260123C00101000"


def row_at(timestamp, *, expiry=EXPIRY, **overrides):
    row = {
        "timestamp": timestamp, "expiry_timestamp": expiry,
        "underlying_timestamp": timestamp, "symbol": f"SPY{expiry:%y%m%d}C00101000",
        "underlying": "SPY", "opt_type": "C", "bid": .49, "ask": .51,
        "close": .50, "volume": 10, "underlying_close": 100,
        "iv": .21, "delta": .45, "theta": -.03, "price_source": "quote_mid",
        "quality_flags": ["american_early_exercise_not_modeled", "discrete_dividends_not_modeled"],
    }
    row.update(overrides)
    return row


def dataset(times, rows, policy=None):
    market = {ts: {} for ts in times}
    for row in rows:
        market[row["timestamp"]][row["symbol"]] = row
    return {
        "timestamps": times,
        "market": market,
        "features": np.zeros((len(times), 9), dtype=np.float32),
        "candidates": [{"C": next(iter(market[ts]))} if market[ts] else {} for ts in times],
        "market_policy": policy or MarketPolicy(),
    }


def make_env(*, ask=.51, policy=None, risk=None):
    times = [START + i * MINUTE for i in range(4)]
    rows = [row_at(ts, ask=ask, bid=ask * .98, close=ask * .99) for ts in times]
    return OptionsTradingEnv(dataset(times, rows, policy), window_size=1,
                             risk=risk or RiskLimits(max_premium_loss=300, max_daily_loss=300))


@pytest.mark.parametrize("request_size, ask, expected_size", [
    (1, .30, 5), (50, .29, 10), (10, .51, 5), (5, .60, 0),
    (5, .59995, 0), (10, .19, 10),
])
def test_affordable_quantity_stays_in_five_to_ten(request_size, ask, expected_size):
    env = make_env(ask=ask)
    _, _, _, _, info = env.step(Decision(1, .65, request_size))
    assert info["contracts"] == expected_size
    if expected_size:
        assert info["entry_debit"] == pytest.approx((ask * 100 + .04) * expected_size)
        assert 0 < info["entry_debit"] <= 300


def test_debit_limit_still_applies_to_larger_cash_and_can_be_changed_explicitly():
    env = make_env(ask=.65, risk=RiskLimits(initial_balance=400, max_premium_loss=300, max_daily_loss=300))
    assert env.step(Decision(1, .7))[4]["contracts"] == 0
    limits = RiskLimits(initial_balance=400, max_trade_debit=400, max_premium_loss=400, max_daily_loss=400)
    env = make_env(ask=.65, risk=limits)
    info = env.step(Decision(1, .7))[4]
    assert info["contracts"] == 6 and info["entry_debit"] == pytest.approx(390.24)


@pytest.mark.parametrize("probability", [None, .59, .60, Decimal(".60"), np.float32(.60), 1.01, -1, True, float("nan")])
def test_profit_probability_gate_is_strict(probability):
    env = make_env()
    info = env.step(Decision(1, probability))[4]
    assert info["contracts"] == 0 and info["execution_events"] == {"probability_gate": 1}


def test_exit_fee_reserve_is_part_of_worst_case_loss():
    env = make_env(ask=.30, risk=RiskLimits(max_premium_loss=150.29))
    assert env.step(Decision(1, .75))[4]["execution_events"] == {"minimum_size_unaffordable": 1}
    env = make_env(ask=.30, risk=RiskLimits(max_premium_loss=150.40, max_daily_loss=151))
    info = env.step(Decision(1, np.nextafter(.60, 1.0)))[4]
    assert info["contracts"] == 5 and info["entry_debit"] == pytest.approx(150.20)


def test_next_tick_observed_ask_and_bid_including_fees():
    times = [START + i * MINUTE for i in range(4)]
    rows = [row_at(times[0], bid=.19, ask=.195, close=.1925),
            row_at(times[1]), row_at(times[2], bid=.58, ask=.59, close=.585),
            row_at(times[3])]
    env = OptionsTradingEnv(dataset(times, rows), 1, risk=RiskLimits(max_premium_loss=300, max_daily_loss=300))
    assert env.snapshot().call.premium == .195
    info = env.step(Decision(1, .61))[4]
    assert info["entry_debit"] == pytest.approx(255.20)
    assert info["execution_events"]["entry_observed_quote"] == 1
    assert info["execution_events"]["entry_probability_uncalibrated"] == 1
    assert env.trades == []
    info = env.step(Decision(0))[4]
    assert info["cash"] == pytest.approx(334.60)
    assert info["execution_events"]["exit_observed_quote"] == 1
    assert env.trades[0].entered_at == times[1] and env.trades[0].exited_at == times[2]
    assert env.trades[0].pnl == pytest.approx(34.60)


def test_fallback_is_opt_in_flagged_and_slippage_counts_toward_cap():
    times = [START + i * MINUTE for i in range(4)]
    rows = [row_at(ts, bid=None, ask=None, price_source="trade_close", quality_flags=["spread_unknown"])
            for ts in times]
    limits = RiskLimits(max_premium_loss=300, max_daily_loss=300, fallback_slippage_pct=.03)
    strict = OptionsTradingEnv(dataset(times, rows), 1, risk=limits)
    assert strict.snapshot().call is None
    env = OptionsTradingEnv(dataset(times, rows, MarketPolicy(allow_close_fallback=True)), 1, risk=limits)
    info = env.step(Decision(1, .61))[4]
    assert info["entry_debit"] == pytest.approx(257.70)
    assert info["execution_events"]["entry_close_slippage_fallback"] == 1
    assert info["execution_events"]["fill_opt_in_spread_unknown"] == 1
    info = env.step(Decision(0))[4]
    assert info["execution_events"]["exit_close_slippage_fallback"] == 1
    assert env.trades[0].pnl == pytest.approx(-15.40)
    rows[1]["close"] = .59
    env.reset()
    assert env.step(Decision(1, .61))[4]["contracts"] == 0


def test_stale_mark_is_zero_and_only_a_fresh_quote_can_exit():
    times = [START + i * MINUTE for i in (0, 1, 2, 3, 4, 5, 6)]
    rows = [row_at(times[0]), row_at(times[1]), row_at(times[5], bid=.90, ask=.91), row_at(times[6])]
    env = OptionsTradingEnv(dataset(times, rows), 1, risk=RiskLimits(max_premium_loss=300, max_daily_loss=300))
    env.step(Decision(1, .68))
    for _ in range(2):
        info = env.step(Decision(0))[4]
        assert info["active_contract"] == CALL
        assert info["equity"] == pytest.approx(289.60)
    info = env.step(Decision(0))[4]
    assert info["active_contract"] == CALL
    assert info["equity"] == pytest.approx(44.80)
    assert info["execution_events"]["stale_quote_zero_mark"] == 1
    assert info["execution_events"].get("exit_observed_quote", 0) == 0
    assert env.trades == []
    info = env.step(Decision(0))[4]
    assert info["active_contract"] is None
    assert info["execution_events"]["exit_observed_quote"] == 1
    assert env.trades[0].pnl == pytest.approx(194.60)


def test_expired_contract_marks_zero_and_cannot_fill_past_expiry():
    times = [EXPIRY + i * MINUTE for i in (-4, -3, -2, 0, 1)]
    rows = [row_at(ts) for ts in times]
    policy = MarketPolicy(allow_0dte=True)
    env = OptionsTradingEnv(dataset(times, rows, policy), 1,
                            risk=RiskLimits(max_premium_loss=300, max_daily_loss=300))
    env.step(Decision(1, .68))
    env.step(Decision(1))
    info = env.step(Decision(0))[4]
    assert info["execution_events"]["expiry_unpriced_writeoff"] == 1
    assert info["active_contract"] is None and env.snapshot().call is None
    assert info["cash"] == pytest.approx(44.80)
    assert env.trades[0].pnl == pytest.approx(-255.20)


def test_fold_end_uses_current_quote_or_reports_unpriced_writeoff():
    times = [START + i * MINUTE for i in range(3)]
    for final_quote in (True, False):
        rows = [row_at(ts) for ts in (times if final_quote else times[:2])]
        env = OptionsTradingEnv(dataset(times, rows), 1,
                                risk=RiskLimits(max_premium_loss=300, max_daily_loss=300))
        env.step(Decision(1, .68))
        _, _, done, _, info = env.step(Decision(1))
        assert done and info["active_contract"] is None
        event = "exit_observed_quote" if final_quote else "fold_end_unpriced_writeoff"
        assert info["execution_events"][event] == 1
        with pytest.raises(RuntimeError):
            env.step(Decision(0))


def test_default_dte_and_same_day_opt_in(tmp_path):
    pytest.importorskip("polars")
    from enrich_options_greeks import write_parquet_lake

    rows = [row_at(START + i * MINUTE, expiry=expiry) for i, expiry in enumerate((
        datetime(2026, 1, 5, 21, tzinfo=timezone.utc),
        START + timedelta(days=13),
        START + timedelta(days=14, hours=1),
        START + timedelta(days=30),
        START + timedelta(days=31),
    ))]
    write_parquet_lake(rows, tmp_path)
    result = prepare_options_rl_dataset("SPY", 2026, 1, lake_root=tmp_path)
    assert [bool(sides) for sides in result["candidates"]] == [False, False, True, True, False]
    result = prepare_options_rl_dataset("SPY", 2026, 1, lake_root=tmp_path, allow_0dte=True)
    assert [bool(sides) for sides in result["candidates"]] == [True, False, True, True, False]
    with pytest.raises(ValueError, match="allow_0dte"):
        prepare_options_rl_dataset("SPY", 2026, 1, lake_root=tmp_path, min_dte=0)


HARD_FLAGS = (
    "invalid_quote", "crossed_quote", "locked_quote", "missing_underlying", "stale_underlying",
    "invalid_underlying_price", "below_intrinsic", "outside_european_bounds",
    "iv_at_price_boundary", "iv_above_solver_cap", "iv_low_vega", "iv_not_converged",
    "model_numerical_error", "adjusted_contract_unsupported", "near_expiry",
    "dividend_yield_unknown", "conflicting_option_rows", "unknown_flag",
)


def test_loader_hard_exclusions_approximation_and_volume_policy(tmp_path):
    pytest.importorskip("polars")
    from enrich_options_greeks import write_parquet_lake

    times = [START + i * MINUTE for i in range(len(HARD_FLAGS) + 7)]
    rows = [row_at(ts, quality_flags=[flag]) for ts, flag in zip(times, HARD_FLAGS)]
    rows.extend([
        row_at(times[-7], quality_flags=["expiry_time_assumed"]),
        row_at(times[-6], quality_flags=["corporate_actions_unverified"]),
        row_at(times[-5], quality_flags=["spread_unknown"], price_source="trade_close",
               bid=None, ask=None),
        row_at(times[-4], volume=None, quality_flags=["invalid_or_missing_volume"]),
        row_at(times[-3], volume=0),
        row_at(times[-2], underlying_timestamp=times[-1]),
        row_at(times[-1]),
    ])
    write_parquet_lake(rows, tmp_path)
    strict = prepare_options_rl_dataset("SPY", 2026, 1, lake_root=tmp_path)
    assert set(strict["contract_lookup"]) == {(times[-1], CALL)}
    assert all(strict["data_quality_rejections"][flag] == 1 for flag in HARD_FLAGS)
    assert strict["data_quality_rejections"]["invalid_underlying_availability"] == 1
    assert np.isnan(strict["c_prices"][-2])
    opted = prepare_options_rl_dataset(
        "SPY", 2026, 1, lake_root=tmp_path, allow_assumed_expiry=True,
        allow_unverified_actions=True, allow_close_fallback=True, volume_policy="allow_missing_quotes",
    )
    assert set(opted["contract_lookup"]) == {(times[i], CALL) for i in (-7, -6, -5, -4, -1)}
    assert opted["market"][times[-4]][CALL]["volume"] is None
    assert opted["data_quality_rejections"]["volume_required"] == 1


def test_environment_rechecks_new_quote_quality_for_fills():
    times = [START + i * MINUTE for i in range(3)]
    rows = [row_at(times[0]), row_at(times[1], quality_flags=["locked_quote"]), row_at(times[2])]
    env = OptionsTradingEnv(dataset(times, rows), 1, risk=RiskLimits(max_premium_loss=300))
    assert env.snapshot().call is not None
    info = env.step(Decision(1, .66))[4]
    assert info["execution_events"] == {"entry_no_fresh_quote": 1}
    assert info["cash"] == 300


def test_wrong_contract_cannot_fill_and_delayed_entry_expires():
    times = [START, START + 2 * MINUTE, START + 3 * MINUTE]
    rows = [row_at(ts) for ts in times]
    for changed in (rows, [rows[0], {**rows[1], "symbol": "SPY260123C00102000"}, rows[2]]):
        env = OptionsTradingEnv(dataset(times, changed), 1, risk=RiskLimits(max_premium_loss=300))
        assert env.step(Decision(1, .75))[4]["execution_events"] == {"entry_no_fresh_quote": 1}


def test_evaluation_only_fits_purged_fold_and_reports_net_oos_metrics(tmp_path):
    times = [START + i * MINUTE for i in range(580)]
    prepared = dataset(times, [row_at(ts, bid=.099, ask=.10, close=.0995) for ts in times])
    fit_through = []

    def fit(train_env):
        fit_through.append(train_env.timestamps[-1])

        def frozen_policy(snapshot):
            assert snapshot.timestamp > fit_through[-1]
            return Decision(0) if snapshot.active_contract else Decision(1, .70, 5)

        return frozen_policy

    with pytest.raises(ValueError, match="positive embargo"):
        evaluate_walk_forward(
            prepared, fit, train_span=250 * MINUTE, test_span=70 * MINUTE,
            embargo=timedelta(0), window_size=2,
        )
    audit = tmp_path / "probability_entries.jsonl"
    report = evaluate_walk_forward(
        prepared, fit, train_span=250 * MINUTE, test_span=70 * MINUTE,
        embargo=3 * MINUTE, window_size=2, block_size=1, probability_model_id="fixture-v1",
        probability_log_path=audit,
    )
    assert len(report["folds"]) == 4
    for fold, cutoff in zip(report["folds"], fit_through):
        assert cutoff == fold["train_last_outcome_at"]
        assert cutoff < fold["test_first_decision_at"] - 205 * MINUTE
    assert report["trade_count"] > 8
    assert report["win_rate"] == 0 and report["expectancy_dollars"] == pytest.approx(-.90)
    assert report["max_drawdown"] > 0
    assert report["win_rate_ci95"] == (0, 0)
    assert report["expectancy_ci95_dollars"] == pytest.approx((-.90, -.90))
    assert report["execution_events"]["exit_observed_quote"] == report["trade_count"]
    assert all(left["ending_cash"] == right["starting_cash"]
               for left, right in zip(report["folds"], report["folds"][1:]))
    assert report["folds"][-1]["ending_cash"] == pytest.approx(300 - .90 * report["trade_count"])
    assert report["folds"][-1]["trades"] == 0
    assert report["daily_risk"]["2026-01-05"]["realized_net_pnl"] == pytest.approx(-.90 * report["trade_count"])
    assert report["daily_blocked_entries"] > 0 and report["daily_breach_dates"] == []
    assert report["research_overrides"] == {"risk": {}, "market": {}}
    entries = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines()]
    assert entries == report["probability_entries"]
    assert len(entries) == report["trade_count"]
    assert all(row["split"] == "out_of_sample" and row["model_id"] == "fixture-v1"
               and row["outcome_label"] == 0 for row in entries)


def test_probability_entry_hashes_decision_tick_and_labels_observed_gain():
    times = [START + i * MINUTE for i in range(4)]
    rows = [row_at(ts, ask=.10, bid=.099, close=.0995) for ts in times]
    rows[2].update(ask=.121, bid=.12, close=.1205)
    env = OptionsTradingEnv(dataset(times, rows), 1, probability_model_id="fixture")
    original = env.snapshot()
    expected_hash = snapshot_hash(original)
    entry = env.step(Decision(1, .61, 5))[4]["probability_entry"]
    assert entry["features_sha256"] == expected_hash != snapshot_hash(env.snapshot())
    assert entry["decision_at"] == times[0].isoformat() and entry["entry_at"] == times[1].isoformat()
    assert entry["contract"] == CALL and entry["probability"] == .61
    assert entry["outcome_label"] is None and entry["calibration_status"] == "uncalibrated"
    closed = env.step(Decision(0))[4]["probability_entry"]
    assert closed["outcome_label"] == 1 and closed["exit_at"] == times[2].isoformat()
    assert closed["net_pnl"] == pytest.approx(9.60)
    assert entry["outcome_label"] is None  # Returned entry info is a point-in-time copy.


def test_unpriced_writeoff_is_logged_without_a_calibration_label():
    times = [START + i * MINUTE for i in range(3)]
    rows = [row_at(ts, ask=.10, bid=.099, close=.0995) for ts in times[:2]]
    env = OptionsTradingEnv(dataset(times, rows), 1)
    env.step(Decision(1, .65, 5))
    exit_record = env.step(Decision(0))[4]["probability_entry"]
    assert exit_record["exit_reason"] == "fold_end_unpriced_writeoff"
    assert exit_record["outcome_label"] is None and exit_record["net_pnl"] < 0
    assert exit_record["label_status"] == "unverified_outcome"


@pytest.mark.parametrize("ask, expected_quantity", [(.1992, 5), (.1993, 0), (.20, 0), (.201, 0)])
def test_default_premium_ceiling_includes_both_fees(ask, expected_quantity):
    env = make_env(ask=ask, risk=RiskLimits())
    candidate = env.snapshot().call
    assert candidate.premium == ask
    assert candidate.debit_per_contract == pytest.approx(ask * 100 + .04)
    assert candidate.worst_case_per_contract == pytest.approx(ask * 100 + .08)
    info = env.step(Decision(1, .61, 5))[4]
    assert info["contracts"] == expected_quantity
    assert info["research_overrides"] == {"risk": {}, "market": {}}
    if expected_quantity:
        assert info["open_worst_case_reserve"] == 100
        assert info["daily_loss_remaining"] == 0
        assert info["execution_events"]["entry_probability_uncalibrated"] == 1
    else:
        assert info["execution_events"]["minimum_size_unaffordable"] == 1


def test_open_reserve_blocks_additional_entry_and_exit_still_works():
    env = make_env(ask=.1992, risk=RiskLimits())
    started = env.step(Decision(1, .61, 5))[4]
    assert started["open_worst_case_reserve"] == 100
    timestamp = env.snapshot().timestamp
    # Exercise the fill guard itself. The public action path also permits only one holding.
    env._enter(Decision(1, .61, 5), row_at(timestamp, ask=.10, bid=.099), timestamp)
    assert env.position.contracts == 5 and env.snapshot().daily_loss_remaining == 0
    exited = env.step(Decision(0))[4]
    assert exited["contracts"] == 0 and exited["open_worst_case_reserve"] == 0
    assert exited["daily_loss_blocked_entries"] == 1
    assert exited["execution_events"]["exit_observed_quote"] == 1
    assert exited["daily_loss_breach"] is False


def test_repeated_losses_stop_at_daily_cap_and_reset_at_new_york_midnight():
    # All ticks are Jan 6 UTC. The risk ledger must still separate New York dates.
    start = datetime(2026, 1, 6, 4, 50, tzinfo=timezone.utc)
    times = [start + i * MINUTE for i in range(13)]
    rows = [row_at(ts, ask=.0992, bid=.097, close=.0981) for ts in times]
    for i in (2, 5):
        rows[i].update(bid=.0004, ask=.12, close=.0602)
    env = OptionsTradingEnv(dataset(times, rows), 1)
    for expected_realized in (-49.80, -99.60):
        filled = env.step(Decision(1, .61, 5))[4]
        assert filled["contracts"] == 5 and filled["open_worst_case_reserve"] == 50
        closed = env.step(Decision(0))[4]
        assert closed["daily_realized_net_pnl"] == pytest.approx(expected_realized)
        # The losing exit quote is too wide for a new-entry signal.
        env.step(Decision(0))
    stopped = env.step(Decision(1, .61, 5))[4]
    assert stopped["daily_loss_blocked_entries"] == 1 and stopped["contracts"] == 0
    assert stopped["daily_loss_remaining"] == pytest.approx(.40)
    while env.current_step < 9:
        env.step(Decision(0))
    reopened = env.step(Decision(1, .61, 5))[4]
    assert reopened["trading_date"] == "2026-01-06"
    assert reopened["contracts"] == 5 and reopened["daily_realized_net_pnl"] == 0
    before = env.daily_report()["2026-01-05"]
    assert before == {"realized_net_pnl": -99.60, "peak_committed_loss": 99.80,
                      "blocked_entries": 1, "breach": False}


def test_overnight_reserve_rolls_and_exit_is_posted_to_exit_date():
    start = datetime(2026, 1, 6, 4, 58, tzinfo=timezone.utc)
    times = [start + i * MINUTE for i in range(5)]
    rows = [row_at(ts, ask=.1992, bid=.197, close=.1981) for ts in times]
    env = OptionsTradingEnv(dataset(times, rows), 1)
    env.step(Decision(1, .61, 5))
    carried = env.step(Decision(1))[4]
    assert carried["trading_date"] == "2026-01-06"
    assert carried["daily_loss_remaining"] == 0 and carried["open_worst_case_reserve"] == 100
    env.step(Decision(0))
    days = env.daily_report()
    assert days["2026-01-05"]["realized_net_pnl"] == 0
    assert days["2026-01-06"]["realized_net_pnl"] == pytest.approx(-1.50)


@pytest.mark.parametrize("dte, expected", [(13.999, False), (14, True), (30, True), (30.001, False)])
def test_default_elapsed_dte_boundaries_are_inclusive(dte, expected):
    assert MarketPolicy().permits_expiry(START, START + timedelta(days=dte)) is expected


def test_explicit_research_overrides_and_quantity_changes_are_visible():
    limits = RiskLimits(initial_balance=250, max_premium_loss=110, max_daily_loss=120)
    env = make_env(ask=.21, risk=limits, policy=MarketPolicy(allow_assumed_expiry=True))
    _, reset = env.reset()
    info = env.step(Decision(1, .61, 100))[4]
    overrides = info["research_overrides"]
    assert reset["research_overrides"] == overrides
    assert overrides["risk"]["max_premium_loss"] == {"default": 100, "active": 110}
    assert overrides["risk"]["max_daily_loss"] == {"default": 100, "active": 120}
    assert overrides["market"]["allow_assumed_expiry"] == {"default": False, "active": True}
    assert info["quantity_adjustment"] == {"requested": 100, "range_clamped": 10, "filled": 5}
    assert info["execution_events"]["quantity_clamped_to_range"] == 1
    assert info["execution_events"]["quantity_reduced_by_cash_or_position_caps"] == 1


def test_walk_forward_zero_affordable_entries_is_a_valid_result():
    times = [START + i * MINUTE for i in range(400)]
    prepared = dataset(times, [row_at(ts) for ts in times])
    report = evaluate_walk_forward(
        prepared, lambda _: lambda snapshot: Decision(1, .61),
        train_span=250 * MINUTE, test_span=70 * MINUTE, embargo=3 * MINUTE, window_size=2,
    )
    assert report["trade_count"] == 0
    assert report["win_rate"] is None and report["win_rate_ci95"] is None
    assert report["execution_events"]["minimum_size_unaffordable"] > 0
    assert report["folds"][-1]["ending_cash"] == 300
