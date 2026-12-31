from datetime import date, datetime, timedelta, timezone
import subprocess
import sys
from pathlib import Path

import pytest

from enrich_options_greeks import (
    Assumptions, BlackScholes, enrich_rows, implied_volatility, parse_occ,
)


UTC = timezone.utc
START = datetime(2026, 1, 5, 15, tzinfo=UTC)
ASSUMPTIONS = Assumptions(0.02, 0.01)
SYMBOL = "SPY260123C00101000"
OPTION = {"symbol": SYMBOL, "timestamp": START, "close": 1.5, "volume": 3}
STOCK = {"symbol": "SPY", "timestamp": START, "close": 100}


@pytest.mark.parametrize("side, expected", [
    ("C", (10.4505835722, .6368306512, -6.4140275464, .5323248155)),
    ("P", (5.5735260223, -.3631693488, -1.6578804239, -.4189046090)),
])
def test_reference_prices_and_greeks(side, expected):
    model = BlackScholes(100, 100, 1, .05, 0, side)
    price, delta, annual_theta, rho = expected
    assert model.price(.2) == pytest.approx(price)
    assert model.greeks(.2) == pytest.approx({
        "delta": delta, "gamma": .0187620173, "theta": annual_theta / 365,
        "vega": .3752403469, "rho": rho,
    })


def test_put_call_parity_with_dividends_and_negative_rate():
    from math import exp
    call = BlackScholes(110, 100, .3, -.02, .04, "C")
    put = BlackScholes(110, 100, .3, -.02, .04, "P")
    assert call.price(.27) - put.price(.27) == pytest.approx(
        110 * exp(-.04 * .3) - 100 * exp(.02 * .3)
    )


@pytest.mark.parametrize("side, vol", [("C", .08), ("P", .24), ("C", 1.8), ("P", 5)])
def test_iv_recovers_known_volatility(side, vol):
    model = BlackScholes(101, 99, .3, .02, .01, side)
    solved, failure = implied_volatility(model, model.price(vol))
    assert failure is None
    assert solved == pytest.approx(vol, rel=1e-6)


def test_iv_flags_bounds_and_cap():
    model = BlackScholes(100, 90, .1, 0, 0, "C")
    assert implied_volatility(model, 9) == (None, "outside_european_bounds")
    assert implied_volatility(model, 10) == (None, "iv_at_price_boundary")
    assert implied_volatility(model, 100) == (None, "iv_at_price_boundary")
    assert implied_volatility(model, 101) == (None, "outside_european_bounds")
    assert implied_volatility(model, model.price(9)) == (None, "iv_above_solver_cap")


def test_occ_padded_leap_day_and_strike():
    contract = parse_occ(" brk.b 240229p00123456 ")
    assert (contract.underlying, contract.expiry, contract.opt_type, contract.strike) == (
        "BRK.B", date(2024, 2, 29), "P", 123.456
    )
    assert contract.symbol == "BRK.B240229P00123456"


@pytest.mark.parametrize("symbol", [
    None, [], "", "SPY250229C00101000", "SPY261301C00101000",
    "SPY260123X00101000", "SPY260123P00000000", "SPY 260123C00101000",
    "SPY260123C0010100", "SPY260123C00101000x",
])
def test_occ_rejects_malformed_symbols(symbol):
    with pytest.raises(ValueError):
        parse_occ(symbol)


@pytest.mark.parametrize("changes, stocks, flag", [
    ({}, [], "missing_underlying"),
    ({}, [{**STOCK, "close": 0}], "invalid_underlying_price"),
    ({}, [{**STOCK, "close": -1}], "invalid_underlying_price"),
    ({}, [{**STOCK, "close": 101}, STOCK], "invalid_underlying_price"),
    ({}, [{**STOCK, "timestamp": START - timedelta(minutes=2)}], "stale_underlying"),
    ({"close": 0}, [STOCK], "invalid_option_price"),
    ({"close": -1}, [STOCK], "invalid_option_price"),
    ({"close": "nan"}, [STOCK], "invalid_option_price"),
    ({"bid": 2, "ask": 1}, [STOCK], "crossed_quote"),
    ({"bid": 1, "ask": 1}, [STOCK], "locked_quote"),
    ({"bid": 0, "ask": 1}, [STOCK], "invalid_quote"),
    ({"bid": 1}, [STOCK], "invalid_quote"),
    ({"symbol": "BAD"}, [STOCK], "invalid_occ_symbol"),
    ({"symbol": "SPY1260123C00101000"}, [STOCK], "adjusted_contract_unsupported"),
    ({"corporate_action_status": "adjusted"}, [STOCK], "adjusted_contract_unsupported"),
    ({"timestamp": "2026-01-05T15:00:00"}, [STOCK], "invalid_timestamp"),
    ({"expiry_timestamp": "2026-01-22T21:00:00Z"}, [STOCK], "invalid_expiry_timestamp"),
    ({"expiry_timestamp": "0001-01-01T00:00:00Z"}, [STOCK], "invalid_expiry_timestamp"),
    ({"timestamp": "2026-01-23T20:58:00Z"}, [STOCK], "near_expiry"),
    ({"timestamp": "2026-01-23T20:59:00Z"}, [STOCK], "expired"),
    ({"symbol": "SPY260123P00105000"}, [STOCK], "below_intrinsic"),
    ({"close": 200}, [STOCK], "outside_european_bounds"),
])
def test_bad_rows_have_flags_and_no_greeks(changes, stocks, flag):
    row, = enrich_rows([{**OPTION, **changes}], stocks, ASSUMPTIONS)
    assert flag in row["quality_flags"]
    assert all(row[field] is None for field in ("iv", "bs_price", "delta", "gamma", "theta", "vega", "rho"))


def test_bar_availability_and_quote_time_prevent_future_join():
    options = [{**OPTION, "bid": 1.49, "ask": 1.51}]
    bar, = enrich_rows(options, [STOCK], ASSUMPTIONS)
    assert bar["timestamp"] == bar["underlying_timestamp"] == START + timedelta(minutes=1)
    assert bar["price_source"] == "quote_mid"
    assert bar["close"] == pytest.approx(1.5)
    assert bar["spread_pct"] == pytest.approx(.02 / 1.5)
    assert bar["bs_price"] == pytest.approx(1.5)
    assert bar["moneyness"] == pytest.approx(100 / 101)
    assert bar["intrinsic"] == 0 and bar["extrinsic"] == pytest.approx(1.5)
    assert {"corporate_actions_unverified", "american_early_exercise_not_modeled"} <= set(bar["quality_flags"])

    settings = Assumptions(.02, .01, option_time="available")
    older = {**STOCK, "timestamp": START - timedelta(minutes=1), "close": 99}
    quote, = enrich_rows(options, [STOCK, older], settings)
    assert quote["timestamp"] == quote["underlying_timestamp"] == START
    assert quote["underlying_close"] == 99


def test_expiry_daylight_saving_and_explicit_override():
    option = {**OPTION, "symbol": "SPY260320C00101000"}
    assumed, = enrich_rows([option], [STOCK], ASSUMPTIONS)
    assert assumed["expiry_timestamp"] == datetime(2026, 3, 20, 20, tzinfo=UTC)
    option["expiry_timestamp"] = "2026-03-20T17:00:00Z"
    explicit, = enrich_rows([option], [STOCK], ASSUMPTIONS)
    assert explicit["expiry_timestamp"] == datetime(2026, 3, 20, 17, tzinfo=UTC)
    assert "expiry_time_assumed" not in explicit["quality_flags"]


def test_unknown_dividend_yield_preserves_mark_and_nulls_greeks():
    row, = enrich_rows([OPTION], [STOCK], Assumptions(.02, None))
    assert row["close"] == 1.5 and row["iv"] is None
    assert "dividend_yield_unknown" in row["quality_flags"]


def test_identical_duplicates_collapse_and_conflicts_are_excluded():
    row, = enrich_rows([OPTION, OPTION, {**OPTION, "close": 1.6}], [STOCK], ASSUMPTIONS)
    assert "conflicting_option_rows" in row["quality_flags"]
    assert row["close"] is None and row["iv"] is None


def test_parquet_cli_to_actual_trainer(tmp_path):
    pl = pytest.importorskip("polars")
    pytest.importorskip("numpy")
    from train_options_rl import prepare_options_rl_dataset
    from enrich_options_greeks import write_parquet_lake

    stock_rows, option_rows = [], []
    for minute in range(80):
        time = START + timedelta(minutes=minute)
        stock_rows.append({**STOCK, "timestamp": time})
        tte = (datetime(2026, 1, 23, 21, tzinfo=UTC) - time - timedelta(minutes=1)).total_seconds() / (365 * 86400)
        for side, strike in (("C", 101), ("P", 99.5)):
            symbol = f"SPY260123{side}{int(strike * 1000):08d}"
            price = BlackScholes(100, strike, tte, .02, .01, side).price(.20)
            option_rows.append({
                **OPTION, "symbol": symbol, "timestamp": time, "close": price,
                "bid": price * .99, "ask": price * 1.01, "corporate_action_status": "standard",
                "expiry_timestamp": "2026-01-23T21:00:00Z",
            })
    option_rows.append({**OPTION, "timestamp": START + timedelta(minutes=80), "close": 0})

    opt_root, stock_root = tmp_path / "options", tmp_path / "stocks"
    for root, rows in ((opt_root, option_rows), (stock_root, stock_rows)):
        for (symbol,), part in pl.DataFrame(rows).partition_by("symbol", as_dict=True).items():
            folder = root / f"symbol={symbol}" / "year=2026" / "month=1"
            folder.mkdir(parents=True)
            part.drop("symbol").write_parquet(folder / "bars.parquet")
    path = Path(__file__).resolve().parents[1] / "enrich_options_greeks.py"
    result = subprocess.run(
        [sys.executable, "-B", str(path), "--options", str(opt_root), "--underlying",
         str(stock_root), "--lake-root", str(tmp_path), "--risk-free-rate", "0.02",
         "--dividend-yield", "0.01"],
        check=True, capture_output=True, text=True,
    )
    assert "161 rows (160 with solved IV)" in result.stdout
    data = prepare_options_rl_dataset("SPY", 2026, 1, min_dte=14, lake_root=tmp_path)
    assert data["features"].shape == (81, 9)
    assert data["timestamps"][0] == START + timedelta(minutes=1)
    assert len(data["contract_lookup"]) == 160
    assert "stable_baselines3" not in sys.modules
    output = pl.read_parquet(tmp_path / "options_enriched_1m/year=2026/month=01/part-0.parquet")
    rejected = output.filter(pl.col("quality_flags").list.contains("invalid_option_price"))
    assert rejected.height == 1 and rejected["delta"][0] is None
    with pytest.raises(FileExistsError):
        write_parquet_lake(output.to_dicts(), tmp_path)
