from csv import DictWriter
from datetime import datetime, timedelta, timezone
from json import loads

import pytest

from validate_options_sample import QUOTE_COLUMNS, STOCK_COLUMNS, main, validate


START = datetime(2026, 1, 5, 15, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
CALL = "SPY260123C00100087"
PUT = "SPY260123P00099913"
MANIFEST = """# Local synthetic fixture
Source: generated fixture for checker tests
Underlying: SPY
Dates: 2026-01-05, 2026-01-06, 2026-01-07, 2026-01-08, 2026-01-09
Timezone: UTC
Underlying timestamp convention: bar_end
Quote timestamp convention: event
Corporate action status: standard
Dividend yield: 0
Risk free rate: 0
Missing minutes: sparse synthetic fixture
Volume definition: fixture observations
Multiplier: 100
Filters: none
Expiry cutoff: verified_16_et
"""


def quote(timestamp, *, side="C", ask=.1992, **overrides):
    row = {
        "timestamp_utc": timestamp.isoformat(), "occ_symbol": CALL if side == "C" else PUT,
        "underlying_symbol": "SPY", "expiry_date": "2026-01-23",
        "strike": 100.087 if side == "C" else 99.913, "option_type": side,
        "bid": .195, "ask": ask, "bid_size": 10, "ask_size": 10,
        "volume": 12, "multiplier": 100,
    }
    row.update(overrides)
    return row


def stock(timestamp):
    return {"timestamp_utc": timestamp.isoformat(), "symbol": "SPY", "open": 100, "high": 100,
            "low": 100, "close": 100, "volume": 200}


def write_csv(path, columns, records):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def fixture(folder, *, extra_quotes=(), extra_stocks=(), omit=None, manifest=MANIFEST,
            quote_columns=QUOTE_COLUMNS):
    days = [START + timedelta(days=day) for day in range(5)]
    quotes = [r for day in days for r in (quote(day), quote(day, side="P", ask=.1993))]
    stocks = [stock(day) for day in days]
    for file, columns, data in (
        ("options_quotes.csv", [col for col in quote_columns if col != omit], quotes + list(extra_quotes)),
        ("underlying_1m.csv", [col for col in STOCK_COLUMNS if col != omit], stocks + list(extra_stocks)),
    ):
        write_csv(folder / file, columns, data)
    (folder / "manifest.md").write_text(manifest, encoding="utf-8")


def test_missing_files_and_reports(tmp_path):
    folder = tmp_path / "missing"
    assert main([str(folder)]) == 2
    data = loads((folder / "validation_summary.json").read_text(encoding="utf-8"))
    assert data["status"] == "missing_inputs"
    assert data["missing_files"] == [
        "options_quotes.parquet or options_quotes.csv",
        "underlying_1m.parquet or underlying_1m.csv", "manifest.md",
    ]
    assert data["funnel"] == [] and data["final_eligible"] is None
    assert "Funnel and eligibility counts unavailable." in (folder / "validation_report.md").read_text(encoding="utf-8")


def test_missing_columns_reported_for_both_tables(tmp_path):
    pytest.importorskip("polars")
    fixture(tmp_path, omit="volume")
    result = validate(tmp_path)
    assert result["status"] == "invalid_sample"
    assert result["file_schema"]["options_quotes"]["missing_columns"] == ["volume"]
    assert result["file_schema"]["underlying_1m"]["missing_columns"] == ["volume"]
    assert result["funnel"] == []


def test_funnel_crossed_stale_underlying_iv_and_exact_ask_limits(tmp_path):
    pytest.importorskip("polars")
    fixture(tmp_path, extra_quotes=[
        quote(START + MINUTE, bid=.30),
        quote(START + 2 * MINUTE, ask=101, bid=100.9),
        quote(START + 5 * MINUTE),
    ], extra_stocks=[stock(START + 2 * MINUTE)])
    assert main([str(tmp_path)]) == 0
    data = loads((tmp_path / "validation_summary.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "validation_report.md").read_text(encoding="utf-8")
    funnel = {gate["gate"]: gate for gate in data["funnel"]}
    assert data["starting"] == {"rows": 13, "contracts": 2}
    assert data["quote_sanity"]["crossed_quote"]["rows"] == 1
    assert data["underlying_join"]["issues"]["stale_underlying"]["rows"] == 1
    assert data["enrichment"]["quality_flags"]["outside_european_bounds"]["rows"] == 1
    assert funnel["Sane bid and ask"]["pass"]["rows"] == 12
    assert funnel["Fresh underlying join"]["pass"]["rows"] == 11
    assert funnel["IV and Greeks solved"]["pass"]["rows"] == 10
    ceiling = funnel["Five-contract worst-case loss"]
    assert ceiling["input"] == {"rows": 10, "contracts": 2}
    assert ceiling["pass"] == {"rows": 5, "contracts": 1}
    assert ceiling["fail"] == {"rows": 5, "contracts": 1}
    assert data["limits"]["five_contract_ask_ceiling"] == .1992
    assert data["pre_probability"] == {"rows": 5, "contracts": 1}
    assert data["final_eligible"] is None
    assert data["daily_loss"]["status"] == "not_evaluated"
    assert "Fully eligible:** not determined" in markdown


def test_dte_at_14_passes_and_instant_below_fails(tmp_path):
    pytest.importorskip("polars")
    at_boundary = datetime(2026, 1, 9, 21, tzinfo=timezone.utc)
    below = datetime(2026, 1, 9, 20, 59, tzinfo=timezone.utc)
    at_30 = datetime(2026, 1, 5, 21, tzinfo=timezone.utc)
    above_30 = at_30 - MINUTE
    fixture(
        tmp_path,
        extra_quotes=[
            quote(at_boundary), quote(below, expiry_timestamp_utc="2026-01-23T20:58:59Z"),
            quote(at_30, occ_symbol="SPY260204C00100087", expiry_date="2026-02-04"),
            quote(above_30, occ_symbol="SPY260204C00100087", expiry_date="2026-02-04"),
        ],
        extra_stocks=[stock(ts) for ts in (at_boundary, below, at_30, above_30)],
        quote_columns=QUOTE_COLUMNS + ("expiry_timestamp_utc",),
    )
    result = validate(tmp_path)
    dte = next(step for step in result["funnel"] if step["gate"] == "Expiry and DTE")
    assert dte["input"]["rows"] == 14
    assert dte["pass"]["rows"] == 12 and dte["fail"]["rows"] == 2


def test_quote_snapshots_distinguish_unknown_age_from_stale(tmp_path):
    pytest.importorskip("polars")
    fixture(tmp_path, extra_quotes=[quote(
        START + 3 * MINUTE, quote_event_timestamp_utc=START.isoformat()
    )], extra_stocks=[stock(START + 3 * MINUTE)],
        manifest=MANIFEST.replace("convention: event", "convention: snapshot"),
        quote_columns=QUOTE_COLUMNS + ("quote_event_timestamp_utc",))
    data = validate(tmp_path)
    assert data["quote_sanity"]["stale_quote"]["rows"] == 1
    assert data["quote_sanity"]["quote_freshness_unverified"]["rows"] == 10
    assert data["pre_probability"]["rows"] == 0
    assert data["final_eligible"] == {"rows": 0, "contracts": 0}
    assert data["usable"] is True


def test_trainer_expiry_and_null_volume_are_explicit_opt_ins(tmp_path):
    pytest.importorskip("polars")
    fixture(tmp_path, extra_quotes=[quote(START + MINUTE, volume=None)],
            manifest=MANIFEST.replace("verified_16_et", "assumed_16_et"))
    data = validate(tmp_path)
    assert data["trainer_compatibility"]["default_accepted"]["rows"] == 0
    opts = data["trainer_compatibility"]["required_opt_ins_for_otherwise_accepted_rows"]
    assert opts["allow_assumed_expiry"]["rows"] == 11
    assert opts["allow_missing_quotes"]["rows"] == 1
    assert data["pre_probability"]["rows"] == 0


def test_corporate_action_and_expiry_opt_ins_are_independent(tmp_path):
    pytest.importorskip("polars")
    fixture(tmp_path, manifest=MANIFEST.replace("status: standard", "status: unknown")
            .replace("verified_16_et", "assumed_16_et"))
    strict = validate(tmp_path)
    assert strict["trainer_compatibility"]["default_accepted"]["rows"] == 0
    assert strict["trainer_compatibility"]["required_opt_ins_for_otherwise_accepted_rows"][
        "allow_unverified_actions"]["rows"] == 10
    only_actions = validate(tmp_path, allow_unverified_actions=True)
    assert only_actions["trainer_compatibility"]["active_accepted"]["rows"] == 0
    relaxed = validate(tmp_path, allow_unverified_actions=True, allow_assumed_expiry=True)
    assert relaxed["trainer_compatibility"]["default_accepted"]["rows"] == 0
    assert relaxed["trainer_compatibility"]["active_accepted"]["rows"] == 10
    assert relaxed["pre_probability"] == {"rows": 5, "contracts": 1}


def test_parquet_preferred_over_csv(tmp_path):
    pl = pytest.importorskip("polars")
    fixture(tmp_path)
    for name in ("options_quotes", "underlying_1m"):
        pl.read_csv(tmp_path / f"{name}.csv").write_parquet(tmp_path / f"{name}.parquet")
    result = validate(tmp_path)
    assert result["inputs"]["options_quotes"] == "options_quotes.parquet"
    assert result["inputs"]["underlying_1m"] == "underlying_1m.parquet"
    assert result["pre_probability"]["rows"] == 5
