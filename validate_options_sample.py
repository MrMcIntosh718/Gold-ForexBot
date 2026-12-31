"""Audit a bounded local options quote sample without trading or fitting a model."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from json import dumps
from pathlib import Path
import re
from statistics import median

from enrich_options_greeks import Assumptions, enrich_row, index_underlying, number, parse_occ, utc_timestamp
from options_rl_rules import (
    RESEARCH, MarketPolicy, eastern, long_entry_costs, observed_spread, research_overrides, trading_date,
)

DEFAULT_FOLDER = Path("I:/TradingData/options_sample/spy_5d")
QUOTE_COLUMNS = (
    "timestamp_utc", "occ_symbol", "underlying_symbol", "expiry_date", "strike", "option_type",
    "bid", "ask", "bid_size", "ask_size", "volume", "multiplier",
)
STOCK_COLUMNS = ("timestamp_utc", "symbol", "open", "high", "low", "close", "volume")
MANIFEST_KEYS = (
    "source", "underlying", "dates", "timezone", "underlying timestamp convention",
    "quote timestamp convention", "corporate action status", "dividend yield",
    "risk free rate", "missing minutes", "volume definition", "multiplier", "filters",
)
FIRST = time(9, 30)
LAST = time(16)


@dataclass(frozen=True)
class Manifest:
    underlying: str
    dates: tuple[date, ...]
    close_times: dict[date, time]
    quote_timing: str
    stock_timing: str
    corporate_action_status: str
    yield_: float | None
    rate: float
    expiry_cutoff: str
    options_volume_unavailable: bool


def read_manifest(path):
    fields = {}
    recognized = set(MANIFEST_KEYS) | {"market closures", "early closes", "expiry cutoff"}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        key, separator, value = line.strip().lstrip("- ").partition(":")
        key = re.sub(r"[\s_-]+", " ", key.replace("*", "").strip().lower())
        if separator and key in recognized:
            if key in fields:
                raise ValueError(f"manifest.md repeats the field {key}")
            fields[key] = value.strip()
    missing = [key for key in MANIFEST_KEYS if not fields.get(key)]
    if missing:
        raise ValueError("manifest.md missing fields: " + ", ".join(missing))

    underlying = fields["underlying"].upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,5}", underlying):
        raise ValueError("manifest.md needs one underlying symbol")
    dates = tuple(date_list(fields["dates"]))
    closures = set(date_list(fields.get("market closures", "none")))
    if len(dates) != 5 or tuple(sorted(set(dates))) != dates:
        raise ValueError("manifest.md dates must list five distinct dates in order")
    span = (dates[0] + timedelta(days=i) for i in range((dates[-1] - dates[0]).days + 1))
    if (any(day.weekday() >= 5 or day in closures for day in dates)
            or any(day.weekday() < 5 and day not in closures and day not in dates for day in span)):
        raise ValueError("manifest.md dates must be consecutive weekdays excluding declared market closures")
    times = {}
    if fields.get("early closes", "none").lower() != "none":
        for field in fields["early closes"].split(","):
            key, _, value = field.strip().partition("=")
            day, closes = date.fromisoformat(key), time.fromisoformat(value)
            if (day not in dates or day in times or closes.tzinfo is not None
                    or closes.second or closes.microsecond or not FIRST < closes < LAST):
                raise ValueError("manifest.md invalid early close; expected sample date and earlier ET cutoff")
            times[day] = closes

    stock_timing = fields["underlying timestamp convention"].lower()
    quote_timing = fields["quote timestamp convention"].lower()
    status = fields["corporate action status"].lower()
    cutoff = fields.get("expiry cutoff", "assumed_16_et").lower()
    if fields["timezone"].upper() != "UTC":
        raise ValueError("manifest.md timezone must be UTC for the timestamp_utc fields")
    if stock_timing not in ("bar_start", "bar_end") or quote_timing not in ("event", "snapshot"):
        raise ValueError("manifest.md requires bar_start/bar_end and event/snapshot timestamp conventions")
    if status not in ("standard", "unknown", "adjusted"):
        raise ValueError("manifest.md corporate action status must be standard, unknown, or adjusted")
    if cutoff not in ("assumed_16_et", "verified_16_et"):
        raise ValueError("manifest.md expiry cutoff must be assumed_16_et or verified_16_et")
    if number(fields["multiplier"]) != RESEARCH.contract_multiplier:
        raise ValueError("manifest.md multiplier must match a standard 100-share contract")
    rate = number(fields["risk free rate"])
    dividend = fields["dividend yield"].lower()
    yield_ = None if dividend == "unknown" else number(dividend)
    if rate is None or (dividend != "unknown" and (yield_ is None or yield_ < 0)):
        raise ValueError("manifest.md requires decimal rate and nonnegative decimal yield or 'unknown' yield")

    # A day declared closed or shortened is verified against the local manifest only.
    return Manifest(underlying, dates, times, quote_timing, stock_timing, status, yield_, rate,
                    cutoff, fields["volume definition"].lower() == "unavailable")


def date_list(value):
    return [] if value.strip().lower() == "none" else [
        date.fromisoformat(part.strip()) for part in value.split(",")
    ]


def in_session(timestamp, manifest, *, stock=False):
    local = timestamp.astimezone(eastern())
    day, clock = local.date(), local.time()
    if day not in manifest.dates:
        return False
    end = manifest.close_times.get(day, LAST)
    if not stock:
        return FIRST <= clock <= end
    if local.second or local.microsecond:
        return False
    return FIRST <= clock < end if manifest.stock_timing == "bar_start" else FIRST < clock <= end


def count_summary(rows):
    return {"rows": len(rows), "contracts": len({row["contract"] for row in rows if row["contract"]})}


def counts_by_label(events):
    groups = {}
    for name, row in events:
        group = groups.setdefault(name, {"rows": 0, "symbols": set()})
        group["rows"] += 1
        if row["contract"]:
            group["symbols"].add(row["contract"])
    return {name: {"rows": group["rows"], "contracts": len(group["symbols"])}
            for name, group in sorted(groups.items())}


def gate(funnel, failures, name, rows, check):
    passed, failed = [], []
    for row in rows:
        reason = check(row)
        if reason is None:
            passed.append(row)
        else:
            failed.append(row)
            failures.append((reason, row))
    funnel.append({"gate": name, "input": count_summary(rows),
                   "pass": count_summary(passed), "fail": count_summary(failed)})
    return passed


def quote_sanity(raw):
    checks = []
    bid, ask = number(raw["bid"]), number(raw["ask"])
    if raw["bid"] is None or raw["bid"] == "" or raw["ask"] is None or raw["ask"] == "":
        checks.append("missing_bid_or_ask")
    if (raw["bid"] not in (None, "") and bid is None) or (raw["ask"] not in (None, "") and ask is None):
        checks.append("invalid_bid_or_ask")
    if (bid is not None and bid <= 0) or (ask is not None and ask <= 0):
        checks.append("zero_or_negative_bid_or_ask")
    if bid is not None and ask is not None:
        if ask < bid:
            checks.append("crossed_quote")
        elif ask == bid:
            checks.append("locked_quote")
    return checks


def whole_nonnegative(value):
    parsed = number(value)
    return int(parsed) if parsed is not None and parsed >= 0 and parsed.is_integer() else None


def stock_inputs(raw_rows, manifest):
    usable, timestamps, dates = [], [], set()
    invalid = Counter()
    keys = Counter()
    for row in raw_rows:
        stamp = utc_timestamp(row["timestamp_utc"])
        symbol = str(row["symbol"]).upper().strip()
        if stamp is not None:
            dates.add(trading_date(stamp))
            timestamps.append(stamp)
            keys[(symbol, stamp)] += 1
        prices = [number(row[field]) for field in ("low", "open", "close", "high")]
        if whole_nonnegative(row["volume"]) is None:
            invalid["missing_or_invalid_stock_volume"] += 1
        if stamp is None or not in_session(stamp, manifest, stock=True):
            invalid["invalid_stock_timestamp_or_session"] += 1
        elif symbol != manifest.underlying:
            invalid["stock_underlying_mismatch"] += 1
        elif any(price is None or price <= 0 for price in prices):
            invalid["invalid_stock_price"] += 1
        elif not (prices[0] <= min(prices[1:3]) <= max(prices[1:3]) <= prices[3]):
            invalid["invalid_stock_ohlc"] += 1
        elif keys[(symbol, stamp)] > 1:
            continue
        else:
            usable.append({"symbol": symbol, "timestamp": stamp, "close": prices[2]})

    usable = [row for row in usable if keys[(row["symbol"], row["timestamp"])] == 1]
    expected = sum(
        int((datetime.combine(day, manifest.close_times.get(day, LAST)) -
             datetime.combine(day, FIRST)).total_seconds() / 60)
        for day in manifest.dates
    )
    return usable, {
        "rows": len(raw_rows), "trading_dates": sorted(day.isoformat() for day in dates),
        "timestamp_range": time_range(timestamps),
        "duplicates_extra": sum(count - 1 for count in keys.values() if count > 1),
        "rows_affected_by_duplicates": sum(count for count in keys.values() if count > 1),
        "regular_minutes_expected": expected, "valid_minutes": len(usable),
        "missing_or_invalid_minutes": expected - len(usable), "row_issues": dict(invalid),
    }


def age_quote(raw, timestamp, manifest):
    if timestamp is None:
        return "invalid_quote_time", None
    supplied = raw.get("quote_event_timestamp_utc")
    if supplied not in (None, ""):
        event = utc_timestamp(supplied)
        if event is None or event > timestamp:
            return "invalid_quote_event_timestamp", None
        age = timestamp - event
    elif manifest.quote_timing == "event":
        age = timedelta(0)
    else:
        return "quote_freshness_unverified", None
    if age > RESEARCH.max_quote_age:
        return "stale_quote", age.total_seconds()
    return None, age.total_seconds()


def quote_inputs(raw_rows, manifest, stocks):
    output = []
    keys = Counter()
    assumptions = Assumptions(manifest.rate, manifest.yield_, option_time="available")
    for raw in raw_rows:
        stamp = utc_timestamp(raw["timestamp_utc"])
        volume = number(raw["volume"])
        entry = {
            "contract": None, "timestamp": stamp, "side": None, "schema_issue": None,
            "sanity": quote_sanity(raw), "ask_size": whole_nonnegative(raw["ask_size"]),
            "bid_size": whole_nonnegative(raw["bid_size"]), "enriched": None,
            "invalid_volume": raw["volume"] not in (None, "") and (volume is None or volume < 0),
        }
        entry["freshness"], entry["quote_age_seconds"] = age_quote(raw, stamp, manifest)
        output.append(entry)
        try:
            contract = parse_occ(raw["occ_symbol"])
        except ValueError:
            entry["schema_issue"] = "invalid_occ_symbol"
            continue
        entry.update(contract=contract.symbol, side=contract.opt_type)
        if stamp is not None:
            key = contract.symbol, stamp.replace(second=0, microsecond=0)
            keys[key] += 1
            entry["minute_key"] = key
        raw_type = str(raw["option_type"]).strip().lower()
        if stamp is None or not in_session(stamp, manifest):
            entry["schema_issue"] = "invalid_quote_timestamp_or_session"
        elif (str(raw["underlying_symbol"]).upper().strip() != manifest.underlying
                or contract.underlying != manifest.underlying):
            entry["schema_issue"] = "quote_underlying_mismatch"
        elif (str(raw["expiry_date"]) != contract.expiry.isoformat()
                or number(raw["strike"]) != contract.strike
                or raw_type not in (("c", "call") if contract.opt_type == "C" else ("p", "put"))):
            entry["schema_issue"] = "occ_metadata_mismatch"
        elif number(raw["multiplier"]) != RESEARCH.contract_multiplier:
            entry["schema_issue"] = "nonstandard_multiplier"
        else:
            explicit = raw.get("expiry_timestamp_utc")
            if explicit in (None, ""):
                explicit = None
                if manifest.expiry_cutoff == "verified_16_et":
                    explicit = datetime.combine(contract.expiry, LAST, eastern())
            entry["enriched"] = enrich_row({
                "symbol": contract.symbol, "timestamp": stamp, "bid": raw["bid"], "ask": raw["ask"],
                "volume": raw["volume"], "corporate_action_status": manifest.corporate_action_status,
                "expiry_timestamp": explicit,
            }, stocks, assumptions, eastern())
    for row in output:
        if keys[row.get("minute_key")] > 1 and row["schema_issue"] is None:
            row["schema_issue"] = "duplicate_contract_minute"
    return output, keys


def time_range(values):
    return [min(values).isoformat(), max(values).isoformat()] if values else None


def pct(value, total):
    return round(100 * value / total, 3) if total else None


def age_stats(values):
    if not values:
        return None
    ordered = sorted(values)
    # Nearest-rank p95.
    return {"median": median(ordered), "p95": ordered[(95 * len(ordered) + 99) // 100 - 1],
            "max": ordered[-1]}


def trainer_check(entry, policy):
    if entry["schema_issue"]:
        return entry["schema_issue"]
    row = entry["enriched"]
    reason = policy.reject_reason(row)
    if reason:
        return reason
    if not policy.permits_expiry(row["timestamp"], row["expiry_timestamp"]):
        return "outside_dte"
    if not RESEARCH.min_abs_delta <= abs(row["delta"]) <= RESEARCH.max_abs_delta:
        return "outside_delta_band"
    if observed_spread(row["bid"], row["ask"]) >= RESEARCH.max_entry_spread:
        return "spread_too_wide"
    return None


def trainer_report(rows, active_policy):
    default = MarketPolicy()
    permissive = MarketPolicy(allow_assumed_expiry=True, allow_unverified_actions=True,
                              allow_0dte=True, volume_policy="allow_missing_quotes")
    accepted, failures, opt_ins = [], [], []
    for entry in rows:
        reason = trainer_check(entry, default)
        if reason is None:
            accepted.append(entry)
        else:
            failures.append((reason, entry))
            if not entry["invalid_volume"] and trainer_check(entry, permissive) is None:
                row = entry["enriched"]
                flags = row["quality_flags"]
                if "expiry_time_assumed" in flags:
                    opt_ins.append(("allow_assumed_expiry", entry))
                if "corporate_actions_unverified" in flags:
                    opt_ins.append(("allow_unverified_actions", entry))
                if row["volume"] is None:
                    opt_ins.append(("allow_missing_quotes", entry))
                if trading_date(row["timestamp"]) == trading_date(row["expiry_timestamp"]):
                    opt_ins.append(("allow_0dte", entry))
    report = {"default_accepted": count_summary(accepted), "default_excluded": counts_by_label(failures),
              "required_opt_ins_for_otherwise_accepted_rows": counts_by_label(opt_ins),
              "note": "Counts candidate input rows before per-minute selection."}
    if active_policy != default:
        report["active_accepted"] = count_summary([row for row in rows if trainer_check(row, active_policy) is None])
    return report


def volume_check(row):
    if row["invalid_volume"]:
        return "invalid_observed_volume"
    volume = row["enriched"]["volume"]
    return None if volume is not None and volume > 0 else "observed_positive_volume_required"


def modeled(row):
    enriched = row["enriched"]
    if enriched["iv"] is not None:
        return None
    reason = next((flag for flag in enriched["quality_flags"] if (
        flag.startswith("iv_") or flag in ("outside_european_bounds", "below_intrinsic",
                                           "model_numerical_error", "dividend_yield_unknown")
    )), "iv_not_solved")
    return reason


def costs(row):
    return long_entry_costs(row["enriched"]["ask"], RESEARCH.contract_fee)


def affordable_quantity(row):
    debit, reserve = costs(row)
    return min(
        RESEARCH.max_contracts, row["ask_size"] or 0,
        int(Decimal(str(RESEARCH.initial_balance)) // reserve),
        int(Decimal(str(RESEARCH.max_trade_debit)) // debit),
        int(Decimal(str(RESEARCH.max_premium_loss)) // reserve),
        int(Decimal(str(RESEARCH.max_daily_loss)) // reserve),
    )


def sample_funnel(rows, policy):
    checks = (
        ("Schema and regular session", lambda r: r["schema_issue"]),
        ("Sane bid and ask", lambda r: r["sanity"][0] if r["sanity"] else None),
        ("No known stale or invalid quote time", lambda r: r["freshness"]
         if r["freshness"] != "quote_freshness_unverified" else None),
        ("Fresh underlying join", lambda r: None if r["enriched"]["underlying_close"] is not None
         else next((f for f in r["enriched"]["quality_flags"] if f in (
             "stale_underlying", "missing_underlying", "invalid_underlying_price",
             "adjusted_contract_unsupported",
         )), "no_usable_underlying")),
        ("IV and Greeks solved", modeled),
        ("Expiry and DTE", lambda r: None if policy.permits_expiry(
            r["timestamp"], r["enriched"]["expiry_timestamp"]) else "outside_dte"),
        ("Absolute delta band", lambda r: None if (
            RESEARCH.min_abs_delta <= abs(r["enriched"]["delta"]) <= RESEARCH.max_abs_delta
        ) else "outside_delta_band"),
        ("Observed spread", lambda r: None if observed_spread(
            r["enriched"]["bid"], r["enriched"]["ask"]
        ) < RESEARCH.max_entry_spread else "spread_too_wide"),
        ("Observed volume", volume_check),
        ("Five-contract worst-case loss", lambda r: None if (
            costs(r)[1] * RESEARCH.min_contracts <= Decimal(str(RESEARCH.max_premium_loss))
        ) else "five_contracts_over_loss_cap"),
        ("Five-contract debit", lambda r: None if (
            costs(r)[0] * RESEARCH.min_contracts <= Decimal(str(RESEARCH.max_trade_debit))
        ) else "five_contracts_over_debit_cap"),
        ("Feasible quantity and fresh-day allowance", lambda r: None if (
            affordable_quantity(r) >= RESEARCH.min_contracts
        ) else ("missing_or_invalid_ask_size" if r["ask_size"] is None else "five_contracts_unavailable")),
        ("Trainer quality policy", lambda r: policy.reject_reason(r["enriched"])),
        ("Verified quote freshness", lambda r: r["freshness"]),
    )
    active, funnel, failures = rows, [], []
    for name, check in checks:
        active = gate(funnel, failures, name, active, check)
    return active, funnel, counts_by_label(failures)


def diagnostics(rows):
    quotes = [(label, row) for row in rows for label in row["sanity"]]
    quotes.extend((row["freshness"], row) for row in rows if row["freshness"])
    quotes.extend(("missing_or_invalid_" + side, row) for row in rows for side in ("bid_size", "ask_size")
                  if row[side] is None)
    quote_counts = counts_by_label(quotes)
    for label in ("crossed_quote", "locked_quote", "zero_or_negative_bid_or_ask", "missing_bid_or_ask",
                  "stale_quote", "quote_freshness_unverified"):
        quote_counts.setdefault(label, {"rows": 0, "contracts": 0})
    enriched = [row for row in rows if row["enriched"] is not None]
    matched = [row for row in enriched if row["enriched"]["underlying_close"] is not None]
    solved = [row for row in enriched if row["enriched"]["iv"] is not None]
    flags = [(flag, row) for row in enriched for flag in row["enriched"]["quality_flags"]]
    quote_ages = [row["quote_age_seconds"] for row in rows if row["quote_age_seconds"] is not None]
    matches = count_summary(matched)
    assessed = count_summary(enriched)
    return {
        "quote_sanity": quote_counts,
        "known_quote_age_seconds": age_stats(quote_ages),
        "underlying_join": {
            "attempted": assessed, "matched": matches,
            "matched_row_pct": pct(len(matched), len(enriched)),
            "matched_contract_pct": pct(matches["contracts"], assessed["contracts"]),
            "unmatched": count_summary([row for row in enriched if row["enriched"]["underlying_close"] is None]),
            "matched_age_seconds": age_stats([row["enriched"]["underlying_age_seconds"] for row in matched]),
            "all_backward_candidate_age_seconds": age_stats([
                row["enriched"]["underlying_age_seconds"] for row in enriched
                if row["enriched"]["underlying_age_seconds"] is not None
            ]),
            "issues": counts_by_label([(flag, row) for flag, row in flags if flag in (
                "missing_underlying", "stale_underlying", "invalid_underlying_price",
            )]),
        },
        "enrichment": {
            "assessed": assessed, "solved": count_summary(solved),
            "iv_solved_row_pct": pct(len(solved), len(enriched)),
            "iv_solved_contract_pct": pct(count_summary(solved)["contracts"], assessed["contracts"]),
            "quality_flags": counts_by_label(flags),
            "ranges": {name: [min(row["enriched"][name] for row in solved),
                              max(row["enriched"][name] for row in solved)] if solved else None
                       for name in ("delta", "gamma", "theta", "vega", "iv")},
        },
    }


def read_table(path, required, maximum, optional=()):
    import polars as pl

    if path.suffix == ".parquet":
        scan = pl.scan_parquet(str(path), glob=False)
    else:
        scan = pl.scan_csv(str(path), infer_schema=False, null_values=["null", "NULL"], glob=False)
    available = set(scan.collect_schema().names())
    missing = sorted(set(required) - available)
    count = scan.select(pl.len()).collect().item()
    info = {"file": path.name, "rows": count, "required_columns": list(required),
            "missing_columns": missing, "row_limit": maximum}
    errors = []
    if missing:
        errors.append(f"{path.name} missing columns: {', '.join(missing)}")
    if not 0 < count <= maximum:
        errors.append(f"{path.name} has {count:,} rows; expected 1 to {maximum:,}")
    if errors:
        return [], info, errors
    columns = list(required) + [field for field in optional if field in available]
    return scan.select(columns).collect().to_dicts(), info, []


def validate(folder, *, allow_0dte=False, allow_unverified_actions=False, allow_assumed_expiry=False):
    folder = Path(folder)
    policy = MarketPolicy(allow_0dte=allow_0dte, allow_unverified_actions=allow_unverified_actions,
                          allow_assumed_expiry=allow_assumed_expiry)
    paths = {
        name: next((p for ext in (".parquet", ".csv") if (p := folder / (name + ext)).is_file()), None)
        for name in ("options_quotes", "underlying_1m")
    }
    manifest_path = folder / "manifest.md"
    missing = [f"{name}.parquet or {name}.csv" for name, path in paths.items() if path is None]
    if not manifest_path.is_file():
        missing.append("manifest.md")
    result = {
        "sample_folder": str(folder),
        "inputs": {**{name: path.name if path is not None else None for name, path in paths.items()},
                   "manifest": "manifest.md" if manifest_path.is_file() else None},
        "missing_files": missing, "errors": [], "status": "missing_inputs" if missing else "invalid_sample",
        "usable": False, "funnel": [], "starting": None, "pre_probability": None, "final_eligible": None,
        "probability": {"status": "not_evaluated", "reason": "No point-in-time estimator supplied",
                        "threshold_strictly_over": float(RESEARCH.profit_probability_threshold),
                        "calibration": "uncalibrated"},
        "daily_loss": {"status": "not_evaluated", "reason": "No entries or exits simulated",
                       "max_net_loss": RESEARCH.max_daily_loss,
                       "note": "Quantity checks only the allowance available at the start of a day."},
        "overrides": research_overrides(policy),
        "limits": {"debit_cap": RESEARCH.max_trade_debit, "worst_case_loss_cap": RESEARCH.max_premium_loss,
                   "min_contracts": RESEARCH.min_contracts, "max_contracts": RESEARCH.max_contracts,
                   "five_contract_ask_ceiling": float(
                       (Decimal(str(RESEARCH.max_premium_loss)) / RESEARCH.min_contracts
                        - 2 * Decimal(str(RESEARCH.contract_fee))) / RESEARCH.contract_multiplier
                   )},
    }
    if missing:
        result["next_step"] = "Put the listed input files in the sample folder, then rerun the checker."
        return result

    try:
        import polars as pl
    except ImportError:
        result["status"] = "dependency_blocked"
        result["errors"].append("Polars is missing from this Python environment.")
        result["next_step"] = (
            "Reuse the local test dependencies if available by setting PYTHONPATH to "
            "I:/TradingData/options_rl_test_deps. If unavailable, approve this offline install "
            "using pre-staged wheels before running it: "
            "py -3.11 -m pip install --no-index --find-links I:/TradingData/wheelhouse "
            "--target I:/TradingData/options_rl_test_deps polars==1.44.2"
        )
        return result

    result["file_schema"] = {}
    for name, columns, limit, optional in (
        ("options_quotes", QUOTE_COLUMNS, 100_000, ("quote_event_timestamp_utc", "expiry_timestamp_utc")),
        ("underlying_1m", STOCK_COLUMNS, 10_000, ()),
    ):
        try:
            records, info, errors = read_table(paths[name], columns, limit, optional)
        except (OSError, pl.exceptions.PolarsError) as error:
            records, info, errors = [], {"file": paths[name].name}, [f"Cannot read {paths[name].name}: {error}"]
        result["file_schema"][name] = info
        result["errors"].extend(errors)
        if name == "options_quotes":
            raw_quotes = records
        else:
            raw_stocks = records
    try:
        manifest = read_manifest(manifest_path)
    except (OSError, ValueError) as error:
        result["errors"].append(str(error))
    if result["errors"]:
        result["next_step"] = "Correct the listed input errors, then rerun the checker."
        return result

    stocks, stock_report = stock_inputs(raw_stocks, manifest)
    stock_timing = "bar_start" if manifest.stock_timing == "bar_start" else "available"
    rows, keys = quote_inputs(raw_quotes, manifest, index_underlying(stocks, stock_timing))
    timestamps = [row["timestamp"] for row in rows if row["timestamp"] is not None]
    dates = sorted({trading_date(ts).isoformat() for ts in timestamps})
    wanted_dates = [day.isoformat() for day in manifest.dates]
    quote_report = {
        **count_summary(rows), "trading_dates": dates, "timestamp_range": time_range(timestamps),
        "duplicates_extra": sum(n - 1 for n in keys.values() if n > 1),
        "rows_affected_by_duplicates": sum(n for n in keys.values() if n > 1),
        "sides": dict(Counter(row["side"] for row in rows if row["schema_issue"] is None)),
        "raw_volume_null_rows": sum(raw["volume"] in (None, "") for raw in raw_quotes),
    }
    scope_errors = []
    if dates != wanted_dates or stock_report["trading_dates"] != wanted_dates:
        scope_errors.append("Both tables must cover the five New York trading dates declared in the manifest.")
    if set(quote_report["sides"]) != {"C", "P"}:
        scope_errors.append("The sample needs both call and put rows with valid metadata.")
    if manifest.options_volume_unavailable and quote_report["raw_volume_null_rows"] != len(raw_quotes):
        scope_errors.append("Manifest says option volume is unavailable but the quote table contains volume values.")
    active, funnel, failures = sample_funnel(rows, policy)
    data_diagnostics = diagnostics(rows)
    sane_match_count = next(step["pass"]["rows"] for step in funnel if step["gate"] == "Fresh underlying join")
    if not sane_match_count:
        scope_errors.append("No sane, non-stale quote had a usable underlying join.")
    usable = not scope_errors
    result.update({
        "status": "completed" if usable else "invalid_sample",
        "usable": usable, "errors": scope_errors, "starting": count_summary(rows),
        "manifest": {"underlying": manifest.underlying, "declared_dates": wanted_dates,
                     "corporate_action_status": manifest.corporate_action_status,
                     "quote_timing": manifest.quote_timing, "stock_timing": manifest.stock_timing,
                     "expiry_cutoff": manifest.expiry_cutoff, "volume_unavailable": manifest.options_volume_unavailable,
                     "risk_free_rate": manifest.rate, "dividend_yield": manifest.yield_,
                     "session_calendar": "New York regular hours with closures/early closes declared by the provider."},
        "stocks": stock_report, "quotes": quote_report, "funnel": funnel,
        "top_first_failures": dict(sorted(failures.items(), key=lambda pair: (-pair[1]["rows"], pair[0]))),
        "pre_probability": count_summary(active),
        "final_eligible": count_summary([]) if usable and not active else None,
        "trainer_compatibility": trainer_report(rows, policy), **data_diagnostics,
    })
    if not usable:
        result["next_step"] = "Correct the sample scope or coverage issues and rerun."
    elif not active:
        result["next_step"] = "Record zero eligible rows for this sample. Check the leading exclusion before choosing another local sample."
    else:
        result["next_step"] = "Provide a point-in-time probability estimator and a separate execution replay before claiming full eligibility."
    return result


def rendered_count(count, total):
    row_pct = pct(count["rows"], total["rows"])
    contract_pct = pct(count["contracts"], total["contracts"])
    return (f'{count["rows"]:,} / {count["contracts"]:,} '
            f'({str(row_pct) + "%" if row_pct is not None else "n/a"} / '
            f'{str(contract_pct) + "%" if contract_pct is not None else "n/a"})')


def render_report(result):
    lines = [
        "# Local options quote sample validation", "",
        f'Folder: `{result["sample_folder"]}`',
        f'Usable for sample research validation: **{"yes" if result["usable"] else "no"}**',
        f'Status: `{result["status"]}`', "",
        "## Files and schema", "",
    ]
    for name, value in result["inputs"].items():
        lines.append(f'- {name}: {value if value else "missing"}')
    lines.extend(f'- Missing: {filename}' for filename in result["missing_files"])
    lines.extend(f'- {error}' for error in result["errors"])
    for info in result.get("file_schema", {}).values():
        if "rows" in info:
            lines.append(f'- {info["file"]}: {info["rows"]:,} rows, limit {info["row_limit"]:,}; '
                         f'{len(info["missing_columns"])} required columns missing.')
    if result["starting"] is not None:
        for name, data in (("Options", result["quotes"]), ("Underlying", result["stocks"])):
            lines.append(f'- {name}: UTC timestamp range {data["timestamp_range"]}; '
                         f'{data["duplicates_extra"]:,} extra duplicates '
                         f'({data["rows_affected_by_duplicates"]:,} affected rows).')
        stocks = result["stocks"]
        lines.append(f'- Underlying coverage: {stocks["valid_minutes"]:,} valid of '
                     f'{stocks["regular_minutes_expected"]:,} expected regular-session minutes, '
                     f'{stocks["missing_or_invalid_minutes"]:,} missing or invalid.')
        lines.extend(["", "## Rule funnel", "",
                      "Rows / distinct contracts (percentages of the gate input). A contract can have both passing and failing rows.",
                      "", "| Gate | Input rows / contracts | Pass rows / contracts | Fail rows / contracts |",
                      "| --- | ---: | ---: | ---: |"])
        for row in result["funnel"]:
            total = row["input"]
            lines.append(f'| {row["gate"]} | {total["rows"]:,} / {total["contracts"]:,} '
                         f'| {rendered_count(row["pass"], total)} | {rendered_count(row["fail"], total)} |')
        probability = result["pre_probability"]
        lines += ["", f'**Before probability:** {probability["rows"]:,} rows / {probability["contracts"]:,} contracts.']
        lines += ["**Fully eligible:** 0 rows / 0 contracts." if result["final_eligible"] is not None
                  else "**Fully eligible:** not determined."]
        for title, key, labels in (
            ("Top first failures", "top_first_failures", None),
            ("Quote sanity and freshness", "quote_sanity", None),
            ("Underlying join", "underlying_join", "issues"),
            ("Enrichment quality flags", "enrichment", "quality_flags"),
            ("Trainer exclusions", "trainer_compatibility", "default_excluded"),
            ("Trainer opt-ins", "trainer_compatibility", "required_opt_ins_for_otherwise_accepted_rows"),
        ):
            lines += ["", f"## {title}", ""]
            info = result[key]
            if key == "underlying_join":
                lines += [f'Matched: {rendered_count(info["matched"], info["attempted"])}.',
                          f'Matched age in seconds (median, p95, max): {info["matched_age_seconds"]}.',
                          f'All backward match attempts, including stale: {info["all_backward_candidate_age_seconds"]}.']
            if key == "enrichment":
                lines += [f'IV solved: {rendered_count(info["solved"], info["assessed"])}.',
                          f'Greek and IV min/max: {info["ranges"]}.']
            if key == "trainer_compatibility" and labels == "default_excluded":
                lines += [f'Accepted by default before contract selection: {rendered_count(info["default_accepted"], result["starting"])}.']
                if "active_accepted" in info:
                    lines += [f'Accepted with explicit run allowances: {rendered_count(info["active_accepted"], result["starting"])}.']
            entries = info[labels] if labels else info
            lines += [f'- `{name}`: {rendered_count(count, result["starting"])}' for name, count in entries.items()]
            if not entries:
                lines.append("None.")
    else:
        lines += ["", "Funnel and eligibility counts unavailable."]
    lines += ["", "## Verdict", "",
              "Profit probability: not evaluated. The required estimate is strictly above 60% and uncalibrated.",
              "Daily loss: not simulated. The quantity gate checks a fresh day's allowance only.",
              f'Research overrides: {result["overrides"] or "none"}.',
              f'Next step: {result["next_step"]}', ""]
    return "\n".join(lines)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("sample_folder", nargs="?", default=DEFAULT_FOLDER, type=Path)
    parser.add_argument("--allow-0dte", action="store_true", help="Explicit research opt-in logged in both reports")
    parser.add_argument("--allow-unverified-actions", action="store_true",
                        help="Allow unverified corporate actions in research. Adjusted contracts remain excluded.")
    parser.add_argument("--allow-assumed-expiry", action="store_true",
                        help="Allow flagged, assumed expiry cutoffs in research")
    args = parser.parse_args(argv)
    if str(args.sample_folder).startswith(("\\\\", "//")):
        parser.error("Use a local sample folder, not a UNC path")
    result = validate(args.sample_folder, allow_0dte=args.allow_0dte,
                      allow_unverified_actions=args.allow_unverified_actions,
                      allow_assumed_expiry=args.allow_assumed_expiry)
    args.sample_folder.mkdir(parents=True, exist_ok=True)
    report = args.sample_folder / "validation_report.md"
    summary = args.sample_folder / "validation_summary.json"
    report.write_text(render_report(result), encoding="utf-8")
    summary.write_text(dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f'{result["status"]}: {result["next_step"]}')
    for filename in result["missing_files"]:
        print(f"Missing: {filename}")
    for error in result["errors"]:
        print(error)
    print(report)
    print(summary)
    return 0 if result["usable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
