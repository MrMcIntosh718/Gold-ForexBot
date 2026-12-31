"""Offline Black-Scholes enrichment for standard U.S. equity/ETF options."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
import math
from pathlib import Path
import re
from uuid import uuid4
from zoneinfo import ZoneInfo

DAY = timedelta(days=1)
YEAR = 365 * DAY
MINUTE = timedelta(minutes=1)
OCC = re.compile(r"([A-Z][A-Z0-9.]{0,5}) *([0-9]{6})([CP])([0-9]{8})", re.ASCII)
MODEL = "synthetic_european_black_scholes"


@dataclass(frozen=True)
class Contract:
    underlying: str
    expiry: date
    opt_type: str
    strike: float

    @property
    def symbol(self) -> str:
        return f"{self.underlying}{self.expiry:%y%m%d}{self.opt_type}{round(self.strike * 1000):08d}"


def parse_occ(symbol: str) -> Contract:
    if not isinstance(symbol, str):
        raise ValueError("Expected an OCC symbol string")
    return _parse_occ(symbol.strip().upper())


@lru_cache(maxsize=8192)
def _parse_occ(cleaned: str) -> Contract:
    match = OCC.fullmatch(cleaned)
    if not match or (" " in cleaned and len(cleaned) != 21):
        raise ValueError("Expected compact OCC or 21-character padded OSI symbol")
    root, expiry, side, strike = match.groups()
    expiration = date(2000 + int(expiry[:2]), int(expiry[2:4]), int(expiry[4:]))
    if int(strike) == 0:
        raise ValueError("OCC strike must be positive")
    return Contract(root, expiration, side, int(strike) / 1000)


@dataclass(frozen=True)
class BlackScholes:
    spot: float
    strike: float
    years: float
    rate: float
    yield_: float
    side: str

    def __post_init__(self):
        values = (self.spot, self.strike, self.years, self.rate, self.yield_)
        if (not all(math.isfinite(value) for value in values)
                or min(self.spot, self.strike, self.years) <= 0
                or self.side not in ("C", "P") or self.yield_ < 0):
            raise ValueError("Invalid Black-Scholes inputs")

    @property
    def sign(self):
        return 1 if self.side == "C" else -1

    def discounted(self):
        return self.spot * math.exp(-self.yield_ * self.years), self.strike * math.exp(-self.rate * self.years)

    def d_values(self, vol):
        width = vol * math.sqrt(self.years)
        d1 = ((math.log(self.spot) - math.log(self.strike)
               + (self.rate - self.yield_) * self.years) / width + width / 2)
        return d1, d1 - width

    def price(self, vol: float) -> float:
        spot, strike = self.discounted()
        sign = self.sign
        if vol == 0:
            return max(0.0, sign * (spot - strike))
        d1, d2 = self.d_values(vol)
        return max(0.0, sign * (spot * cdf(sign * d1) - strike * cdf(sign * d2)))

    def greeks(self, vol: float) -> dict:
        d1, d2 = self.d_values(vol)
        spot, strike = self.discounted()
        sign = self.sign
        pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        root_t = math.sqrt(self.years)
        delta = sign * math.exp(-self.yield_ * self.years) * cdf(sign * d1)
        theta = (-spot * pdf * vol / (2 * root_t)
                 + sign * (self.yield_ * spot * cdf(sign * d1)
                           - self.rate * strike * cdf(sign * d2)))
        return {
            "delta": delta,
            "gamma": math.exp(-self.yield_ * self.years) * pdf / (self.spot * vol * root_t),
            "theta": theta / 365,
            "vega": spot * pdf * root_t / 100,
            "rho": sign * self.years * strike * cdf(sign * d2) / 100,
        }


def cdf(z: float) -> float:
    return math.erfc(-z / math.sqrt(2)) / 2


def implied_volatility(model: BlackScholes, price: float) -> tuple[float | None, str | None]:
    """Return annualized IV as a decimal, or a reason the solve failed."""
    if not math.isfinite(price) or price <= 0:
        return None, "invalid_option_price"
    spot, strike = model.discounted()
    lower = model.price(0)
    upper = spot if model.side == "C" else strike
    tolerance = max(1e-9, 1e-8 * price)
    if price < lower - tolerance or price > upper + tolerance:
        return None, "outside_european_bounds"
    if price <= lower + tolerance or price >= upper - tolerance:
        return None, "iv_at_price_boundary"

    low, high = 0.0, 8.0
    if model.price(high) < price:
        return None, "iv_above_solver_cap"
    for _ in range(80):
        mid = (low + high) / 2
        error = model.price(mid) - price
        if abs(error) <= tolerance:
            if model.greeks(mid)["vega"] <= 1e-8:
                return None, "iv_low_vega"
            return mid, None
        if error > 0:
            high = mid
        else:
            low = mid
    return None, "iv_not_converged"


def utc_timestamp(value) -> datetime | None:
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value)
        if isinstance(value, datetime) and value.utcoffset() is not None:
            return value.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    return None


def number(value) -> float | None:
    try:
        if isinstance(value, bool):
            return None
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class Assumptions:
    risk_free_rate: float
    dividend_yield: float | None
    option_time: str = "bar_start"
    stock_time: str = "bar_start"
    max_underlying_age: timedelta = MINUTE
    near_expiry: timedelta = MINUTE

    def __post_init__(self):
        if (not math.isfinite(self.risk_free_rate)
                or (self.dividend_yield is not None
                    and (not math.isfinite(self.dividend_yield) or self.dividend_yield < 0))):
            raise ValueError("Rate must be finite and dividend yield nonnegative or unknown")
        if self.option_time not in ("bar_start", "available") or self.stock_time not in ("bar_start", "available"):
            raise ValueError("Choose bar_start or available for timestamp conventions")
        if self.max_underlying_age < timedelta(0) or self.near_expiry < timedelta(0):
            raise ValueError("Timing thresholds cannot be negative")


def available_at(raw, timing):
    timestamp = utc_timestamp(raw)
    if timestamp is not None and timing == "bar_start":
        try:
            return timestamp + MINUTE
        except OverflowError:
            return None
    return timestamp


def index_underlying(rows, timing):
    by_symbol = defaultdict(dict)
    for row in rows:
        raw_symbol = row.get("symbol")
        timestamp = available_at(row.get("timestamp"), timing)
        if not isinstance(raw_symbol, str) or not raw_symbol.strip() or timestamp is None:
            continue
        points = by_symbol[raw_symbol.strip().upper()]
        spot = number(row.get("close"))
        if timestamp in points and points[timestamp] != spot:
            spot = None
        points[timestamp] = spot
    return {
        symbol: (sorted(points), points)
        for symbol, points in by_symbol.items()
    }


def enrich_rows(options, underlying, assumptions: Assumptions) -> list[dict]:
    """Return timestamped observations, with null Greeks and flags on failures."""
    stocks = index_underlying(underlying, assumptions.stock_time)
    eastern = ZoneInfo("America/New_York")
    observations = {}
    for raw in options:
        row = enrich_row(raw, stocks, assumptions, eastern)
        if row["timestamp"] is None or row["symbol"] is None:
            key = (None, len(observations))
        else:
            key = (row["symbol"], row["timestamp"])
        if key in observations:
            previous = observations[key]
            if previous != row and "conflicting_option_rows" not in previous["quality_flags"]:
                previous["quality_flags"].append("conflicting_option_rows")
                for field in ("close", "spread_pct", "extrinsic", "bs_price", "iv",
                              "delta", "gamma", "theta", "vega", "rho"):
                    previous[field] = None
            continue
        observations[key] = row
    return list(observations.values())


def enrich_row(raw, stocks, assumptions, eastern):
    flags = ["american_early_exercise_not_modeled", "discrete_dividends_not_modeled"]
    timestamp = available_at(raw.get("timestamp"), assumptions.option_time)
    symbol = raw.get("symbol")
    bid, ask = number(raw.get("bid")), number(raw.get("ask"))
    trade_close, volume = number(raw.get("close")), number(raw.get("volume"))
    row = dict.fromkeys((
        "underlying", "expiry", "expiry_timestamp", "opt_type", "strike", "tte_years",
        "underlying_close", "underlying_timestamp", "underlying_age_seconds",
        "close", "price_source", "spread_pct", "moneyness", "intrinsic", "extrinsic",
        "iv", "bs_price", "delta", "gamma", "theta", "vega", "rho",
    ))
    row.update(
        symbol=symbol if isinstance(symbol, str) else None, timestamp=timestamp,
        source_timestamp=utc_timestamp(raw.get("timestamp")),
        bid=bid, ask=ask, trade_close=trade_close, volume=volume,
        risk_free_rate=assumptions.risk_free_rate, dividend_yield=assumptions.dividend_yield,
        greeks_model=MODEL, quality_flags=flags,
    )
    if volume is None or volume < 0:
        row["volume"] = None
        flags.append("invalid_or_missing_volume")
    if raw.get("bid") is not None or raw.get("ask") is not None:
        if bid is None or ask is None or bid <= 0 or ask <= 0:
            flags.append("invalid_quote")
        elif ask < bid:
            flags.append("crossed_quote")
        elif ask == bid:
            flags.append("locked_quote")
        else:
            mid = bid + (ask - bid) / 2
            row.update(close=mid, price_source="quote_mid", spread_pct=(ask - bid) / mid)
    elif trade_close is not None and trade_close > 0:
        row.update(close=trade_close, price_source="trade_close")
        flags.append("spread_unknown")
    else:
        flags.append("invalid_option_price")
    if timestamp is None:
        flags.append("invalid_timestamp")

    try:
        contract = parse_occ(symbol)
    except ValueError:
        flags.append("invalid_occ_symbol")
        return row
    row.update(symbol=contract.symbol, underlying=contract.underlying,
               expiry=contract.expiry, opt_type=contract.opt_type, strike=contract.strike)
    status = raw.get("corporate_action_status")
    adjusted = status == "adjusted" or any(char.isdigit() for char in contract.underlying)
    if adjusted:
        flags.append("adjusted_contract_unsupported")
    elif status != "standard":
        flags.append("corporate_actions_unverified")

    if raw.get("expiry_timestamp") is None:
        expiry = datetime.combine(contract.expiry, time(16), eastern).astimezone(timezone.utc)
        flags.append("expiry_time_assumed")
    else:
        expiry = utc_timestamp(raw["expiry_timestamp"])
        try:
            local_expiry_date = expiry.astimezone(eastern).date() if expiry is not None else None
        except (ValueError, OverflowError):
            local_expiry_date = None
        if local_expiry_date != contract.expiry:
            expiry = None
            flags.append("invalid_expiry_timestamp")
    row["expiry_timestamp"] = expiry

    remaining = expiry - timestamp if expiry is not None and timestamp is not None else None
    if remaining is not None:
        row["tte_years"] = max(0.0, remaining / YEAR)
        if remaining <= timedelta(0):
            flags.append("expired")
        elif remaining <= assumptions.near_expiry:
            flags.append("near_expiry")

    spot = None
    if timestamp is not None and not adjusted:
        times, prices = stocks.get(contract.underlying, ([], {}))
        position = bisect_right(times, timestamp) - 1
        if position < 0:
            flags.append("missing_underlying")
        else:
            matched = times[position]
            age = timestamp - matched
            row.update(underlying_timestamp=matched, underlying_age_seconds=age.total_seconds())
            if age > assumptions.max_underlying_age:
                flags.append("stale_underlying")
            elif prices[matched] is None or prices[matched] <= 0:
                flags.append("invalid_underlying_price")
            else:
                spot = prices[matched]
                row["underlying_close"] = spot

    premium = row["close"]
    if spot is not None:
        intrinsic = max(0.0, (spot - contract.strike) * (1 if contract.opt_type == "C" else -1))
        row.update(moneyness=spot / contract.strike, intrinsic=intrinsic)
        if premium is not None:
            row["extrinsic"] = premium - intrinsic
            if premium < intrinsic - max(1e-9, 1e-8 * intrinsic):
                flags.append("below_intrinsic")

    if assumptions.dividend_yield is None:
        flags.append("dividend_yield_unknown")
    if (spot is None or premium is None or remaining is None
            or remaining <= assumptions.near_expiry
            or assumptions.dividend_yield is None or "below_intrinsic" in flags):
        return row
    try:
        model = BlackScholes(spot, contract.strike, row["tte_years"],
                             assumptions.risk_free_rate, assumptions.dividend_yield, contract.opt_type)
        iv, failure = implied_volatility(model, premium)
        if failure:
            flags.append(failure)
            return row
        derived = dict(iv=iv, bs_price=model.price(iv), **model.greeks(iv))
        if not all(math.isfinite(value) for value in derived.values()):
            flags.append("model_numerical_error")
        else:
            row.update(derived)
    except (ArithmeticError, ValueError):
        flags.append("model_numerical_error")
    return row


def write_parquet_lake(rows: list[dict], lake_root: Path) -> Path:
    """Write a new dataset, publishing it after all partitions are complete."""
    import polars as pl

    if not rows:
        raise ValueError("No option rows to write")
    target = Path(lake_root) / "options_enriched_1m"
    if target.exists():
        raise FileExistsError(f"Choose a fresh lake root. Dataset already exists at {target}")
    staging = target.with_name(f".options_enrichment_{uuid4().hex}")
    staging.mkdir(parents=True)
    groups = defaultdict(list)
    for row in rows:
        timestamp = row["timestamp"]
        partition = (timestamp.year, timestamp.month) if timestamp else (0, 0)
        groups[partition].append(row)
    utc = pl.Datetime("us", "UTC")
    schema = {
        field: pl.Float64 for field in (
            "strike", "tte_years", "underlying_close", "underlying_age_seconds", "bid", "ask",
            "trade_close", "close", "volume", "spread_pct", "moneyness", "intrinsic", "extrinsic",
            "iv", "bs_price", "delta", "gamma", "theta", "vega", "rho", "risk_free_rate", "dividend_yield",
        )
    }
    schema.update({
        field: pl.String for field in ("underlying", "symbol", "opt_type", "price_source", "greeks_model")
    })
    schema.update({
        field: utc for field in ("timestamp", "source_timestamp", "expiry_timestamp", "underlying_timestamp")
    })
    schema.update(expiry=pl.Date, quality_flags=pl.List(pl.String))
    for (year, month), partition_rows in groups.items():
        folder = staging / f"year={year}" / f"month={month:02d}"
        folder.mkdir(parents=True)
        pl.DataFrame(partition_rows, schema=schema).sort(
            ["underlying", "timestamp", "symbol"]
        ).write_parquet(folder / "part-0.parquet", compression="zstd")
    staging.rename(target)
    return target


def read_parquet(path: Path, *, options: bool):
    import polars as pl

    source = str(path / "**" / "*.parquet") if path.is_dir() else str(path)
    scan = pl.scan_parquet(source, hive_partitioning=True)
    names = set(scan.collect_schema().names())
    required = {"symbol", "timestamp"} | (set() if options else {"close"})
    if not required <= names or (options and "close" not in names and not {"bid", "ask"} <= names):
        raise ValueError(f"{path} needs symbol/timestamp and close or paired bid/ask for options, close for stocks")
    columns = required | {"close"}
    if options:
        columns |= {"volume", "bid", "ask", "expiry_timestamp", "corporate_action_status"}
    return scan.select(sorted(columns & names)).collect().iter_rows(named=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--options", required=True, type=Path)
    parser.add_argument("--underlying", required=True, type=Path)
    parser.add_argument("--lake-root", required=True, type=Path, help="Use a fresh run folder on I:")
    parser.add_argument("--risk-free-rate", required=True, type=float)
    parser.add_argument("--dividend-yield", required=True, help="Decimal annual yield, or 'unknown'")
    parser.add_argument("--option-time", choices=("bar_start", "available"), default="bar_start")
    parser.add_argument("--stock-time", choices=("bar_start", "available"), default="bar_start")
    args = parser.parse_args()
    try:
        assumptions = Assumptions(
            args.risk_free_rate,
            None if args.dividend_yield == "unknown" else float(args.dividend_yield),
            option_time=args.option_time, stock_time=args.stock_time,
        )
        rows = enrich_rows(
            read_parquet(args.options, options=True),
            read_parquet(args.underlying, options=False),
            assumptions,
        )
        target = write_parquet_lake(rows, args.lake_root)
    except (ValueError, FileExistsError) as error:
        parser.error(str(error))
    solved = sum(row["iv"] is not None for row in rows)
    print(f"Wrote {len(rows):,} rows ({solved:,} with solved IV) to {target}")


if __name__ == "__main__":
    main()
