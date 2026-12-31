"""Data-quality and position rules for offline Options RL."""

from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from functools import lru_cache
from math import isfinite
from numbers import Real
from zoneinfo import ZoneInfo

from enrich_options_greeks import parse_occ


MODEL_FLAGS = frozenset({"american_early_exercise_not_modeled", "discrete_dividends_not_modeled"})
OPT_IN_FLAGS = frozenset({"expiry_time_assumed", "corporate_actions_unverified", "spread_unknown"})


@dataclass(frozen=True)
class ResearchDefaults:
    initial_balance: float = 300
    max_trade_debit: float = 300
    max_premium_loss: float = 100
    max_daily_loss: float = 100
    min_contracts: int = 5
    max_contracts: int = 10
    profit_probability_threshold: Decimal = Decimal("0.60")
    min_dte: float = 14
    max_dte: float = 30
    min_abs_delta: float = .40
    max_abs_delta: float = .50
    allow_0dte: bool = False
    max_entry_spread: Decimal = Decimal(".05")
    contract_multiplier: int = 100
    contract_fee: float = .04
    fallback_slippage_pct: float = .015
    max_quote_age: timedelta = timedelta(minutes=2)
    max_entry_delay: timedelta = timedelta(minutes=1)


RESEARCH = ResearchDefaults()


def finite(value):
    return isinstance(value, (Real, Decimal)) and not isinstance(value, bool) and isfinite(value)


def observed_spread(bid, ask):
    bid, ask = Decimal(str(bid)), Decimal(str(ask))
    return (ask - bid) / ((bid + ask) / 2)


def long_entry_costs(ask, fee):
    """Return debit and worst-case loss per contract, including the exit fee reserve."""
    fee = Decimal(str(fee))
    debit = Decimal(str(ask)) * RESEARCH.contract_multiplier + fee
    return debit, debit + fee


@lru_cache(maxsize=1)
def eastern():
    return ZoneInfo("America/New_York")


def trading_date(timestamp):
    return timestamp.astimezone(eastern()).date()


def research_overrides(settings):
    """Return changed fields with their published defaults and explicit values."""
    defaults = type(settings)()

    def output_value(value):
        if isinstance(value, timedelta):
            return str(value)
        return float(value) if isinstance(value, Decimal) else value

    result = {}
    for field in fields(settings):
        active = getattr(settings, field.name)
        default = getattr(defaults, field.name)
        if active != default:
            result[field.name] = {"default": output_value(default), "active": output_value(active)}
    return result


@dataclass(frozen=True)
class MarketPolicy:
    min_dte: float = RESEARCH.min_dte
    max_dte: float = RESEARCH.max_dte
    allow_0dte: bool = RESEARCH.allow_0dte
    allow_assumed_expiry: bool = False
    allow_unverified_actions: bool = False
    allow_close_fallback: bool = False
    volume_policy: str = "require_positive"

    def __post_init__(self):
        if not (finite(self.min_dte) and finite(self.max_dte)
                and 1 <= self.min_dte <= self.max_dte):
            raise ValueError("Regular DTE range must start at one day or later. Use allow_0dte separately.")
        if self.volume_policy not in ("require_positive", "allow_missing_quotes"):
            raise ValueError("Unknown volume policy")

    def permits_expiry(self, timestamp, expiry):
        remaining = expiry.astimezone(timezone.utc) - timestamp.astimezone(timezone.utc)
        if remaining <= timedelta(minutes=1):
            return False
        local_same_day = trading_date(timestamp) == trading_date(expiry)
        return self.allow_0dte if local_same_day else (
            self.min_dte <= remaining / timedelta(days=1) <= self.max_dte
        )

    def quote_source(self, row):
        bid, ask = row.get("bid"), row.get("ask")
        if finite(bid) and finite(ask) and 0 < bid < ask:
            return "observed_quote" if row.get("price_source") == "quote_mid" else None
        if (bid is None and ask is None and self.allow_close_fallback
                and row.get("price_source") == "trade_close"
                and "spread_unknown" in (row.get("quality_flags") or ())):
            return "close_slippage_fallback"
        return None

    def reject_reason(self, row):
        flags = row.get("quality_flags")
        if not isinstance(flags, (list, tuple)) or any(not isinstance(flag, str) for flag in flags):
            return "invalid_quality_flags"
        if (not finite(row.get("close")) or row["close"] <= .05
                or not finite(row.get("underlying_close")) or row["underlying_close"] <= 0
                or not finite(row.get("iv")) or row["iv"] <= 0
                or not finite(row.get("delta")) or abs(row["delta"]) > 1
                or not finite(row.get("theta"))):
            invalid_values = True
        else:
            invalid_values = False
        timestamp, expiry = row.get("timestamp"), row.get("expiry_timestamp")
        if (not isinstance(timestamp, datetime) or not isinstance(expiry, datetime) or timestamp.utcoffset() is None
                or expiry.utcoffset() is None or expiry <= timestamp):
            return "invalid_or_expired_timestamp"

        allowed = set(MODEL_FLAGS)
        if self.allow_assumed_expiry:
            allowed.add("expiry_time_assumed")
        if self.allow_unverified_actions:
            allowed.add("corporate_actions_unverified")
        if self.allow_close_fallback:
            allowed.add("spread_unknown")
        source = self.quote_source(row)
        volume = row.get("volume")
        missing_volume_allowed = (
            self.volume_policy == "allow_missing_quotes" and volume is None
            and source == "observed_quote"
        )
        if missing_volume_allowed:
            allowed.add("invalid_or_missing_volume")
        excluded = sorted(set(flags) - allowed)
        if excluded:
            return excluded[0]
        spot_at = row.get("underlying_timestamp")
        if (not isinstance(spot_at, datetime) or spot_at.utcoffset() is None
                or not timedelta(0) <= timestamp - spot_at <= timedelta(minutes=1)):
            return "invalid_underlying_availability"
        if invalid_values:
            return "invalid_feature_values"
        if source is None:
            return "no_eligible_quote"
        if not missing_volume_allowed and (not finite(volume) or volume <= 0):
            return "volume_required"
        try:
            contract = parse_occ(row.get("symbol"))
        except ValueError:
            return "invalid_occ_symbol"
        if (contract.opt_type != row.get("opt_type")
                or expiry.astimezone(eastern()).date() != contract.expiry
                or any(character.isdigit() for character in contract.underlying)):
            return "invalid_or_adjusted_contract"
        return None


@dataclass(frozen=True)
class RiskLimits:
    initial_balance: float = RESEARCH.initial_balance
    max_trade_debit: float = RESEARCH.max_trade_debit
    max_premium_loss: float = RESEARCH.max_premium_loss
    max_daily_loss: float = RESEARCH.max_daily_loss
    contract_fee: float = RESEARCH.contract_fee
    fallback_slippage_pct: float = RESEARCH.fallback_slippage_pct
    max_quote_age: timedelta = RESEARCH.max_quote_age
    max_entry_delay: timedelta = RESEARCH.max_entry_delay

    def __post_init__(self):
        positive = (self.initial_balance, self.max_trade_debit, self.max_daily_loss)
        if not all(finite(value) and value > 0 for value in positive):
            raise ValueError("Starting balance, debit and daily loss caps must be positive and finite")
        if not finite(self.max_premium_loss) or not 0 < self.max_premium_loss <= self.max_trade_debit:
            raise ValueError("Premium loss limit must be positive and within the debit cap")
        if (not finite(self.contract_fee) or self.contract_fee < 0
                or not finite(self.fallback_slippage_pct) or not 0 < self.fallback_slippage_pct < 1):
            raise ValueError("Invalid fee or fallback slippage")
        if not timedelta(0) < self.max_entry_delay <= self.max_quote_age:
            raise ValueError("Require positive entry delay no greater than quote age")
