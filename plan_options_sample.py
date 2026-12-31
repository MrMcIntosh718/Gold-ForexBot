"""Plan the size and cost of a CBBO-1m options sample without network access."""

from argparse import ArgumentParser
from datetime import date, datetime, time, timezone
from decimal import Decimal, InvalidOperation
import json
import re

from enrich_options_greeks import BlackScholes
from options_rl_rules import MarketPolicy, RESEARCH, eastern, finite


CBBO_RECORD_BYTES = 80  # Databento DBN CbboMsg record width
GIB = 1024 ** 3
SAMPLE_BYTE_CAP = 64 * 1024 ** 2
DEFAULT_CBBO_USD_PER_GIB = Decimal("2.00")  # Previously observed OPRA catalog rate


def plan_sample(*, underlying, strikes, dates, expiry, spot, volatility,
                risk_free_rate, dividend_yield, minutes_per_day=390,
                usd_per_gib=DEFAULT_CBBO_USD_PER_GIB, available_credits=None):
    underlying = underlying.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z.]{0,5}", underlying):
        raise ValueError("Enter an unadjusted option root such as SPY")
    days = sorted(set(dates))
    if not 1 <= len(days) <= 5 or len(days) != len(dates) or any(d.weekday() >= 5 for d in days):
        raise ValueError("Provide one to five distinct regular trading dates, excluding holidays yourself")
    if type(minutes_per_day) is not int or not 1 <= minutes_per_day <= 390:
        raise ValueError("Minutes per day must be an integer from 1 through 390")
    if not all(finite(value) for value in (spot, volatility, risk_free_rate, dividend_yield)) or (
            spot <= 0 or volatility <= 0 or dividend_yield < 0):
        raise ValueError("Use positive spot and volatility, a finite rate, and nonnegative yield")
    try:
        strikes = sorted(set(Decimal(str(strike)) for strike in strikes))
        rate = Decimal(str(usd_per_gib))
        credits = None if available_credits is None else Decimal(str(available_credits))
    except InvalidOperation as error:
        raise ValueError("Strikes, price, and credits must be decimals") from error
    if (not strikes or not all(s.is_finite() and 0 < s <= Decimal("99999.999")
                              and s * 1000 == int(s * 1000) for s in strikes)):
        raise ValueError("Use positive listed strikes with at most three decimal places")
    if not rate.is_finite() or rate < 0 or (credits is not None and (not credits.is_finite() or credits < 0)):
        raise ValueError("Planning rate and available credits must be finite and nonnegative")

    close = datetime.combine(expiry, time(16), eastern())
    first = datetime.combine(days[0], time(9, 30), eastern())
    last = datetime.combine(days[-1], time(16), eastern())
    policy = MarketPolicy()
    if not all(policy.permits_expiry(ts, close) for ts in (first, last)):
        raise ValueError("Expiry must stay within 14–30 elapsed DTE throughout the planned window")
    elapsed = lambda ts: (close.astimezone(timezone.utc) - ts.astimezone(timezone.utc)).total_seconds() / 86400
    t = elapsed(first) / 365
    atm = min(range(len(strikes)), key=lambda i: abs(strikes[i] - Decimal(str(spot))))
    neighborhood = strikes[max(0, atm - 2):atm + 3]
    candidates = []
    for strike in neighborhood:
        for side in ("C", "P"):
            model = BlackScholes(float(spot), float(strike), t, float(risk_free_rate), float(dividend_yield), side)
            delta = model.greeks(float(volatility))["delta"]
            candidates.append({
                "contract": f"{underlying}{expiry:%y%m%d}{side}{int(strike * 1000):08d}",
                "side": side, "strike": float(strike), "modeled_delta": delta,
                "delta_in_band": RESEARCH.min_abs_delta <= abs(delta) <= RESEARCH.max_abs_delta,
                "modeled_premium": model.price(float(volatility)),
            })
    midpoint = (RESEARCH.min_abs_delta + RESEARCH.max_abs_delta) / 2
    pair = [min((row for row in candidates if row["side"] == side),
                key=lambda row: (not row["delta_in_band"], abs(abs(row["modeled_delta"]) - midpoint),
                                 row["strike"])) for side in ("C", "P")]

    def estimate(symbol_count):
        rows = len(days) * minutes_per_day * symbol_count
        size = rows * CBBO_RECORD_BYTES
        cost = Decimal(size) / GIB * rate
        return {"max_rows": rows, "estimated_billable_record_bytes": size,
                "estimated_credits_usd": str(cost), "within_64_mib": size <= SAMPLE_BYTE_CAP,
                "estimated_out_of_pocket_usd": None if credits is None else str(max(Decimal(0), cost - credits))}

    five_contract_ask_ceiling = (
        Decimal(str(RESEARCH.max_premium_loss)) / RESEARCH.min_contracts -
        2 * Decimal(str(RESEARCH.contract_fee))
    ) / RESEARCH.contract_multiplier
    return {
        "mode": "offline_estimate_only", "underlying": underlying, "schema": "CBBO-1m",
        "dates": [d.isoformat() for d in days], "expiry": expiry.isoformat(), "expiry_cutoff_assumed_et": "16:00",
        "elapsed_dte_range": [elapsed(last), elapsed(first)], "minutes_per_day": minutes_per_day,
        "model_as_of": first.isoformat(), "spot_input": float(spot), "volatility_input": float(volatility),
        "risk_free_rate": float(risk_free_rate), "dividend_yield": float(dividend_yield),
        "atm_strike": float(strikes[atm]), "candidates": candidates, "suggested_pair": pair,
        "both_modeled_deltas_in_band": all(row["delta_in_band"] for row in pair),
        "pair_quote_estimate": estimate(len(pair)), "full_neighborhood_quote_estimate": estimate(len(candidates)),
        "planning_usd_per_gib": str(rate), "available_credits_usd_assumed": None if credits is None else str(credits),
        "record_bytes": CBBO_RECORD_BYTES, "max_sample_bytes": SAMPLE_BYTE_CAP,
        "five_contract_ask_ceiling": str(five_contract_ask_ceiling), "eligibility": "not_evaluated",
        "limitations": [
            "Selected from supplied strikes. Contract listings, quotes, and prices are not queried.",
            "Actual count can be lower. Estimates exclude headers, other schemas, and transport encoding.",
            "CBBO interval time and last trade time do not verify the underlying quote event's age.",
            "Quote freshness, observed option volume, actual ask and displayed size, and probability need separate evidence.",
        ],
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--underlying", required=True)
    parser.add_argument("--strikes", nargs="+", required=True, type=Decimal)
    parser.add_argument("--dates", nargs="+", required=True, type=date.fromisoformat)
    parser.add_argument("--expiry", required=True, type=date.fromisoformat)
    parser.add_argument("--spot", required=True, type=float)
    parser.add_argument("--volatility", required=True, type=float)
    parser.add_argument("--risk-free-rate", required=True, type=float)
    parser.add_argument("--dividend-yield", required=True, type=float)
    parser.add_argument("--minutes-per-day", default=390, type=int)
    parser.add_argument("--usd-per-gib", default=DEFAULT_CBBO_USD_PER_GIB, type=Decimal)
    parser.add_argument("--available-credits", type=Decimal)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(plan_sample(**vars(args)), indent=2, allow_nan=False))
    except (TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
