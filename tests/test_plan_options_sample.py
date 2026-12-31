from datetime import date, timedelta
from decimal import Decimal

import pytest

from plan_options_sample import plan_sample


DAYS = [date(2026, 1, 5) + timedelta(days=i) for i in range(5)]
BASELINE = dict(underlying="SPY", strikes=[94, 96, 98, 100, 101, 102, 103, 104],
                dates=DAYS, expiry=date(2026, 1, 23), spot=100, volatility=.20,
                risk_free_rate=.02, dividend_yield=.01)


def test_atm_neighbor_selection_and_billing_budget():
    plan = plan_sample(**BASELINE, available_credits=Decimal("125"))
    assert plan["atm_strike"] == 100
    assert {row["strike"] for row in plan["candidates"]} == {96, 98, 100, 101, 102}
    assert [row["side"] for row in plan["suggested_pair"]] == ["C", "P"]
    assert plan["both_modeled_deltas_in_band"]
    quote = plan["pair_quote_estimate"]
    assert quote["max_rows"] == 3900 and quote["estimated_billable_record_bytes"] == 312000
    assert quote["within_64_mib"] is True
    assert Decimal(quote["estimated_credits_usd"]) == Decimal(312000) / 1024**3 * 2
    assert Decimal(quote["estimated_out_of_pocket_usd"]) == 0
    assert plan["five_contract_ask_ceiling"] == "0.1992" and plan["eligibility"] == "not_evaluated"


def test_partial_scope_rejects_outside_locked_dte_and_leaves_missing_credit_unknown():
    with pytest.raises(ValueError, match="14–30 elapsed DTE"):
        plan_sample(**{**BASELINE, "expiry": date(2026, 1, 22)})
    plan = plan_sample(**BASELINE, minutes_per_day=40)
    assert plan["pair_quote_estimate"]["max_rows"] == 400
    assert plan["pair_quote_estimate"]["estimated_out_of_pocket_usd"] is None
    assert any("quote event's age" in note for note in plan["limitations"])
