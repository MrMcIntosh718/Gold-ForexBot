# Cheap-underlying options research screen

Use approved local historical data to find liquid U.S. underlyings priced
from **$7 through $15** at the observation time. Record the source and time
of every price, quote, volume, corporate-action status, and expiry cutoff.
No candidates have been screened in this template.

1. Start with unadjusted stocks or ETFs with a point-in-time spot of $7–$15.
   Use the previous 20 completed sessions and start with a median daily
   volume of at least **1 million shares** and median dollar volume of
   at least **$10 million**. These are initial liquidity screens for the
   underlying. Record both values and the source coverage.
2. Use only standard 100-share contracts with **14–30 elapsed DTE**. Check
   up to two available strikes on either side of ATM. The eligible absolute
   delta range is **0.40–0.50 inclusive**. Retain the quote-derived delta and
   its model assumptions.
3. Require observed, recent bid/ask quotes, a spread **below 5% of midpoint**,
   and positive observed option volume. Keep displayed ask size separate from
   traded volume. A valid row needs at least five contracts at the ask for the
   sample quantity check. Missing quotes, size, or volume need an explicit
   recorded reason. Follow the trainer's documented research opt-in rules
   for unverified deliverables and expiry cutoffs.
4. Check the **$0.1992 ask ceiling** for five contracts with the current $0.04
   per-contract fee per side. Fill five to ten with the same cash, $300 debit,
   $100 worst-case trade loss, and $100 daily-loss limits used in the simulator.
   The ask must account for any permitted adverse slippage. Displayed size
   and current ask are evidence of feasibility at the observed time.
5. Require a point-in-time estimated profit probability **strictly above 60%**
   for an entry, and mark it uncalibrated until there is separately reviewed
   out-of-sample calibration evidence. A blank probability field leaves
   final eligibility undetermined after the observable gates.

## Candidate table template

| Underlying | Observation UTC and source | Spot | 20-session median shares / dollars per day | OCC symbol | Side | Expiry ET / DTE | Abs delta | Bid / ask | Spread % | Ask size | Observed option volume | Five-contract worst-case loss | Qty feasible | Profit estimate and status | First gate or pending evidence |
| --- | --- | ---: | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| | | | | | | | | | | | | | | | |

Use the estimate-only planner for byte and credit budgeting before any data
request. Zero surviving candidates is a valid screening result.
