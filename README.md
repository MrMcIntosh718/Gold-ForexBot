# Gold ForexBot

## ForexGoldBot Options RL research

The offline entry points are `validate_options_sample.py` for an input audit,
`enrich_options_greeks.py` for local data, and `train_options_rl.py` for data
preparation and walk-forward evaluation.
Running the trainer file directly only prints the available entry points.
The copied [plans](docs/source), ingester, and risk guard are reference
material. The ingester can connect to market-data providers when run.
The risk guard is separate from this simulator. The research workflow
uses neither script. Data and synthetic test artifacts live on I:.

## Budget and execution

- The research defaults live in `options_rl_rules.py`. The budget starts at
  **$300** within the $250–$300 range. The entry debit cap is **$300**, the
  worst-case loss cap is **$100 per position**, and the daily loss cap is
  **$100**. Requested quantities are clamped to **5–10**. The simulator
  skips entries when fewer than five fit cash or any cap. Smaller debits are
  allowed. Explicit `RiskLimits` or `MarketPolicy` overrides appear in run
  output with both the default and active values. Quantity changes, fallback
  fills, and use of approximation opt-ins have separate execution events.
- Worst-case loss equals `contracts × (100 × entry premium + entry fee +
  exit fee reserve)`. The entry premium is the ask or the close plus the
  explicitly allowed fallback slippage. With five contracts and $0.04 per
  contract per side, the maximum entry premium is `($100 ÷ 5 − $0.08) ÷ 100`,
  or **$0.1992 per share**. Five contracts at a $0.20 ask cost $100.40 in the
  worst case and are blocked. The entry debit cap separately includes entry
  premium and entry fee. Cash must also cover the exit-fee reserve.
- The daily ledger uses the **America/New_York** date of realization. The
  amount committed against the limit is the realized net loss, floored at
  zero, plus the full worst-case reserve on the open position. Gains can
  offset realized losses. They never increase the allowance above $100.
  The reserve cannot be released by a better quote. Closing the position
  releases it and posts net PnL after costs. A new date starts a new ledger
  and any overnight position still carries its full reserve. At the limit,
  new entries are blocked and eligible exits remain available. The simulator
  permits one position at a time.
- A `Decision` must supply a finite estimated profit probability **strictly
  above 0.60** and at most 1 for a new position. A caller or separately fitted
  model supplies this estimate. It is uncalibrated until out-of-sample
  calibration exists. Delta and the realized win rate are different measures.
- Default entry selection uses **14–30 elapsed days to expiry, inclusive**, and absolute delta
  0.40–0.50. `allow_0dte=True` adds contracts expiring that New York calendar
  day. The final minute stays ineligible. The selector prefers valid observed
  quotes with higher volume, then delta nearest 0.45. Entry observed spread
  must be below 5% of the midpoint.
- A decision is made from the current snapshot. Entry fills on the selected
  contract's next observed tick, within one minute by default. It pays the
  observed ask. A later exit receives the observed bid. Default fees are
  $0.04 per contract per side. A missing or ineligible next entry quote cancels
  the entry attempt. An exit without an eligible quote remains open. Switching sides first exits the old
  position and requires a subsequent decision to enter the new side.
  Snapshot premiums and per-contract cost fields use the current ask or the
  flagged slippage-adjusted fallback. The later fill is checked again for
  affordability, probability, and quote quality.
- Research can opt into bars-only fills with `allow_close_fallback=True`.
  With no legitimate bid/ask and a bars-only `spread_unknown` row, the fill
  uses close plus 1.5% on entry and close less 1.5% on exit by default.
  Execution counters identify fallback fills. An invalid supplied quote
  can never trigger fallback.

## Market-data policy

The loader requires the flags and timestamps in
[the enrichment schema](OPTIONS_ENRICHMENT_SCHEMA.md). Rows with fatal
or unknown flags are excluded even if all their Greeks are stored. This
includes invalid, crossed or locked quotes, stale/missing or invalid
underlying data, prices below intrinsic, any IV failure, adjusted contracts,
expiry/near-expiry flags, and conflicting data. The loader checks the
underlying was already observable and no more than one minute old. Execution
rechecks the row for the specific contract and timestamp.

| Flag or input | Default | Explicit research options |
|---|---|---|
| `american_early_exercise_not_modeled`, `discrete_dividends_not_modeled` | Allowed. They describe the model on every enriched row. | Review around dividends and where early exercise matters. |
| `expiry_time_assumed` | Excluded. | `allow_assumed_expiry=True`. |
| `corporate_actions_unverified` | Excluded. | `allow_unverified_actions=True`. Adjusted contracts still fail. |
| `spread_unknown` | Excluded. | `allow_close_fallback=True`, with execution flagged and charged slippage. |
| Missing volume | `require_positive` excludes it. | `volume_policy="allow_missing_quotes"` admits null volume only on valid observed quotes. It leaves volume null. Zero or negative numeric volume is excluded. The enricher uses one flag for missing and invalid volume after normalizing those values to null. |

The loader returns rejection counts and observed flag counts. Its time grid
includes rejected ticks so a bad row cannot quietly extend the life of a
prior quote. Missing-side feature values are encoded as zeros with explicit
availability indicators in the observation. The simulator never forwards an
entry or exit price to a later tick.

Databento samples can have unverified deliverables and assumed expiry times.
The default loader reports both flag counts even when another flag is the
first rejection. It gives explicit opt-in suggestions, including on a run
with zero eligible rows. After reviewing the source, use
`prepare_options_rl_dataset(..., allow_unverified_actions=True)`. Add
`allow_assumed_expiry=True` only if you also accept the assumed cutoff.
The equivalent checker flags are `--allow-unverified-actions` and
`--allow-assumed-expiry`. Its report shows default and opted-in acceptance
separately. Adjusted contracts, quote quality, market filters, and risk
limits keep their existing checks.

An open position can be marked at its last eligible liquidation bid for up
to two minutes by default. After that, a missing quote is marked at zero and
flagged, while the position remains open. A fresh quote can revalue or close
it after the gap. This lets overnight holdings resume without inventing a
sale. At expiry, an unclosed position has zero recovery. There is no verified
expiration settlement series, so the simulator does not invent intrinsic
proceeds or model automatic exercise. At a fold boundary it uses a valid
current bid when present and otherwise writes off the position. Zero marks
and write-offs are separately counted. They are conservative valuations and
do not represent executed fills or observed market outcomes.

## Walk-forward verification

`evaluate_walk_forward(dataset, fit_policy, ...)` is the research evaluation
entry point. Supply a positive embargo, a training span, and a test span.
Risk limits default to the values above. It reuses expanding folds from
`options_walk_forward.py`.
Each fit callback receives only the purged historical training episode and
returns a frozen decision function. During evaluation that function receives
only the current `Snapshot`. Feature timing is bounded by a trailing
200-observation window plus the agent observation window and two minutes
for raw input bars. Keep any custom model fitting and scaling inside the
fit callback and use only its training data.

The fold closes outstanding positions at the last observed tick. Metrics
pool held-out trades for win rate, expectancy, trade count and approximate
block-bootstrap 95% intervals. Intervals are unavailable when there are too
few trades. All test folds share one research account. Cash, the equity
peak, and same-day realized PnL carry forward after each fold's position is
closed. Fold reports include beginning and ending cash and daily blocks
and breaches. Drawdown uses the carried equity peak across held-out folds.
The run also reports each New York date's net PnL and peak committed loss,
including open-position reserve. A sample with zero eligible contracts or
zero affordable entries is a valid finding. Keep the gates and report the
reason. This project uses synthetic samples. A win-rate claim requires
out-of-sample market evidence.

The core evaluator has no Gymnasium or PyTorch dependency. If available
later, the optional `as_gymnasium(estimate_probability)` adapter provides
Gymnasium spaces and obtains the probability from the injected estimator.
No model training occurs when importing or running the research entry point.

## Audit and calibrate profit estimates

Walk-forward evaluation returns `probability_entries` and can write them to
a new JSONL path supplied via `probability_log_path`. Pass
`probability_model_id` to identify the estimator or model version. Log files
belong on I:. Each filled entry records the original probability, contract,
decision timestamp, fill timestamp, and a SHA-256 digest of the decision
snapshot. The digest covers the little-endian float32 observation and the
canonical snapshot metadata available to the policy at that decision.
Standalone and training log entries carry no held-out designation. The
walk-forward test pass explicitly labels its pooled records out of sample.

The binary label is 1 for strictly positive net PnL and 0 for a loss or
break-even after fees, where both simulated fills used observed quotes.
Open positions, fallback fills, and unpriced write-offs keep a null label.
The diagnostic includes only filled, labeled held-out entries, so it assesses
the strategy's selected trades. It cannot establish calibration for rejected
signals or for live fills. Avoid combining different estimator IDs in one
report.

```powershell
py -3.11 -B .\options_probability_calibration.py 'I:\TradingData\research_run_01\probability_entries.jsonl' --bins 10 --output 'I:\TradingData\research_run_01\probability_calibration.json'
```

The report includes reliability bins, Brier score, natural-log loss, and
count-weighted expected calibration error. It shows unknown outcomes
separately and leaves metrics null when there are no labeled held-out trades.
Log loss clips probabilities at 1e-15 for numerical safety.
The gate remains **strictly above 0.60 on the raw, uncalibrated estimate**.
Before considering a calibrated gate, create and review an out-of-sample
calibration file for that estimator, then validate any proposed calibration
on a separate later holdout. This diagnostic file does not activate or fit a
calibrator.

## Design a sample offline

`plan_options_sample.py` takes supplied strikes, dates, spot, and modeling
assumptions. It checks 14–30 DTE across the date window, evaluates up to two
listed strikes on each side of ATM, and ranks one call and put by modeled
absolute delta. It shows whether both modeled deltas are in band and prices
a maximum minute-row count for CBBO-1m under the 64 MiB cap. The default rate
is a previously observed Databento OPRA planning rate. Override it with a
current verified rate when needed. Its software makes no API calls.

```powershell
py -3.11 -B .\plan_options_sample.py --underlying SPY --strikes 695 700 701 705 708 710 715 --dates 2026-12-14 2026-12-15 2026-12-16 2026-12-17 2026-12-18 --expiry 2027-01-08 --spot 703 --volatility 0.16 --risk-free-rate 0.04 --dividend-yield 0.012 --minutes-per-day 40
```

The example is a planning scenario. CBBO-1m supplies interval snapshots,
and its last-trade timestamp cannot verify the quote event's age. Credit
and byte estimates cover the quote records only. The validator still needs
actual option volume, quote-event freshness, and executable ask and size
evidence. The [cheap-underlying screener spec](docs/CHEAP_UNDERLYING_SCREEN.md)
includes a blank candidate table and the criteria for $7–$15 underlyings.

## Validate one local quote sample

Put `options_quotes.parquet` (or `options_quotes.csv`), `underlying_1m.parquet`
(or `underlying_1m.csv`), and `manifest.md` in
`I:\TradingData\options_sample\spy_5d`. Parquet takes precedence when both file
formats exist. Use an analogous folder for a different underlying. Supply five
consecutive regular trading dates, both calls and puts, at most 100,000 quote
rows, and at most 10,000 underlying rows.

| File | Required columns |
| --- | --- |
| Quotes | `timestamp_utc`, `occ_symbol`, `underlying_symbol`, `expiry_date`, `strike`, `option_type`, `bid`, `ask`, `bid_size`, `ask_size`, `volume`, `multiplier` |
| Underlying | `timestamp_utc`, `symbol`, `open`, `high`, `low`, `close`, `volume` |

Use UTC timestamps with `Z` or an explicit offset and dates in `YYYY-MM-DD`
format. Option type accepts `C` / `P` or `call` / `put`. Supply actual observed
volume. Leave it null if unavailable. Optional `open_interest`, `exchange`,
`quote_condition`, `trade_price`, and `trade_size` are allowed and do not change
the gate results. Two optional timestamps improve verification:

- `quote_event_timestamp_utc` is the timestamp of the source quote in a
  sampled snapshot. A snapshot without this field has unverified freshness.
  Use `event` in the manifest only when `timestamp_utc` is itself the
  timestamp of the observed quote event. The checker rejects quotes older
  than the simulator's two-minute limit and reports unknown freshness separately.
- `expiry_timestamp_utc` is the source-verified expiry cutoff for that
  contract. This overrides a uniform cutoff declared in the manifest.
  If there is no verified cutoff, enrichment flags its 4 p.m. New York
  assumption and default trainer rules exclude the row.

Use these `manifest.md` keys and replace the placeholders with sample facts.
Keep credentials and account details out of the file.

```text
Source: local data source and any relevant provenance
Underlying: actual symbol
Dates: five YYYY-MM-DD values separated by commas
Timezone: UTC
Underlying timestamp convention: bar_start or bar_end
Quote timestamp convention: event or snapshot
Corporate action status: standard, adjusted, or unknown
Dividend yield: annual decimal assumption or unknown
Risk free rate: annual decimal assumption
Missing minutes: coverage notes or none
Volume definition: how the observed option volume was measured, or unavailable
Multiplier: 100
Filters: upstream filters or none
```

Optional `Market closures: YYYY-MM-DD, ...` and `Early closes: YYYY-MM-DD=HH:MM, ...`
document local calendar exceptions in New York time. `Expiry cutoff: verified_16_et`
may be supplied only if the data provider verified 4 p.m. New York expiry for
every contract lacking its own cutoff. Omit it to use the flagged assumption.
The checker compares dates and coverage with this manifest without querying a
market calendar. It excludes all observations at a duplicate contract/minute or
underlying/minute key and reports coverage gaps.

```powershell
Set-Location -LiteralPath 'D:\Projects&Ideas\ForexGoldBot'
$env:PYTHONPATH = 'I:\TradingData\options_rl_test_deps'
py -3.11 -B .\validate_options_sample.py 'I:\TradingData\options_sample\spy_5d'
```

Each run writes `validation_report.md` and `validation_summary.json` to the
sample folder. Exit code `2` indicates missing, invalid, or blocked inputs.
Exit code `0` indicates an auditable sample, even if no rows clear the gates.
The report distinguishes trainer compatibility from sample execution checks
like verified quote age and observed ask size. Quantity checks use the $100
fresh-day allowance and displayed size. They do not simulate fills or daily
PnL. No probability is inferred from delta. A positive pre-probability count
leaves full eligibility undetermined. No rows surviving the observable
gates means zero fully eligible rows under this check.

## Run the synthetic tests

This command uses the already installed local research dependencies and a new
test directory on I:. The pinned file records the verified Windows Python
3.11 research setup.

```powershell
Set-Location -LiteralPath 'D:\Projects&Ideas\ForexGoldBot'
$env:PYTHONPATH = 'I:\TradingData\options_rl_test_deps'
$testRoot = Join-Path 'I:\TradingData' ('options_rl_synthetic_' + [guid]::NewGuid().ToString('N'))
py -3.11 -B -m pytest -q -rs -p no:cacheprovider --basetemp $testRoot
```
