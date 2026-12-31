# Options RL enrichment

Danavan McIntosh's offline research lane. The project starts at
`D:\Projects&Ideas\ForexGoldBot`. Source references are archived under `docs/source` and the originals are in Downloads.
Keep the data on `I:\TradingData`. The enricher reads local files and has no secret
or account setup.

## Source contract and mismatches

| Source | Input to enrichment | Other fields in the saved ingester |
|---|---|---|
| `options_1m` | `symbol` (OCC), UTC `timestamp`, `close`, `volume` | `open`, `high`, `low`, `trade_count` |
| `stocks_1m` | `symbol` (underlying), UTC `timestamp`, `close` | `open`, `high`, `low`, `volume`, `vwap` |
| Optional quote observations | `symbol`, UTC `timestamp`, both `bid` and `ask`, actual bar `volume` if available | Optional `close`, `expiry_timestamp`, `corporate_action_status` |

The ingester stores prices and volume as Float32 and partitions by
`symbol/year/month`. The CLI accepts one local Parquet file or a directory
of Parquet partitions per input. Select small batches before running. The
current CLI collects each selected batch in memory. The source ingester's
append-style writes can repeat rows across runs. Enrichment collapses
identical option observations and flags conflicting duplicates. Conflicting
underlying closes at one timestamp invalidate that observation.

Supply a continuously compounded annual risk-free rate and a continuous annual
dividend yield in decimals, using assumptions available at the observation
time. The CLI applies one rate/yield pair to the batch. Run one underlying
per batch when yields differ. Supply `unknown` to flag unknown yield and
leave model values null. A supplied zero is a zero-yield assumption.

Both input conventions default to `bar_start`, which advances a one-minute bar
to its end before making the close available. Use `available` for finalized
close timestamps or quote snapshots. Pre-sample quote snapshots once per
contract per minute for the current one-minute trainer. Do not assign an
end-of-minute snapshot to an earlier time. The underlying join only takes
the latest observation available at or before the option timestamp and
allows at most 60 seconds of lag by default. Historical data can include later
revisions. Use point-in-time vintages when available for realistic replay.
[Alpaca bar timestamps](https://docs.alpaca.markets/us/docs/market-data-faq)

## Output available to the trainer

The CLI makes a new `options_enriched_1m/year=YYYY/month=MM/part-0.parquet`
dataset under the specified lake root. The timestamp determines the UTC
partition. Rows with invalid timestamps are kept in diagnostic partition
`year=0/month=00`. `symbol` remains a column, which keeps a small run from
creating a separate file for every strike. The writer stages the dataset on
the same drive and publishes it after all partitions are written. Use a fresh
lake root on reruns. A failed write can leave a uniquely named staging folder.

| Columns | Type and meaning |
|---|---|
| `underlying`, `symbol`, `opt_type` | String. OCC root, canonical contract ID, and `C` or `P`. |
| `timestamp` | UTC timestamp with microsecond precision. When the option input is available. |
| `close`, `volume` | Float64. Option premium in USD per share, and observed contracts traded in the bar. The premium is the quote midpoint if a valid quote was supplied, otherwise the close of a bars-only observation. Missing volume stays null. |
| `underlying_close` | Float64. Matched observed stock/ETF price in USD per share. |
| `tte_years` | Float64. Seconds to expiry divided by a 365-day year, floored at zero. |
| `iv`, `delta`, `gamma`, `theta`, `vega` | Float64. Annual IV as a decimal, sensitivity to a USD spot move, change in delta per USD spot move, USD/share per calendar day, and USD/share per one IV percentage point. |
| `year`, `month` | Integer Hive partition columns. |
| `expiry`, `strike`, `expiry_timestamp` | Date, Float64 USD/share, and UTC timestamp. OCC dates use 2000–2099. Expiry defaults to 4 p.m. New York time and is flagged. Supply an aware override dated on expiry in New York for early closes or special cutoffs. |
| `source_timestamp`, `underlying_timestamp`, `underlying_age_seconds` | Two UTC timestamps and Float64 seconds, recording the join provenance. |
| `bid`, `ask`, `trade_close`, `spread_pct` | Nullable Float64. Observed values per share and spread as a fraction of the quote midpoint. |
| `moneyness`, `intrinsic`, `extrinsic`, `bs_price`, `rho` | Float64. Spot ÷ strike, immediate exercise value, premium less intrinsic, model price at solved IV, and USD/share per one interest-rate percentage point. |
| `risk_free_rate`, `dividend_yield` | Float64 annual decimals. |
| `price_source`, `greeks_model`, `quality_flags` | Strings and a list of strings. Premium source `quote_mid` or `trade_close`, model `synthetic_european_black_scholes`, and row diagnostics. |

The loader requires timestamp and expiry provenance, bid/ask and price source,
volume, IV, delta, theta, and `quality_flags`, along with the partition and
contract identifiers. It builds nine per-tick features. Gamma and vega stay
in the enriched dataset. The trainer also requires `close > 0.05`. See the
[research data-quality policy](README.md#market-data-policy) for exclusions
and explicit opt-ins for quote observations with null volume or unverified
approximations. Hive parsing lets the wildcard scan see year and month.

## Data quality and pricing limits

- Invalid, incomplete, crossed, or locked quotes are flagged and block
  pricing. A supplied bad quote never gets replaced by a trade close.
  Bars-only pricing is flagged `spread_unknown`. No synthetic spread is
  supplied by the enricher.
- Invalid timestamps or contracts, missing/stale/invalid underlying prices,
  expired observations, and observations within 60 seconds of expiry leave
  IV and Greeks null. The same applies when the price is below immediate
  exercise value, outside European bounds, too close to a price bound for a
  meaningful IV, beyond the 800% annual IV search limit, or numerically
  unsuitable for inversion.
- Set `corporate_action_status` to `standard` only when the contract deliverable
  and unadjusted underlying series match. Set `adjusted` for nonstandard
  contracts. Adjusted contracts and roots containing digits are excluded.
  Missing/unknown status is flagged `corporate_actions_unverified`. Unknown
  corporate actions can leave apparent price jumps. For research uses where
  that matters, review or filter those flags before preparing the dataset.
- Black-Scholes models European exercise and continuous yield. Standard U.S.
  equity and ETF options generally allow early exercise. The approximation
  may be particularly poor around ex-dividend dates and for deep in-the-money
  puts. It does not infer discrete distributions or adjust contract deliverables.
  [OCC equity options](https://www.theocc.com/clearance-and-settlement/clearing/equity-options-product-specifications)
  [OCC ETF options](https://www.theocc.com/clearance-and-settlement/clearing/etf-options)

## Small, local research run

Example paths and assumptions below are placeholders for a reviewed local batch.
The output folder must be unused. Python 3.11 with Polars writes Parquet.
The trainer dataset loader also needs NumPy. Windows needs IANA timezone data
available to Python. An optional Gymnasium adapter is described in the project README.

```powershell
Set-Location -LiteralPath 'D:\Projects&Ideas\ForexGoldBot'
$env:PYTHONPATH = 'I:\TradingData\options_rl_test_deps'
py -3.11 -B .\enrich_options_greeks.py --options 'I:\TradingData\input_sample\options_1m' --underlying 'I:\TradingData\input_sample\stocks_1m' --lake-root 'I:\TradingData\research_run_01' --risk-free-rate 0.02 --dividend-yield 0.01
py -3.11 -B -c "from train_options_rl import prepare_options_rl_dataset as load; x = load('SPY', 2026, 1, min_dte=14, lake_root='I:/TradingData/research_run_01'); print(x['features'].shape)"
```

The example loader uses conservative defaults. A local sample needs verified
contract status, explicit expiry, an observed valid quote, and positive volume
unless the caller selects the corresponding research allowance. Consult the
[offline trainer and evaluation guide](README.md) for the budget limits,
profit-estimate gate, stale/expiry valuation, and purged walk-forward entry
point.