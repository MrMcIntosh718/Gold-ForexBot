# Options RL Addendum (shared by Danavan 2026-12-26)

## Verified against his actual setup
- Robinhood MCP connector Muse uses already exposes: get_option_chains,
  get_option_instruments, get_option_historicals, get_option_positions,
  review_option_order, cancel_option_order. So chain discovery + Greeks
  quotes + single-leg order flow are real in his connected account.
- Single-leg only for agents fits Danavan's own style anyway: 5-10 contracts,
  ~$250-300 total, >=28-30% est. chance of profit, small max loss.
  Long calls/puts cap max loss at premium paid. Spreads were never his plan.
- Keep lanes separate: Robinhood options lane != ForexGoldBot OANDA lane !=
  dividend holds (F, KO). Bot paper-trades first, always.

## Design that is right
- Policy action (Flat / Buy Call / Buy Put) + deterministic contract selector
  outside the neural net. Never let RL pick from 500 raw contracts.
- Observation adds IV rank, DTE, bid-ask spread % to stationary features.
- Selector profile example: 0.40-0.50 delta, spread <5% of mid;
  14-30 DTE swing fits his budget/odds better than 0DTE.
- Reward subtracts full spread slippage on entry AND exit.
- Data: Alpaca historical options bars (free tier, liquid names) +
  Black-Scholes reconstruction from underlying bars as filler;
  validate on real OPRA chains. Dukascopy for forex.
- Ingestion: Polars + Hive-partitioned Parquet (symbol/year/month),
  Float32, scan_parquet lazy reads. Right call for 16 GB RAM.

## Watch-outs / fixes before building
1. 0DTE SPY/QQQ vs his rules: 0DTE premium decays in hours; 5-10 contracts
   under $250 at >=28% odds is hard there. Start 14-30 DTE swing on liquid
   names (his NIO/Ford watchlist style), intraday later if ever.
2. PDT: he was hit before. Cash account avoids PDT but settlement locks
   funds; margin needs $25k. Bot must respect account type - check first.
3. Alpaca free options data is delayed/limited vs OPRA real-time;
   fine for training, not for live signals. Live quotes via Robinhood MCP.
4. Ingestion script issues to fix when saving as ingest_parquet_lake.py:
   - DATA_LAKE_ROOT default E:/ - he has no E: data drive confirmed;
     point at I: (Games-1TB) or D:, NOT C: (9.12 GB free 2026-12-26).
   - pl.from_pandas defeats "zero-pandas" claim; acceptable, just know
     pandas is in the loop and RAM spikes on big pulls - chunk by month.
   - Dukascopy tick pulls for a full week EURUSD are huge; start with
     hourly candles, ticks only for final validation.
   - write_parquet partition overwrite_or_ignore can silently duplicate
     rows on re-runs; dedupe on (symbol, timestamp) before writing.
   - .env holds Alpaca keys - keep out of GitHub repo, .gitignore it.
5. Greeks in observation: use Robinhood live Greeks for execution;
   training Greeks from Black-Scholes are approximations - label them so.

## Build order (unchanged principle: data first, RL fifth)
1. Alpaca free account + keys in .env (never in chat/repo).
2. Ingest 1 month SPY/QQQ stocks + a few option contracts; verify Parquet.
3. Contract selector as plain Python rules; test against Robinhood chains
   read-only (review_option_order, no placement).
4. OptionsTradingEnv with spread slippage + theta decay in reward.
5. Paper trade (Alpaca paper / Robinhood review-only) 2-4 weeks.
6. Only then consider live single-leg, within his $250 / 5-10 contract rules,
   each order confirmed by Danavan.
