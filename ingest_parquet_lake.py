"""Multi-asset ingestion: Alpaca stocks/options + Dukascopy forex -> Parquet lake.

Fixed version of the script Danavan shared 2026-12-26:
- Data root defaults to I:/TradingData (NOT C:, which had 9.12 GB free;
  override with DATA_LAKE_ROOT in .env).
- Dedupes on (symbol, timestamp) before writing so re-runs don't duplicate.
- Dukascopy defaults to hourly candles; tick pulls are opt-in (huge).
- Chunk pulls by month to protect 16 GB RAM (pandas is in the loop via
  alpaca-py's .df, so keep slices small).

Setup:
    pip install polars alpaca-py dukascopy-python python-dotenv pyarrow
    .env next to this script (never commit it):
        ALPACA_API_KEY=...
        ALPACA_SECRET_KEY=...
        DATA_LAKE_ROOT=I:/TradingData/parquet_catalog
"""

import os
from datetime import datetime, timezone
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

load_dotenv()

ALPACA_KEY = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET = os.getenv("ALPACA_SECRET_KEY", "")
LAKE_ROOT = Path(os.getenv("DATA_LAKE_ROOT", "I:/TradingData/parquet_catalog"))


def write_partitioned_parquet(df: pl.DataFrame, asset_class: str) -> None:
    """Dedupe, add year/month, write Hive-partitioned ZSTD Parquet."""
    if df.is_empty():
        print(f"[SKIP] Empty DataFrame for {asset_class}")
        return

    df = (
        df.unique(subset=["symbol", "timestamp"], keep="last")
        .sort(["symbol", "timestamp"])
        .with_columns(
            [
                pl.col("timestamp").dt.year().cast(pl.Int16).alias("year"),
                pl.col("timestamp").dt.month().cast(pl.Int8).alias("month"),
            ]
        )
    )

    target_dir = LAKE_ROOT / asset_class
    target_dir.mkdir(parents=True, exist_ok=True)

    df.write_parquet(
        target_dir,
        compression="zstd",
        compression_level=3,
        use_pyarrow=True,
        pyarrow_options={
            "partition_cols": ["symbol", "year", "month"],
            "existing_data_behavior": "overwrite_or_ignore",
        },
    )
    print(f"[OK] Wrote {df.height:,} rows to {target_dir}")


def ingest_alpaca_stocks(symbols: list[str], start: datetime, end: datetime) -> None:
    """1-minute U.S. stock bars from Alpaca -> stocks_1m partitions."""
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = StockHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
    req = StockBarsRequest(
        symbol_or_symbols=symbols, timeframe=TimeFrame.Minute, start=start, end=end
    )
    bars_df = client.get_stock_bars(req).df.reset_index()

    pl_df = (
        pl.from_pandas(bars_df)
        .select(
            [
                pl.col("symbol").cast(pl.Utf8),
                pl.col("timestamp").dt.replace_time_zone("UTC"),
                pl.col("open").cast(pl.Float32),
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
                pl.col("vwap").cast(pl.Float32),
            ]
        )
        .sort(["symbol", "timestamp"])
    )
    write_partitioned_parquet(pl_df, asset_class="stocks_1m")


def ingest_alpaca_options(
    contract_symbols: list[str], start: datetime, end: datetime
) -> None:
    """1-minute historical options bars (OPRA) from Alpaca -> options_1m.

    Contract symbols are OCC format: SYMBOL + YYMMDD + C/P + 8-digit strike,
    e.g. SPY260109C00600000.
    """
    from alpaca.data.historical import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = OptionHistoricalDataClient(ALPACA_KEY, ALPACA_SECRET)
    req = OptionBarsRequest(
        symbol_or_symbols=contract_symbols,
        timeframe=TimeFrame.Minute,
        start=start,
        end=end,
    )
    bars_df = client.get_option_bars(req).df.reset_index()

    pl_df = (
        pl.from_pandas(bars_df)
        .select(
            [
                pl.col("symbol").cast(pl.Utf8),
                pl.col("timestamp").dt.replace_time_zone("UTC"),
                pl.col("open").cast(pl.Float32),
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
                pl.col("trade_count").cast(pl.UInt32),
            ]
        )
        .sort(["symbol", "timestamp"])
    )
    write_partitioned_parquet(pl_df, asset_class="options_1m")


def ingest_dukascopy_candles(
    instrument: str, clean_symbol: str, start: datetime, end: datetime
) -> None:
    """Dukascopy hourly bid/ask candles -> forex_1h. Free, no API key.

    Start with candles; tick history for even one week is enormous.
    Switch to ticks only for final validation of a trained policy.
    """
    import dukascopy_python as duka

    raw = duka.fetch(
        instrument=instrument,
        interval=duka.INTERVAL_HOUR_1,
        offer_side=duka.OFFER_SIDE_BID,
        start=start,
        end=end,
    )
    pl_df = pl.from_pandas(raw.reset_index())
    if "timestamp" not in pl_df.columns:
        pl_df = pl_df.rename({pl_df.columns[0]: "timestamp"})

    pl_df = (
        pl_df.select(
            [
                pl.lit(clean_symbol).alias("symbol"),
                pl.col("timestamp").dt.replace_time_zone("UTC"),
                pl.col("open").cast(pl.Float32),
                pl.col("high").cast(pl.Float32),
                pl.col("low").cast(pl.Float32),
                pl.col("close").cast(pl.Float32),
                pl.col("volume").cast(pl.Float32),
            ]
        )
        .sort("timestamp")
    )
    write_partitioned_parquet(pl_df, asset_class="forex_1h")


def query_example() -> None:
    """Lazy scan: only reads matching partitions/columns from disk."""
    lazy = (
        pl.scan_parquet(str(LAKE_ROOT / "forex_1h/**/*.parquet"))
        .filter(
            (pl.col("symbol") == "EURUSD")
            & (pl.col("year") == 2026)
            & (pl.col("month") == 1)
        )
        .select(["timestamp", "close"])
    )
    print(lazy.collect().head())


if __name__ == "__main__":
    # Small first pull: one week. Widen month by month once verified.
    start_dt = datetime(2026, 1, 2, tzinfo=timezone.utc)
    end_dt = datetime(2026, 1, 9, tzinfo=timezone.utc)

    if ALPACA_KEY and ALPACA_SECRET:
        ingest_alpaca_stocks(["SPY", "QQQ", "NVDA"], start=start_dt, end=end_dt)
        ingest_alpaca_options(["SPY260109C00600000"], start=start_dt, end=end_dt)
    else:
        print("[INFO] Set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env first.")

    from dukascopy_python.instruments import INSTRUMENT_FX_MAJORS_EUR_USD

    ingest_dukascopy_candles(
        instrument=INSTRUMENT_FX_MAJORS_EUR_USD,
        clean_symbol="EURUSD",
        start=start_dt,
        end=end_dt,
    )
