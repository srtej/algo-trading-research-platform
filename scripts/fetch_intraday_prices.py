"""
Fetch 5-minute intraday OHLCV bars via Alpaca Market Data API.

Saves one parquet file per ticker per trading day to:
  data/raw/prices/intraday/{TICKER}/{YYYY-MM-DD}.parquet

Supports resuming — skips ticker/date combos that already exist on disk.
Logs progress to data/raw/metadata/collection_log.csv.

Environment variables required:
  ALPACA_API_KEY
  ALPACA_SECRET_KEY

Usage:
    # Fetch specific tickers for a date range
    python scripts/fetch_intraday_prices.py --tickers AAPL MSFT GOOGL --start 2024-01-02 --end 2024-01-05

    # Fetch all S&P 500 members (as of start date) for a date range
    python scripts/fetch_intraday_prices.py --sp500 --start 2024-01-02 --end 2024-01-05

    # Dry run to see what would be fetched
    python scripts/fetch_intraday_prices.py --sp500 --start 2024-01-02 --end 2024-01-05 --dry-run
"""

import argparse
import csv
import os
import signal
import time
from datetime import datetime, timedelta

import pandas as pd
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES_DIR = os.path.join(BASE_DIR, "data", "raw", "prices", "intraday")
LOG_PATH = os.path.join(BASE_DIR, "data", "raw", "metadata", "collection_log.csv")

# Alpaca free tier: 200 requests/min
REQUEST_DELAY = 0.35  # seconds between API calls
REQUEST_TIMEOUT = 30  # seconds before giving up on a single API call
MAX_RETRIES = 3       # retries per ticker/date before moving on


class TimeoutError(Exception):
    pass


def _timeout_handler(signum, frame):
    raise TimeoutError("API call timed out")


def get_client() -> StockHistoricalDataClient:
    api_key = os.environ.get("ALPACA_API_KEY")
    secret_key = os.environ.get("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise EnvironmentError(
            "Set ALPACA_API_KEY and ALPACA_SECRET_KEY environment variables. "
            "Sign up at https://alpaca.markets to get free API keys."
        )
    return StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)


def get_trading_days(start: str, end: str) -> list[str]:
    """Generate business days (Mon-Fri) between start and end dates.

    This is an approximation — it includes market holidays.
    The API will simply return no data for holidays, which we handle gracefully.
    """
    dates = pd.bdate_range(start=start, end=end)
    return [d.strftime("%Y-%m-%d") for d in dates]


def file_exists(ticker: str, date: str) -> bool:
    """Check if we already have data for this ticker/date."""
    path = os.path.join(PRICES_DIR, ticker, f"{date}.parquet")
    return os.path.exists(path)


def log_fetch(ticker: str, date: str, status: str, rows: int = 0):
    """Append a row to the collection log."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    write_header = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "ticker", "date", "status", "rows"])
        writer.writerow([datetime.now().isoformat(), ticker, date, status, rows])


def fetch_bars_for_day(
    client: StockHistoricalDataClient, ticker: str, date: str
) -> pd.DataFrame | None:
    """Fetch 5-minute bars for a single ticker on a single day.

    Returns a DataFrame or None if no data (holiday/delisted).
    """
    day_start = datetime.strptime(date, "%Y-%m-%d")
    day_end = day_start + timedelta(days=1)

    request = StockBarsRequest(
        symbol_or_symbols=ticker,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=day_start,
        end=day_end,
    )

    # Set a timeout so we don't hang forever on a slow response
    old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(REQUEST_TIMEOUT)
    try:
        bars = client.get_stock_bars(request)
        df = bars.df
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

    if df.empty:
        return None

    # Reset multi-index (symbol, timestamp) to flat columns
    df = df.reset_index()

    # Keep only the columns we need
    keep_cols = ["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"]
    available = [c for c in keep_cols if c in df.columns]
    df = df[available]

    return df


def save_bars(ticker: str, date: str, df: pd.DataFrame):
    """Save bars to a parquet file."""
    ticker_dir = os.path.join(PRICES_DIR, ticker)
    os.makedirs(ticker_dir, exist_ok=True)
    path = os.path.join(ticker_dir, f"{date}.parquet")
    df.to_parquet(path, index=False)


def fetch_tickers(tickers: list[str], start: str, end: str, dry_run: bool = False):
    """Fetch intraday data for a list of tickers over a date range."""
    trading_days = get_trading_days(start, end)
    total_combos = len(tickers) * len(trading_days)

    # Count what needs fetching
    to_fetch = []
    for ticker in tickers:
        for date in trading_days:
            if not file_exists(ticker, date):
                to_fetch.append((ticker, date))

    skipped = total_combos - len(to_fetch)
    print(f"Total ticker/date combos: {total_combos}")
    print(f"Already fetched (skipping): {skipped}")
    print(f"To fetch: {len(to_fetch)}")

    if dry_run:
        print("\n[DRY RUN] Would fetch:")
        for ticker, date in to_fetch[:20]:
            print(f"  {ticker} / {date}")
        if len(to_fetch) > 20:
            print(f"  ... and {len(to_fetch) - 20} more")
        return

    if not to_fetch:
        print("Nothing to fetch — all data already exists.")
        return

    client = get_client()
    fetched = 0
    errors = 0

    for ticker, date in to_fetch:
        fetched += 1
        success = False

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                df = fetch_bars_for_day(client, ticker, date)
                if df is not None and not df.empty:
                    save_bars(ticker, date, df)
                    log_fetch(ticker, date, "ok", len(df))
                    print(f"  [{fetched}/{len(to_fetch)}] {ticker} {date}: {len(df)} bars")
                else:
                    log_fetch(ticker, date, "no_data", 0)
                    print(f"  [{fetched}/{len(to_fetch)}] {ticker} {date}: no data (holiday/delisted?)")
                success = True
                break
            except Exception as e:
                if attempt < MAX_RETRIES:
                    wait = attempt * 2  # backoff: 2s, 4s
                    print(f"  [{fetched}/{len(to_fetch)}] {ticker} {date}: retry {attempt}/{MAX_RETRIES} ({e}), waiting {wait}s...")
                    time.sleep(wait)
                else:
                    errors += 1
                    log_fetch(ticker, date, f"error: {e}", 0)
                    print(f"  [{fetched}/{len(to_fetch)}] {ticker} {date}: FAILED after {MAX_RETRIES} attempts - {e}")

        time.sleep(REQUEST_DELAY)

    print(f"\nDone. Fetched: {fetched - errors}, Errors: {errors}, Skipped: {skipped}")


def main():
    parser = argparse.ArgumentParser(description="Fetch 5-min intraday bars via Alpaca")
    parser.add_argument("--tickers", nargs="+", help="List of ticker symbols")
    parser.add_argument("--sp500", action="store_true", help="Fetch all S&P 500 members as of --start date")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be fetched without fetching")
    args = parser.parse_args()

    if args.sp500:
        from reconstruct_constituents import get_sp500_members
        tickers = sorted(get_sp500_members(args.start))
        print(f"Using S&P 500 members as of {args.start}: {len(tickers)} tickers")
    elif args.tickers:
        tickers = args.tickers
    else:
        parser.error("Provide --tickers or --sp500")

    fetch_tickers(tickers, args.start, args.end, dry_run=args.dry_run)

    if not args.dry_run:
        print("\nRunning validation...")
        from validate_data import main as validate
        validate()


if __name__ == "__main__":
    main()
