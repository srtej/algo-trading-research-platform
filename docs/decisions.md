# Decision Log

Records key decisions and their rationale so they don't get re-debated in future sessions.

## 2026-04-04: 5-minute bar granularity
- **Decision**: Use 5-minute bars, not 1-minute or 15-minute
- **Why**: 78 bars per regular session — granular enough for momentum, mean reversion, and breakout strategies. 1-min would be ~5x more data with limited free history. 15-min (26 bars/day) is too coarse for opening range breakouts and VWAP strategies.

## 2026-04-04: Parquet over CSV for price storage
- **Decision**: Store intraday bars as parquet files, one file per ticker per day
- **Why**: ~5x smaller than CSV, faster reads, preserves dtypes (especially datetime). Per-ticker-per-day layout makes it easy to track fetch progress, resume interrupted downloads, and load specific date ranges.

## 2026-04-04: Alpaca as primary data source
- **Decision**: Use Alpaca (free tier) instead of yfinance or paid sources
- **Why**: 5+ years of historical 5-min data, free with account signup. yfinance only has 60 days of 5-min history. Paid sources (Polygon $29/mo) not needed at this stage.

## 2026-04-04: Store raw unadjusted prices
- **Decision**: No split/dividend adjustments at collection time
- **Why**: Different strategies may need different adjustment methods. Adjusting at analysis time preserves flexibility and keeps raw data as a clean source of truth.

## 2026-04-04: Include extended hours in raw data
- **Decision**: Raw data includes pre-market and after-hours bars, not just regular session
- **Why**: Pre-market gaps and after-hours moves are relevant for intraday strategies. Easier to filter down to regular hours in analysis than to re-fetch with extended hours later.

## 2026-04-04: Wikipedia for S&P 500 membership history
- **Decision**: Scrape Wikipedia for constituent changes rather than using a paid dataset
- **Why**: Free, well-maintained, covers changes back to ~1976. Sufficient for strategies testing recent years (2020+). May need cross-referencing with paid sources (Sharadar, Siblis) if testing pre-2000 strategies.

## 2026-04-04: Auto-validation after every fetch
- **Decision**: Validation runs automatically at the end of both fetch scripts, not as a separate manual step
- **Why**: User works in short sessions across days and shouldn't need to remember to validate. Baking it into the fetch scripts means it's impossible to skip. Checks membership against known facts, prices against known values, and scans for file corruption.

## 2026-04-04: 30-second timeout + 3 retries on API calls
- **Decision**: Each Alpaca API call has a 30-second timeout with up to 3 retries (2s, 4s backoff) before skipping
- **Why**: The initial fetcher had no timeout, causing it to hang indefinitely on slow/stuck API responses during large backfills. Failed requests are logged and skipped so one bad call doesn't block a multi-hour run.
