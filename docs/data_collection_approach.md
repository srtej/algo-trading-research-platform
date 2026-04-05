# Data Collection Approach

## Objective

Collect clean, bias-free intraday price data for S&P 500 stocks to support backtesting of short-term (same-day) trading strategies.

## Bias Mitigation

### Survivorship Bias

The most common mistake in equity backtesting: using today's S&P 500 list to test historical strategies. This excludes companies that were removed (often after poor performance), inflating backtested returns.

**Our approach**: We reconstruct the S&P 500 membership for any historical date by:
1. Scraping the current constituent list from Wikipedia
2. Scraping all historical additions/removals (with dates) from Wikipedia
3. Replaying changes backwards to reconstruct the membership at any point in time

Example: If testing a strategy on Jan 2020 data, we use the Jan 2020 S&P 500 membership — which includes companies like Xerox and Macy's that were later removed.

**Limitation**: Wikipedia's change history may not be 100% complete, especially for changes before ~2000. For strategies requiring deeper history, consider cross-referencing with paid datasets (Sharadar, Siblis Research).

### Look-Ahead Bias

Price data is naturally free of look-ahead bias since we only use OHLCV bars as they occurred. However, care must be taken in strategy code to not use future bars for decisions.

### Data Quality

- We store raw data as received from the API, with no adjustments
- Split/dividend adjustments should be applied at strategy time, not collection time, so you can choose the right adjustment method for your strategy
- Missing data (holidays, halts, delistings) is logged but not fabricated

## Data Format

### Intraday Bars

- **Granularity**: 5-minute bars (~155-190 bars per day including extended hours)
- **Hours included**: Pre-market, regular session (9:30-16:00 ET), and after-hours. Timestamps are in UTC. Filter to 14:30-21:00 UTC for regular hours only.
- **Format**: Apache Parquet (compressed, fast reads, preserves dtypes)
- **Layout**: One file per ticker per day: `data/raw/prices/intraday/{TICKER}/{YYYY-MM-DD}.parquet`

Each parquet file contains:

| Column      | Type     | Description                        |
|-------------|----------|------------------------------------|
| timestamp   | datetime | Bar start time (UTC)               |
| open        | float64  | Opening price                      |
| high        | float64  | High price                         |
| low         | float64  | Low price                          |
| close       | float64  | Closing price                      |
| volume      | float64  | Share volume                       |
| vwap        | float64  | Volume-weighted average price      |
| trade_count | float64  | Number of trades in the bar        |

### S&P 500 Constituents

- `data/raw/sp500_constituents/current_constituents.csv` — current members with sector, date added, etc.
- `data/raw/sp500_constituents/constituent_changes.csv` — all historical additions/removals with dates (back to ~1976)

### Collection Log

- `data/raw/metadata/collection_log.csv` — every fetch attempt with timestamp, ticker, date, status (ok/no_data/error), and row count. Useful for auditing data completeness.

## Data Source

**Primary**: Alpaca Markets (free tier)
- Historical data going back 5+ years
- 5-minute bar resolution (includes extended hours)
- Requires free account at https://alpaca.markets
- Set `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` environment variables
- Rate limit: ~200 requests/minute (free tier)

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set up Alpaca API keys

```bash
# Create .env in project root (already gitignored)
echo 'export ALPACA_API_KEY="your-key"' > .env
echo 'export ALPACA_SECRET_KEY="your-secret"' >> .env
source .env
```

### 3. Fetch S&P 500 constituent data

```bash
python scripts/fetch_sp500_constituents.py
```

### 4. Fetch intraday prices

```bash
# Specific tickers
python scripts/fetch_intraday_prices.py --tickers AAPL MSFT --start 2024-01-02 --end 2024-01-31

# All S&P 500 members (as of the start date)
python scripts/fetch_intraday_prices.py --sp500 --start 2024-01-02 --end 2024-01-31

# Preview what will be fetched
python scripts/fetch_intraday_prices.py --sp500 --start 2024-01-02 --end 2024-01-31 --dry-run
```

### 5. Reconstruct historical membership

```bash
# As a CLI
python scripts/reconstruct_constituents.py 2023-06-15

# As a library from other scripts
from scripts.reconstruct_constituents import get_sp500_members
members = get_sp500_members("2023-06-15")  # returns set of tickers
```

## Periodic Updates

The fetcher supports incremental updates — it skips any ticker/date combination that already has a parquet file on disk. To keep data current:

### Daily/weekly update

```bash
source .env
# Re-fetch constituents to pick up any S&P 500 membership changes
python scripts/fetch_sp500_constituents.py

# Fetch prices from the last date you have through yesterday
python scripts/fetch_intraday_prices.py --sp500 --start 2026-03-01 --end 2026-04-04
```

The `--start` can overlap with existing data — already-fetched days are skipped automatically (costs nothing, no duplicate downloads).

### After S&P 500 rebalances

When companies are added/removed from the S&P 500, re-run `fetch_sp500_constituents.py` to update the constituent and changes CSVs. Then the `--sp500` flag in the price fetcher will automatically use the correct membership for each date.

## Data Validation

Validation runs automatically after every fetch (both `fetch_sp500_constituents.py` and `fetch_intraday_prices.py`). It checks:

- **Membership**: S&P 500 membership against known historical additions/removals (e.g., Tesla added Dec 21, 2020) and reasonable member counts (490-510)
- **Prices**: Closing prices for specific ticker/date pairs against known values (within 2% tolerance)
- **Integrity**: All parquet files scanned for corruption, missing columns, empty files, negative prices, and high < low anomalies

Can also be run standalone: `python scripts/validate_data.py`

If validation fails, it prints the specific failures and exits with a non-zero code.

## Raw Data Protection

The `data/raw/` directory is the **single source of truth**. All downstream code (strategies, analysis, notebooks) should treat it as **read-only**.

### Rules for downstream code

1. **Never write to `data/raw/`** from strategy or analysis code. Only the `scripts/fetch_*.py` scripts should write here.
2. **Never modify parquet files in place.** If you need transformed data (e.g., adjusted prices, filtered to regular hours, resampled to 15-min), write it to a separate directory like `data/processed/`.
3. **Read with pandas, don't shell out.** Use `pd.read_parquet()` — it's read-only by nature.

### Suggested directory layout for downstream work

```
data/
  raw/           # Source of truth — only fetch scripts write here
  processed/     # Derived datasets (adjusted prices, features, etc.)
  cache/         # Throwaway intermediates (safe to delete anytime)
```

### Git protection

- `data/raw/prices/` and `data/raw/metadata/` are gitignored (too large for git)
- `data/raw/sp500_constituents/` is tracked in git (small, useful reference)
- `.env` is gitignored (contains API keys)

### Recovering from corruption

If raw data is accidentally modified or deleted:
- **Parquet files**: Re-run the fetcher for the affected date range. It will re-download any missing files (but won't overwrite existing ones).
- **To force re-download**: Delete the specific parquet file(s), then re-run the fetcher.
- **Constituent CSVs**: Re-run `fetch_sp500_constituents.py` to regenerate from Wikipedia.
- **Collection log**: Append-only, but not critical — can be deleted and rebuilt by re-running fetches.

## Known Limitations

1. **Wikipedia change history** may be incomplete before ~2000
2. **Business day approximation**: The fetcher uses Mon-Fri as trading days, which includes market holidays. The API returns no data for holidays, and these are logged as `no_data` — not errors.
3. **No split/dividend adjustment**: Raw prices are stored as-is from the API. Apply adjustments at analysis time.
4. **Extended hours included**: Data includes pre-market and after-hours bars. Filter to 14:30-21:00 UTC for regular session only.
5. **Ticker symbol changes**: Some companies change tickers (e.g., FB → META). The historical data uses the ticker that was active at the time. Cross-referencing via CIK (in the constituents file) can help link these.
6. **Fetcher is append-only**: It won't overwrite existing files. If you suspect bad data for a specific day, delete the parquet file and re-fetch.
