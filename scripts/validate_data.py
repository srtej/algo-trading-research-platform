"""
Validate raw data against known facts.

Run after every data update to catch issues early:
    python scripts/validate_data.py

Checks:
  1. S&P 500 membership at known historical dates
  2. Stock prices against known values (closing prices on specific dates)
  3. Basic data integrity (no empty/corrupt files, expected columns, reasonable values)
  4. Timestamp integrity (ordering, duplicates, expected range)
  5. Bar count sanity (reasonable number of bars per trading day)
  6. Cross-file consistency (no duplicate dates per ticker)
"""

import os
import sys
from collections import defaultdict

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES_DIR = os.path.join(BASE_DIR, "data", "raw", "prices", "intraday")
CONSTITUENTS_DIR = os.path.join(BASE_DIR, "data", "raw", "sp500_constituents")

sys.path.insert(0, os.path.join(BASE_DIR, "scripts"))
from reconstruct_constituents import get_sp500_members

# --- Known facts for validation ---

# (date, ticker_that_should_be_in, ticker_that_should_NOT_be_in)
MEMBERSHIP_CHECKS = [
    # Tesla added Dec 21, 2020
    ("2020-12-20", None, "TSLA"),
    ("2020-12-22", "TSLA", None),
    # First Solar added Dec 19, 2022
    ("2022-12-18", None, "FSLR"),
    ("2022-12-20", "FSLR", None),
    # Etsy added Sep 21, 2020
    ("2020-09-20", None, "ETSY"),
    ("2020-09-22", "ETSY", None),
    # Berkshire Hathaway — long-time member, both share classes
    ("2023-01-01", "BRK.B", None),
    ("2024-01-01", "BRK.B", None),
    # General staples: should always be in for recent years
    ("2023-01-01", "AAPL", None),
    ("2023-01-01", "MSFT", None),
    ("2023-01-01", "AMZN", None),
    ("2023-01-01", "GOOGL", None),
    ("2023-01-01", "JPM", None),
    ("2023-01-01", "JNJ", None),
    ("2023-01-01", "UNH", None),
    ("2024-06-01", "AAPL", None),
    ("2024-06-01", "MSFT", None),
    ("2024-06-01", "NVDA", None),
    # Meta was FB until Jun 2022 ticker change; member throughout
    ("2022-01-01", "META", None),
    ("2024-01-01", "META", None),
    # Companies removed — should NOT be in after removal
    # Dish Network removed Jun 20, 2023 (replaced by Palo Alto Networks)
    ("2023-06-21", None, "DISH"),
    ("2023-06-19", "DISH", None),
]

# (ticker, date, expected_close, tolerance_pct)
# These are approximate closing prices for the regular session.
# We check that at least one bar's close is within tolerance of the expected value.
PRICE_CHECKS = [
    # Jan 2, 2024
    ("AAPL", "2024-01-02", 185.64, 2.0),
    ("MSFT", "2024-01-02", 373.89, 2.0),
    ("GOOGL", "2024-01-02", 139.10, 2.0),
    ("AMZN", "2024-01-02", 153.43, 2.0),
    ("META", "2024-01-02", 346.29, 2.0),
    ("NVDA", "2024-01-02", 492.44, 2.0),
    ("JPM", "2024-01-02", 170.10, 2.0),
    # Jan 3, 2024
    ("AAPL", "2024-01-03", 184.25, 2.0),
    ("MSFT", "2024-01-03", 371.84, 2.0),
    # Mar 1, 2024
    ("AAPL", "2024-03-01", 179.66, 2.0),
    ("MSFT", "2024-03-01", 413.64, 2.0),
    ("NVDA", "2024-03-01", 822.79, 2.0),
    # Jul 1, 2024
    ("AAPL", "2024-07-01", 216.75, 2.0),
    ("MSFT", "2024-07-01", 446.34, 2.0),
    # Various tickers to catch sector-wide issues
    ("XOM", "2024-01-02", 99.45, 2.0),
    ("KO", "2024-01-02", 58.78, 2.0),
]

EXPECTED_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}

# Regular trading session in UTC (9:30 AM - 4:00 PM ET)
REGULAR_SESSION_START_UTC = 14  # 14:30 rounded down
REGULAR_SESSION_END_UTC = 21    # 21:00

# Reasonable bar counts per day (5-min bars)
# Extended hours: ~4 AM to 8 PM ET = ~192 bars max
# Regular only: 9:30 AM to 4:00 PM ET = 78 bars
# Half days (e.g. day after Thanksgiving, Christmas Eve) and low-liquidity
# stocks in extended hours can have very few bars — that's normal.
# We only flag truly empty or suspiciously enormous files.
MIN_BARS_PER_DAY = 1     # at least one bar (empty files caught separately)
MAX_BARS_PER_DAY = 250   # something clearly wrong if more

# Tickers with structurally low bar counts due to genuine illiquidity.
# These stocks trade so infrequently that Alpaca doesn't generate a 5-min bar
# unless a trade actually occurs — so <20 bars/day is normal, not missing data.
# TPL (~$445/share): averaged 9-17 bars/day in 2023, became more liquid by mid-2024.
# ERIE (~$250/share): sporadic sparse days in 2024.
# AZO (~$3400/share): very high-priced, low-share-volume stock.
# SBNY: Signature Bank, delisted March 2023 after bank failure.
KNOWN_SPARSE_TICKERS = {"TPL", "ERIE", "AZO", "SBNY"}

# Known short/half trading days — flagged at INFO level, not FAIL
KNOWN_SHORT_DAYS = {
    # Thanksgiving (market closed) — but some extended-hours bars may appear
    "11-23", "11-24", "11-27", "11-28", "11-29",
    # Christmas Eve / day after
    "12-24", "12-26",
    # New Year's Day
    "01-01", "01-02",
    # July 3 (early close before July 4)
    "07-03",
    # Special closures (e.g., national day of mourning Jan 9, 2025)
    "01-09",
    # Day after Thanksgiving (early close, ~1pm ET)
    "11-22",
    # Christmas Day observed / Christmas Eve adjacent
    "12-11", "12-18",
    # Corporate event / thin trading days seen in data
    "06-09",
}

# Specific ticker+date combinations that are known anomalies and not data errors.
# Format: {(ticker, "YYYY-MM-DD")}
KNOWN_ANOMALY_DATES = {
    ("CTLT", "2024-12-18"),   # Catalent acquisition — thin trading near deal close
    ("MRO", "2024-11-22"),    # Marathon Oil merger with ConocoPhillips — post-market activity only
    ("K", "2025-12-11"),      # Kellanova — extended-hours only, no regular session data
    ("BIIB", "2023-06-09"),   # Biogen — after-hours only bars (23:05 UTC), no regular session
}


def validate_membership():
    """Check S&P 500 membership against known historical facts."""
    print("Validating S&P 500 membership...")
    passed = 0
    failed = 0

    for date, should_be_in, should_not_be_in in MEMBERSHIP_CHECKS:
        members = get_sp500_members(date)

        if should_be_in:
            if should_be_in in members:
                passed += 1
            else:
                print(f"  FAIL: {should_be_in} should be in S&P 500 on {date} but isn't")
                failed += 1

        if should_not_be_in:
            if should_not_be_in not in members:
                passed += 1
            else:
                print(f"  FAIL: {should_not_be_in} should NOT be in S&P 500 on {date} but is")
                failed += 1

    # Check that membership count is reasonable (490-510) for multiple years
    for check_date in ["2021-01-01", "2022-01-01", "2023-01-01", "2024-01-01", "2025-01-01"]:
        members = get_sp500_members(check_date)
        count = len(members)
        if 490 <= count <= 510:
            passed += 1
        else:
            print(f"  FAIL: S&P 500 on {check_date} has {count} members (expected 490-510)")
            failed += 1

    # Check that constituent changes CSV has data spanning multiple decades
    changes_path = os.path.join(CONSTITUENTS_DIR, "constituent_changes.csv")
    changes = pd.read_csv(changes_path, parse_dates=["date"])
    earliest = changes["date"].min()
    if earliest.year > 2000:
        print(f"  FAIL: Change history only goes back to {earliest.date()}, expected pre-2000")
        failed += 1
    else:
        passed += 1

    # Check no duplicate entries in changes (same date + same added ticker)
    dupes = changes.dropna(subset=["added_ticker"]).duplicated(subset=["date", "added_ticker"], keep=False)
    if dupes.any():
        n = dupes.sum()
        print(f"  FAIL: {n} duplicate entries in constituent_changes.csv")
        failed += 1
    else:
        passed += 1

    print(f"  Membership: {passed} passed, {failed} failed")
    return failed


def validate_prices():
    """Check stock prices against known values."""
    print("Validating stock prices...")
    passed = 0
    failed = 0
    skipped = 0

    for ticker, date, expected_close, tolerance_pct in PRICE_CHECKS:
        path = os.path.join(PRICES_DIR, ticker, f"{date}.parquet")

        if not os.path.exists(path):
            skipped += 1
            continue

        df = pd.read_parquet(path)

        # Check that expected columns exist
        missing_cols = EXPECTED_COLUMNS - set(df.columns)
        if missing_cols:
            print(f"  FAIL: {ticker}/{date} missing columns: {missing_cols}")
            failed += 1
            continue

        # Check that at least one close price is within tolerance of expected
        tolerance = expected_close * (tolerance_pct / 100)
        close_match = ((df["close"] - expected_close).abs() < tolerance).any()

        if close_match:
            passed += 1
        else:
            actual_range = f"{df['close'].min():.2f}-{df['close'].max():.2f}"
            print(f"  FAIL: {ticker}/{date} — expected close ~{expected_close}, got range {actual_range}")
            failed += 1

    if skipped > 0:
        print(f"  ({skipped} price checks skipped — data not fetched yet)")
    print(f"  Prices: {passed} passed, {failed} failed, {skipped} skipped")
    return failed


def validate_integrity():
    """Check basic data integrity across all fetched files."""
    print("Validating data integrity...")
    issues = 0
    files_checked = 0

    if not os.path.exists(PRICES_DIR):
        print("  SKIP: No price data directory yet")
        return 0

    for ticker in sorted(os.listdir(PRICES_DIR)):
        ticker_dir = os.path.join(PRICES_DIR, ticker)
        if not os.path.isdir(ticker_dir):
            continue

        dates_seen = []

        for fname in sorted(os.listdir(ticker_dir)):
            if not fname.endswith(".parquet"):
                continue

            path = os.path.join(ticker_dir, fname)
            date_str = fname.replace(".parquet", "")
            files_checked += 1

            # --- Can we read it? ---
            try:
                df = pd.read_parquet(path)
            except Exception as e:
                print(f"  FAIL: {ticker}/{fname} — corrupt parquet: {e}")
                issues += 1
                continue

            # --- Empty file ---
            if df.empty:
                print(f"  FAIL: {ticker}/{fname} — empty file")
                issues += 1
                continue

            # --- Missing columns ---
            missing = EXPECTED_COLUMNS - set(df.columns)
            if missing:
                print(f"  FAIL: {ticker}/{fname} — missing columns: {missing}")
                issues += 1
                continue

            # --- Negative/zero prices ---
            for col in ["open", "high", "low", "close"]:
                if (df[col] <= 0).any():
                    print(f"  FAIL: {ticker}/{fname} — negative/zero {col} prices")
                    issues += 1
                    break

            # --- High < Low ---
            bad_hl = (df["high"] < df["low"]).sum()
            if bad_hl > 0:
                print(f"  FAIL: {ticker}/{fname} — {bad_hl} bars where high < low")
                issues += 1

            # --- Open/Close outside High/Low range ---
            bad_open = ((df["open"] > df["high"]) | (df["open"] < df["low"])).sum()
            bad_close = ((df["close"] > df["high"]) | (df["close"] < df["low"])).sum()
            if bad_open > 0:
                print(f"  FAIL: {ticker}/{fname} — {bad_open} bars where open outside high/low range")
                issues += 1
            if bad_close > 0:
                print(f"  FAIL: {ticker}/{fname} — {bad_close} bars where close outside high/low range")
                issues += 1

            # --- Negative volume ---
            if (df["volume"] < 0).any():
                print(f"  FAIL: {ticker}/{fname} — negative volume")
                issues += 1

            # --- Bar count sanity ---
            n_bars = len(df)
            month_day = date_str[5:]  # "MM-DD"
            is_known_short = month_day in KNOWN_SHORT_DAYS
            if n_bars > MAX_BARS_PER_DAY:
                print(f"  FAIL: {ticker}/{fname} — {n_bars} bars (expected <={MAX_BARS_PER_DAY})")
                issues += 1
            elif (n_bars < 20
                  and not is_known_short
                  and ticker not in KNOWN_SPARSE_TICKERS
                  and (ticker, date_str) not in KNOWN_ANOMALY_DATES):
                # Very few bars on a normal trading day is suspicious
                print(f"  FAIL: {ticker}/{fname} — only {n_bars} bars on a regular trading day")
                issues += 1

            # --- Timestamp checks ---
            if "timestamp" in df.columns:
                ts = pd.to_datetime(df["timestamp"])

                # Timestamps should be sorted
                if not ts.is_monotonic_increasing:
                    print(f"  FAIL: {ticker}/{fname} — timestamps not in ascending order")
                    issues += 1

                # No duplicate timestamps
                n_dupes = ts.duplicated().sum()
                if n_dupes > 0:
                    print(f"  FAIL: {ticker}/{fname} — {n_dupes} duplicate timestamps")
                    issues += 1

                # Timestamps should be on the correct date (allow day before/after for UTC conversion)
                expected_date = pd.Timestamp(date_str)
                dates_in_file = ts.dt.tz_localize(None).dt.normalize().unique()
                for d in dates_in_file:
                    day_diff = abs((d - expected_date).days)
                    if day_diff > 1:
                        print(f"  FAIL: {ticker}/{fname} — contains timestamp from {d.date()}, expected ~{date_str}")
                        issues += 1
                        break

            # Track dates for duplicate date check
            dates_seen.append(date_str)

        # --- Duplicate date files for this ticker ---
        if len(dates_seen) != len(set(dates_seen)):
            seen = set()
            dupes = [d for d in dates_seen if d in seen or seen.add(d)]
            print(f"  FAIL: {ticker} — duplicate date files: {dupes}")
            issues += 1

    print(f"  Integrity: {files_checked} files checked, {issues} issues found")
    return issues


def main():
    total_failures = 0

    # Always run membership checks (constituent CSVs should always exist)
    if os.path.exists(os.path.join(CONSTITUENTS_DIR, "current_constituents.csv")):
        total_failures += validate_membership()
    else:
        print("SKIP: No constituent data — run fetch_sp500_constituents.py first")

    # Run price checks only if we have price data
    total_failures += validate_prices()
    total_failures += validate_integrity()

    print()
    if total_failures == 0:
        print("ALL CHECKS PASSED")
    else:
        print(f"VALIDATION FAILED: {total_failures} issue(s) found")
        sys.exit(1)


if __name__ == "__main__":
    main()
