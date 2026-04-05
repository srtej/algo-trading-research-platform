"""
Validate raw data against known facts.

Run after every data update to catch issues early:
    python scripts/validate_data.py

Checks:
  1. S&P 500 membership at known historical dates
  2. Stock prices against known values (closing prices on specific dates)
  3. Basic data integrity (no empty files, expected columns, reasonable values)
"""

import os
import sys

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
    # Meta was FB until Jun 9, 2022 ticker change; but was a member throughout
    ("2022-01-01", "META", None),
    # First Solar added Dec 19, 2022
    ("2022-12-18", None, "FSLR"),
    ("2022-12-20", "FSLR", None),
    # General staples: Apple, Microsoft should always be in for recent years
    ("2023-01-01", "AAPL", None),
    ("2023-01-01", "MSFT", None),
    ("2024-06-01", "AAPL", None),
]

# (ticker, date, expected_close, tolerance_pct)
# These are approximate closing prices for the regular session.
# We check that at least one bar's close is within tolerance of the expected value.
# Source: publicly available historical data
PRICE_CHECKS = [
    ("AAPL", "2024-01-02", 185.64, 2.0),
    ("MSFT", "2024-01-02", 373.89, 2.0),
    ("GOOGL", "2024-01-02", 139.10, 2.0),
    ("AAPL", "2024-01-03", 184.25, 2.0),
]

EXPECTED_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}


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

    # Check that membership count is reasonable (490-510)
    for check_date in ["2023-01-01", "2024-01-01"]:
        members = get_sp500_members(check_date)
        count = len(members)
        if 490 <= count <= 510:
            passed += 1
        else:
            print(f"  FAIL: S&P 500 on {check_date} has {count} members (expected 490-510)")
            failed += 1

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
            print(f"  SKIP: {ticker}/{date} — file not fetched yet")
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

        for fname in sorted(os.listdir(ticker_dir)):
            if not fname.endswith(".parquet"):
                continue

            path = os.path.join(ticker_dir, fname)
            files_checked += 1

            try:
                df = pd.read_parquet(path)
            except Exception as e:
                print(f"  FAIL: {ticker}/{fname} — corrupt parquet: {e}")
                issues += 1
                continue

            # Empty file
            if df.empty:
                print(f"  FAIL: {ticker}/{fname} — empty file")
                issues += 1
                continue

            # Missing columns
            missing = EXPECTED_COLUMNS - set(df.columns)
            if missing:
                print(f"  FAIL: {ticker}/{fname} — missing columns: {missing}")
                issues += 1
                continue

            # Negative prices
            for col in ["open", "high", "low", "close"]:
                if (df[col] <= 0).any():
                    print(f"  FAIL: {ticker}/{fname} — negative/zero {col} prices")
                    issues += 1
                    break

            # High < Low
            if (df["high"] < df["low"]).any():
                print(f"  FAIL: {ticker}/{fname} — high < low detected")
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
