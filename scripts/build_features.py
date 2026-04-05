"""
CLI entry point for feature generation.

Usage:
    # Specific tickers
    python scripts/build_features.py --tickers AAPL MSFT --start 2024-01-02 --end 2024-06-30

    # All S&P 500 members (point-in-time as of start date)
    python scripts/build_features.py --sp500 --start 2024-01-02 --end 2024-06-30

    # With a target variable (forward return over 6 bars = 30 min)
    python scripts/build_features.py --sp500 --start 2024-01-02 --end 2024-06-30 --target fwd_ret_6

    # Skip saving (just return the DataFrame for inspection)
    python scripts/build_features.py --tickers AAPL --start 2024-01-02 --end 2024-01-05 --no-save
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features.pipeline import build_features


def main():
    parser = argparse.ArgumentParser(description="Generate feature matrix from raw price data")
    parser.add_argument("--tickers", nargs="+", help="List of ticker symbols")
    parser.add_argument("--sp500", action="store_true",
                        help="Use all S&P 500 members as of --start date")
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument("--target", help="Target variable (e.g. fwd_ret_1, fwd_dir_6)")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save to disk (useful for quick inspection)")
    args = parser.parse_args()

    if args.sp500:
        from reconstruct_constituents import get_sp500_members
        tickers = sorted(get_sp500_members(args.start))
        print(f"Using S&P 500 members as of {args.start}: {len(tickers)} tickers")
    elif args.tickers:
        tickers = args.tickers
    else:
        parser.error("Provide --tickers or --sp500")

    df = build_features(
        tickers=tickers,
        start=args.start,
        end=args.end,
        target=args.target,
        save=not args.no_save,
    )

    if not df.empty:
        print(f"\nFeature columns ({len([c for c in df.columns if c not in ['timestamp', 'ticker', 'open', 'high', 'low', 'close', 'volume', 'vwap', 'trade_count']])} total):")
        feature_cols = [c for c in df.columns if c not in
                        ["timestamp", "ticker", "open", "high", "low", "close",
                         "volume", "vwap", "trade_count"]]
        for col in sorted(feature_cols):
            print(f"  {col}")


if __name__ == "__main__":
    main()
