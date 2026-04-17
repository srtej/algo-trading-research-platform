#!/usr/bin/env python3
"""
CLI entry point for Stage 1 Lasso/Elastic Net feature selection.

Loads pre-computed features (or builds them on the fly), runs walk-forward
cross-validated Lasso/Elastic Net, and reports which features survived.

Examples:
    # Run on a few tickers with pre-computed features:
    python scripts/run_stage1.py --tickers AAPL MSFT GOOGL --start 2023-06-01 --end 2026-03-31

    # Build features on-the-fly (slower, but no pre-computation needed):
    python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2025-12-31 --build

    # Use pure Lasso instead of Elastic Net:
    python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2025-12-31 --build --model lasso

    # Custom target and CV settings:
    python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2025-12-31 --build \\
        --target fwd_ret_12 --n-splits 8 --test-days 15
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import build_features, load_feature_matrix
from models.stage1_lasso import run_stage1


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1: Feature selection via Lasso/Elastic Net with walk-forward CV",
    )
    parser.add_argument(
        "--tickers", nargs="+", required=True,
        help="Ticker symbols to include",
    )
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--target", default="fwd_ret_6",
        help="Target variable (default: fwd_ret_6 = 30-min forward return)",
    )
    parser.add_argument(
        "--model", choices=["lasso", "elasticnet"], default="elasticnet",
        help="Model type (default: elasticnet)",
    )
    parser.add_argument(
        "--l1-ratio", type=float, default=0.5,
        help="Elastic Net L1 ratio; 1.0=pure Lasso, 0.0=pure Ridge (default: 0.5)",
    )
    parser.add_argument(
        "--n-splits", type=int, default=5,
        help="Number of walk-forward CV folds (default: 5)",
    )
    parser.add_argument(
        "--test-days", type=int, default=20,
        help="Trading days per test fold (default: 20 ≈ 1 month)",
    )
    parser.add_argument(
        "--min-train-days", type=int, default=60,
        help="Minimum training days for first fold (default: 60 ≈ 3 months)",
    )
    parser.add_argument(
        "--embargo-days", type=int, default=1,
        help="Gap days between train/test to prevent leakage (default: 1)",
    )
    parser.add_argument(
        "--n-alphas", type=int, default=50,
        help="Number of regularization strengths to try (default: 50)",
    )
    parser.add_argument(
        "--sparsity-penalty", type=float, default=0.02,
        help="Penalty per unit of feature bloat in alpha selection "
             "(default: 0.02). Higher = fewer features selected. "
             "Score = CV_R² − penalty × (n_selected / n_total).",
    )
    parser.add_argument(
        "--build", action="store_true",
        help="Build features from raw data instead of loading pre-computed",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="Don't save results to disk",
    )

    args = parser.parse_args()
    target_col = f"target_{args.target}"

    # Load or build features
    if args.build:
        print(f"Building features for {len(args.tickers)} tickers...")
        df = build_features(
            args.tickers, args.start, args.end,
            save=True,
        )
    else:
        print(f"Loading pre-computed features for {len(args.tickers)} tickers...")
        df = load_feature_matrix(args.tickers, args.start, args.end, target=args.target)
        if df.empty:
            print(
                "ERROR: No pre-computed features found. "
                "Either run build_features.py first, or use --build flag."
            )
            sys.exit(1)
        if target_col not in df.columns:
            print(
                f"ERROR: Target column '{target_col}' not found in pre-computed features. "
                f"Rebuild features with: python scripts/build_features.py --target {args.target}"
            )
            sys.exit(1)

    if df.empty:
        print("ERROR: No data available")
        sys.exit(1)

    print(f"\nLoaded {len(df)} rows, {len(df.columns)} columns\n")

    # Run Stage 1
    results = run_stage1(
        df,
        target_col=target_col,
        model_type=args.model,
        l1_ratio=args.l1_ratio,
        n_splits=args.n_splits,
        test_days=args.test_days,
        min_train_days=args.min_train_days,
        embargo_days=args.embargo_days,
        n_alphas=args.n_alphas,
        sparsity_penalty=args.sparsity_penalty,
        save=not args.no_save,
    )

    # Print selected features as a list for easy copy-paste into Stage 2
    print(f"\n{'=' * 50}")
    print(f"Selected features ({results.n_features_selected}):")
    print(f"{'=' * 50}")
    for feat in sorted(results.selected_features):
        coef = results.feature_coefs[feat]
        print(f"  {coef:+.6f}  {feat}")


if __name__ == "__main__":
    main()
