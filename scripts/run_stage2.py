#!/usr/bin/env python3
"""
CLI entry point for Stage 2 gradient boosting + SHAP analysis.

Takes Stage 1 results (selected features) and fits gradient boosted trees with
walk-forward cross-validation, then uses SHAP to interpret which features drive
predictions and how they interact.

Examples:
    # Run with Stage 1 results file:
    python scripts/run_stage2.py --stage1-results data/processed/models/stage1/elasticnet_results.json \
        --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build

    # Specify features manually:
    python scripts/run_stage2.py --features cum_ret vwap_dev intraday_mom_18 session_pct \
        --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --target fwd_ret_6

    # Skip interaction computation (faster):
    python scripts/run_stage2.py --stage1-results data/processed/models/stage1/elasticnet_results.json \
        --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --no-interactions
"""

import argparse
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import build_features, load_feature_matrix
from models.stage2_xgboost import run_stage2


def main():
    parser = argparse.ArgumentParser(
        description="Stage 2: Gradient Boosting + SHAP with walk-forward CV",
    )

    # Feature source: either Stage 1 results or manual list
    feat_group = parser.add_mutually_exclusive_group(required=True)
    feat_group.add_argument(
        "--stage1-results", type=str,
        help="Path to Stage 1 results JSON (contains selected features)",
    )
    feat_group.add_argument(
        "--features", nargs="+",
        help="Manual list of feature column names to use",
    )

    parser.add_argument(
        "--tickers", nargs="+", required=True,
        help="Ticker symbols to include",
    )
    parser.add_argument("--start", required=True, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--target", default=None,
        help="Target variable (default: fwd_ret_6)",
    )
    parser.add_argument(
        "--n-splits", type=int, default=5,
        help="Number of walk-forward CV folds (default: 5)",
    )
    parser.add_argument(
        "--test-days", type=int, default=20,
        help="Trading days per test fold (default: 20)",
    )
    parser.add_argument(
        "--min-train-days", type=int, default=60,
        help="Minimum training days for first fold (default: 60)",
    )
    parser.add_argument(
        "--embargo-days", type=int, default=1,
        help="Gap days between train/test (default: 1)",
    )
    parser.add_argument(
        "--max-depth", type=int, default=2,
        help="Max tree depth (default: 2, kept shallow to prevent overfitting)",
    )
    parser.add_argument(
        "--learning-rate", type=float, default=0.01,
        help="Learning rate (default: 0.01)",
    )
    parser.add_argument(
        "--max-iter", type=int, default=300,
        help="Max boosting iterations; early stopping may use fewer (default: 300)",
    )
    parser.add_argument(
        "--no-interactions", action="store_true",
        help="Skip SHAP interaction computation (faster)",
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

    # Resolve features and target
    if args.stage1_results:
        with open(args.stage1_results) as f:
            stage1 = json.load(f)
        features = stage1["selected_features"]
        if args.target is None:
            args.target = "fwd_ret_6"
        print(f"Loaded {len(features)} features from Stage 1: {args.stage1_results}")
    else:
        features = args.features
        if args.target is None:
            args.target = "fwd_ret_6"
        print(f"Using {len(features)} manually specified features")

    target_col = f"target_{args.target}"

    # Load or build features
    if args.build:
        print(f"\nBuilding features for {len(args.tickers)} tickers...")
        df = build_features(
            args.tickers, args.start, args.end,
            target=args.target, save=True,
        )
    else:
        print(f"\nLoading pre-computed features for {len(args.tickers)} tickers...")
        df = load_feature_matrix(args.tickers, args.start, args.end)
        if df.empty:
            print(
                "ERROR: No pre-computed features found. "
                "Either run build_features.py first, or use --build flag."
            )
            sys.exit(1)
        if target_col not in df.columns:
            print(
                f"ERROR: Target column '{target_col}' not found in pre-computed features."
            )
            sys.exit(1)

    if df.empty:
        print("ERROR: No data available")
        sys.exit(1)

    # Verify all features exist in the data
    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f"ERROR: Features not found in data: {missing}")
        sys.exit(1)

    print(f"\nLoaded {len(df)} rows, using {len(features)} features\n")

    # Model params overrides
    gbm_params = {
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "max_iter": args.max_iter,
    }

    # Run Stage 2
    results = run_stage2(
        df,
        features=features,
        target_col=target_col,
        n_splits=args.n_splits,
        test_days=args.test_days,
        min_train_days=args.min_train_days,
        embargo_days=args.embargo_days,
        gbm_params=gbm_params,
        compute_interactions=not args.no_interactions,
        save=not args.no_save,
    )


if __name__ == "__main__":
    main()
