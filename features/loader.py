"""
Load raw price data from parquet files. Read-only access to data/raw/.
"""

import os
import warnings

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES_DIR = os.path.join(BASE_DIR, "data", "raw", "prices", "intraday")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "processed", "features")
TARGETS_DIR = os.path.join(BASE_DIR, "data", "processed", "targets")


def load_ticker_day(ticker: str, date: str) -> pd.DataFrame | None:
    """Load a single parquet file for one ticker/date. Returns None if missing."""
    path = os.path.join(PRICES_DIR, ticker, f"{date}.parquet")
    if not os.path.exists(path):
        return None
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def filter_regular_session(
    df: pd.DataFrame, session_start: str = "14:30", session_end: str = "21:00"
) -> pd.DataFrame:
    """Filter to regular trading session hours (UTC)."""
    time_col = df["timestamp"].dt.time
    start = pd.Timestamp(f"2000-01-01 {session_start}").time()
    end = pd.Timestamp(f"2000-01-01 {session_end}").time()
    return df[(time_col >= start) & (time_col < end)].reset_index(drop=True)


def load_ticker_range(
    ticker: str,
    start: str,
    end: str,
    session_start: str = "14:30",
    session_end: str = "21:00",
) -> pd.DataFrame:
    """Load and concatenate multiple days for a ticker, filtered to session hours."""
    dates = pd.bdate_range(start=start, end=end)
    frames = []
    for d in dates:
        date_str = d.strftime("%Y-%m-%d")
        df = load_ticker_day(ticker, date_str)
        if df is not None:
            df = filter_regular_session(df, session_start, session_end)
            if not df.empty:
                frames.append(df)

    if not frames:
        warnings.warn(f"No data found for {ticker} between {start} and {end}")
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)


def load_feature_matrix(
    tickers: list[str],
    start: str,
    end: str,
    target: str | None = None,
) -> pd.DataFrame:
    """Load pre-computed features from data/processed/features/.

    Args:
        tickers: Ticker symbols to load.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).
        target: Optional target spec (e.g. 'fwd_ret_6'). Loaded from
                data/processed/targets/ and merged in. If None, no target
                column is added.

    Returns:
        DataFrame with feature columns and (if requested) one target column.
    """
    dates = pd.bdate_range(start=start, end=end)
    feat_frames = []
    tgt_frames = []

    for ticker in tickers:
        for d in dates:
            date_str = d.strftime("%Y-%m-%d")

            feat_path = os.path.join(FEATURES_DIR, ticker, f"{date_str}.parquet")
            if os.path.exists(feat_path):
                feat_frames.append(pd.read_parquet(feat_path))

            if target is not None:
                tgt_path = os.path.join(TARGETS_DIR, ticker, f"{date_str}.parquet")
                if os.path.exists(tgt_path):
                    tgt_frames.append(pd.read_parquet(tgt_path))

    if not feat_frames:
        warnings.warn(f"No feature data found for {len(tickers)} tickers between {start} and {end}")
        return pd.DataFrame()

    df = pd.concat(feat_frames, ignore_index=True).sort_values(
        ["timestamp", "ticker"]
    ).reset_index(drop=True)

    if target is not None:
        target_col = f"target_{target}"
        if tgt_frames:
            tgt_df = pd.concat(tgt_frames, ignore_index=True)
            tgt_df["timestamp"] = pd.to_datetime(tgt_df["timestamp"], utc=True)
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            tgt_col_df = tgt_df[["timestamp", "ticker", target_col]].drop_duplicates(
                subset=["timestamp", "ticker"]
            )
            df = df.merge(tgt_col_df, on=["timestamp", "ticker"], how="left")
        else:
            warnings.warn(
                f"No pre-computed targets found for '{target}'. "
                "Rebuild features with build_features() to generate targets."
            )

    return df
