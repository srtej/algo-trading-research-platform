"""
Load raw price data from parquet files. Read-only access to data/raw/.
"""

import os
import warnings

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRICES_DIR = os.path.join(BASE_DIR, "data", "raw", "prices", "intraday")
FEATURES_DIR = os.path.join(BASE_DIR, "data", "processed", "features")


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
    tickers: list[str], start: str, end: str
) -> pd.DataFrame:
    """Load pre-computed features from data/processed/features/."""
    dates = pd.bdate_range(start=start, end=end)
    frames = []
    for ticker in tickers:
        for d in dates:
            date_str = d.strftime("%Y-%m-%d")
            path = os.path.join(FEATURES_DIR, ticker, f"{date_str}.parquet")
            if os.path.exists(path):
                df = pd.read_parquet(path)
                frames.append(df)

    if not frames:
        warnings.warn(f"No feature data found for {len(tickers)} tickers between {start} and {end}")
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True).sort_values(
        ["timestamp", "ticker"]
    ).reset_index(drop=True)
