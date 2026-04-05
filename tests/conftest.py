"""
Shared test fixtures for the AlgoTrading test suite.

Provides synthetic OHLCV data that mimics real intraday 5-minute bars,
with controlled values for deterministic assertions.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def single_day_df():
    """78-bar single trading day (full regular session 14:30-21:00 UTC).

    Price follows a gentle uptrend with realistic OHLCV structure.
    """
    n_bars = 78
    base_time = pd.Timestamp("2025-03-10 14:30:00", tz="UTC")
    timestamps = [base_time + pd.Timedelta(minutes=5 * i) for i in range(n_bars)]

    np.random.seed(42)
    # Start at 100, gentle uptrend with noise
    close = 100 + np.cumsum(np.random.randn(n_bars) * 0.3 + 0.02)
    high = close + np.abs(np.random.randn(n_bars) * 0.2)
    low = close - np.abs(np.random.randn(n_bars) * 0.2)
    open_ = low + (high - low) * np.random.rand(n_bars)
    volume = np.random.randint(1000, 50000, size=n_bars).astype(float)
    vwap = (high + low + close) / 3
    trade_count = np.random.randint(10, 500, size=n_bars)

    return pd.DataFrame({
        "timestamp": timestamps,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "vwap": vwap,
        "trade_count": trade_count,
    })


@pytest.fixture
def multi_day_df(single_day_df):
    """3 trading days (234 bars) for testing daily-reset indicators."""
    days = []
    for i, date in enumerate(["2025-03-10", "2025-03-11", "2025-03-12"]):
        day = single_day_df.copy()
        # Shift timestamps to the correct date
        base = pd.Timestamp(f"{date} 14:30:00", tz="UTC")
        day["timestamp"] = [base + pd.Timedelta(minutes=5 * j) for j in range(len(day))]
        # Offset prices so each day is slightly different
        day["close"] = day["close"] + i * 5
        day["high"] = day["high"] + i * 5
        day["low"] = day["low"] + i * 5
        day["open"] = day["open"] + i * 5
        days.append(day)
    return pd.concat(days, ignore_index=True)


@pytest.fixture
def short_df():
    """Very short DataFrame (5 bars) for edge-case testing."""
    timestamps = [
        pd.Timestamp("2025-03-10 14:30:00", tz="UTC") + pd.Timedelta(minutes=5 * i)
        for i in range(5)
    ]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open":   [100.0, 101.0, 99.5, 100.5, 102.0],
        "high":   [101.0, 102.0, 100.5, 101.5, 103.0],
        "low":    [99.0,  100.0, 98.5,  99.5,  101.0],
        "close":  [100.5, 101.5, 99.0,  101.0, 102.5],
        "volume": [10000, 15000, 12000, 11000, 20000],
        "vwap":   [100.2, 101.2, 99.3,  100.7, 102.2],
        "trade_count": [100, 150, 120, 110, 200],
    })


@pytest.fixture
def flat_price_df():
    """DataFrame where all prices are identical (tests division-by-zero guards)."""
    n = 20
    timestamps = [
        pd.Timestamp("2025-03-10 14:30:00", tz="UTC") + pd.Timedelta(minutes=5 * i)
        for i in range(n)
    ]
    return pd.DataFrame({
        "timestamp": timestamps,
        "open":   [100.0] * n,
        "high":   [100.0] * n,
        "low":    [100.0] * n,
        "close":  [100.0] * n,
        "volume": [10000.0] * n,
        "vwap":   [100.0] * n,
        "trade_count": [100] * n,
    })


@pytest.fixture
def feature_matrix_for_modeling():
    """Synthetic feature matrix suitable for Stage 1/Stage 2 modeling tests.

    200 unique dates, 3 features, 1 target. Enough data for walk-forward CV.
    """
    np.random.seed(123)
    n_days = 200
    bars_per_day = 78
    n_rows = n_days * bars_per_day

    dates = pd.bdate_range("2024-06-01", periods=n_days)
    timestamps = []
    for d in dates:
        base = pd.Timestamp(d).tz_localize("UTC") + pd.Timedelta(hours=14, minutes=30)
        timestamps.extend([base + pd.Timedelta(minutes=5 * i) for i in range(bars_per_day)])

    # Features: some with genuine (weak) signal, some pure noise
    feat1 = np.random.randn(n_rows)
    feat2 = np.random.randn(n_rows)
    feat3 = np.random.randn(n_rows)

    # Target: weak linear relationship with feat1 + noise
    target = 0.001 * feat1 + np.random.randn(n_rows) * 0.01

    # Make last bars of each day have NaN targets (like real forward returns)
    target_series = pd.Series(target)
    for i in range(n_days):
        end_idx = (i + 1) * bars_per_day - 1
        target_series.iloc[end_idx] = np.nan

    return pd.DataFrame({
        "timestamp": timestamps,
        "ticker": "TEST",
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 10000.0,
        "vwap": 100.0,
        "trade_count": 100,
        "feat_momentum": feat1,
        "feat_volume": feat2,
        "feat_volatility": feat3,
        "target_fwd_ret_6": target_series,
    })
