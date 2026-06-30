"""Shared pytest fixtures for the paper-trading tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def temp_db(tmp_path):
    """Temporary SQLite database path."""
    return str(tmp_path / "test_data.db")


@pytest.fixture
def sample_prices():
    """Synthetic price DataFrame: 600 bars × 30 tickers (random walk)."""
    np.random.seed(42)
    n_bars, n_tickers = 600, 30
    tickers = [f"TICK{i:02d}" for i in range(n_tickers)]
    dates = pd.date_range("2019-01-01", periods=n_bars, freq="B")
    returns = np.random.normal(0.0005, 0.01, size=(n_bars, n_tickers))
    prices = 100 * np.exp(np.cumsum(returns, axis=0))
    return pd.DataFrame(prices, index=dates, columns=tickers)
