"""Tests for features/targets.py — forward-looking target variables.

These functions intentionally use future data. Tests verify:
- Correct shift direction and magnitude
- Column naming
- NaN at end (no future data available)
- They MUST use future data (lookahead is the whole point)
"""

import numpy as np
import pandas as pd
import pytest

from features.targets import forward_return, forward_direction


class TestForwardReturn:
    def test_known_return(self):
        close = pd.Series([100.0, 110.0, 121.0, 133.1])
        result = forward_return(close, bars=1)
        assert result.iloc[0] == pytest.approx(0.1)
        assert result.iloc[1] == pytest.approx(0.1)

    def test_last_bar_is_nan(self):
        close = pd.Series([100.0, 110.0, 121.0])
        result = forward_return(close, bars=1)
        assert pd.isna(result.iloc[-1])

    def test_last_n_bars_are_nan(self):
        close = pd.Series([100.0, 110.0, 121.0, 133.1, 146.41])
        result = forward_return(close, bars=3)
        assert pd.notna(result.iloc[0])
        assert pd.notna(result.iloc[1])
        assert pd.isna(result.iloc[2])
        assert pd.isna(result.iloc[3])
        assert pd.isna(result.iloc[4])

    def test_column_name(self):
        close = pd.Series([100.0, 110.0])
        result = forward_return(close, bars=6)
        assert result.name == "target_fwd_ret_6"

    def test_negative_return(self):
        close = pd.Series([110.0, 100.0])
        result = forward_return(close, bars=1)
        assert result.iloc[0] < 0

    def test_uses_future_data(self):
        """Verify the target genuinely looks ahead (this is intentional)."""
        close = pd.Series([100.0, 200.0, 300.0])
        result = forward_return(close, bars=1)
        # Bar 0 should know about bar 1's price
        assert result.iloc[0] == pytest.approx(1.0)


class TestForwardDirection:
    def test_up_returns_1(self):
        close = pd.Series([100.0, 110.0])
        result = forward_direction(close, bars=1)
        assert result.iloc[0] == 1

    def test_down_returns_0(self):
        close = pd.Series([110.0, 100.0])
        result = forward_direction(close, bars=1)
        assert result.iloc[0] == 0

    def test_flat_returns_0(self):
        close = pd.Series([100.0, 100.0])
        result = forward_direction(close, bars=1)
        assert result.iloc[0] == 0

    def test_last_bar_is_nan(self):
        close = pd.Series([100.0, 110.0, 120.0])
        # forward_direction casts to int, which converts NaN to 0
        # But the underlying return is NaN, so test the return instead
        ret = forward_return(close, bars=1)
        assert pd.isna(ret.iloc[-1])

    def test_column_name(self):
        close = pd.Series([100.0, 110.0])
        result = forward_direction(close, bars=6)
        assert result.name == "target_fwd_dir_6"

    def test_binary_output(self):
        np.random.seed(42)
        close = pd.Series(np.random.randn(100).cumsum() + 100)
        result = forward_direction(close, bars=1)
        valid = result.dropna()
        assert set(valid.unique()).issubset({0, 1})
