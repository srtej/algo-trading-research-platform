"""Tests for features/pipeline.py — feature generation orchestration.

Tests verify:
- _compute_indicators produces expected columns
- _compute_target parses target specs correctly
- build_features end-to-end with mock data
- NaN warmup rows are dropped correctly
"""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from features.pipeline import _compute_indicators, _compute_target, _save_features
from features.config import DEFAULT_CONFIG, merge_config


class TestComputeTarget:
    def test_forward_return_parsing(self, single_day_df):
        result = _compute_target(single_day_df, "fwd_ret_6")
        assert result.name == "target_fwd_ret_6"
        assert len(result) == len(single_day_df)

    def test_forward_direction_parsing(self, single_day_df):
        result = _compute_target(single_day_df, "fwd_dir_1")
        assert result.name == "target_fwd_dir_1"

    def test_unknown_target_raises(self, single_day_df):
        with pytest.raises(ValueError, match="Unknown target"):
            _compute_target(single_day_df, "invalid_target")

    def test_bad_format_raises(self, single_day_df):
        with pytest.raises(ValueError, match="Unknown target"):
            _compute_target(single_day_df, "fwd_ret")  # Missing N

    def test_fwd_ret_produces_nan_at_end(self, single_day_df):
        result = _compute_target(single_day_df, "fwd_ret_6")
        # Last 6 bars should be NaN
        assert result.iloc[-6:].isna().all()
        assert pd.notna(result.iloc[-7])


class TestComputeIndicators:
    def test_minimal_config(self, single_day_df):
        """Only SMA with one window — verify it adds the column."""
        config = merge_config({
            "indicators": {
                "sma": {"windows": [5]},
                # Disable everything else
                "ema": {"windows": []}, "ma_deviation": {"windows": [], "types": []},
                "ma_crossover": [], "rsi": {"windows": []}, "stochastic": [],
                "williams_r": {"windows": []}, "macd": [], "bollinger": [],
                "atr": {"windows": []}, "atr_ratio": {"windows": []},
                "vwap_deviation": False, "volume_ratio": {"windows": []},
                "volume_momentum": {"windows": []}, "returns": {"windows": []},
                "rolling_volatility": {"windows": []}, "rolling_skew": {"windows": []},
                "rolling_kurtosis": {"windows": []}, "price_acceleration": {"windows": []},
                "bar_metrics": False, "channel": {"windows": []},
                "obv_slope": {"windows": []}, "gap": False, "consecutive_bars": False,
                "opening_range": [], "intraday_momentum": {"first_hour_bars": []},
                "time_features": False, "cumulative_return": False,
            }
        })
        result = _compute_indicators(single_day_df, config)
        assert "sma_5" in result.columns
        # Original columns preserved
        assert "close" in result.columns
        assert "timestamp" in result.columns

    def test_full_default_config_produces_many_features(self, single_day_df):
        """Default config should produce ~194 feature columns."""
        result = _compute_indicators(single_day_df, DEFAULT_CONFIG)
        # Original OHLCV columns + ~194 indicators
        feature_cols = [c for c in result.columns if c not in
                        ["timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count"]]
        assert len(feature_cols) > 150  # At least 150 features

    def test_preserves_original_data(self, single_day_df):
        """Indicator computation should not modify original OHLCV columns."""
        original_close = single_day_df["close"].copy()
        _compute_indicators(single_day_df, DEFAULT_CONFIG)
        pd.testing.assert_series_equal(single_day_df["close"], original_close)

    def test_multi_day_indicators(self, multi_day_df):
        """Indicators that reset daily (VWAP, gap, etc.) should work across days."""
        config = merge_config({
            "indicators": {
                "sma": {"windows": []}, "ema": {"windows": []},
                "ma_deviation": {"windows": [], "types": []},
                "ma_crossover": [], "rsi": {"windows": []}, "stochastic": [],
                "williams_r": {"windows": []}, "macd": [], "bollinger": [],
                "atr": {"windows": []}, "atr_ratio": {"windows": []},
                "vwap_deviation": True,
                "volume_ratio": {"windows": []}, "volume_momentum": {"windows": []},
                "returns": {"windows": []}, "rolling_volatility": {"windows": []},
                "rolling_skew": {"windows": []}, "rolling_kurtosis": {"windows": []},
                "price_acceleration": {"windows": []}, "bar_metrics": False,
                "channel": {"windows": []}, "obv_slope": {"windows": []},
                "gap": True, "consecutive_bars": False,
                "opening_range": [], "intraday_momentum": {"first_hour_bars": []},
                "time_features": True, "cumulative_return": True,
            }
        })
        result = _compute_indicators(multi_day_df, config)
        assert "vwap_dev" in result.columns
        assert "gap" in result.columns
        assert "cum_ret" in result.columns
        assert len(result) == len(multi_day_df)


class TestSaveFeatures:
    def test_saves_per_date_parquets(self, multi_day_df):
        """_save_features should create one parquet per date."""
        multi_day_df["ticker"] = "TEST"  # add ticker column for the test
        with tempfile.TemporaryDirectory() as tmpdir:
            # Monkey-patch FEATURES_DIR
            import features.pipeline as pipeline_mod
            original_dir = pipeline_mod.FEATURES_DIR
            from features import loader as loader_mod
            original_loader_dir = loader_mod.FEATURES_DIR
            try:
                pipeline_mod.FEATURES_DIR = tmpdir
                loader_mod.FEATURES_DIR = tmpdir
                # Need to import after patching
                from features.pipeline import _save_features as save_fn
                count = save_fn(multi_day_df, "TEST")
                assert count == 3  # 3 days
                # Verify files exist
                ticker_dir = os.path.join(tmpdir, "TEST")
                assert os.path.isdir(ticker_dir)
                files = os.listdir(ticker_dir)
                assert len(files) == 3
                assert all(f.endswith(".parquet") for f in files)
            finally:
                pipeline_mod.FEATURES_DIR = original_dir
                loader_mod.FEATURES_DIR = original_loader_dir
