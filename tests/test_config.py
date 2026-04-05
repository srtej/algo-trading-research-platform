"""Tests for features/config.py — configuration merge and validation."""

import pytest
from features.config import (
    DEFAULT_CONFIG, BARS_PER_SESSION, merge_config, validate_config,
)


class TestMergeConfig:
    def test_none_returns_defaults(self):
        result = merge_config(None)
        assert result == DEFAULT_CONFIG

    def test_empty_dict_returns_defaults(self):
        result = merge_config({})
        assert result == DEFAULT_CONFIG

    def test_override_session_times(self):
        result = merge_config({"session_start": "15:00", "session_end": "20:00"})
        assert result["session_start"] == "15:00"
        assert result["session_end"] == "20:00"
        # Indicators should be unchanged
        assert result["indicators"] == DEFAULT_CONFIG["indicators"]

    def test_override_single_indicator(self):
        result = merge_config({"indicators": {"sma": {"windows": [5, 10]}}})
        assert result["indicators"]["sma"] == {"windows": [5, 10]}
        # Other indicators should remain from defaults
        assert result["indicators"]["ema"] == DEFAULT_CONFIG["indicators"]["ema"]

    def test_does_not_mutate_defaults(self):
        original_sma = DEFAULT_CONFIG["indicators"]["sma"].copy()
        merge_config({"indicators": {"sma": {"windows": [99]}}})
        assert DEFAULT_CONFIG["indicators"]["sma"] == original_sma


class TestValidateConfig:
    def test_default_config_is_valid(self):
        validate_config(DEFAULT_CONFIG)  # Should not raise

    def test_window_below_one_raises(self):
        bad_config = merge_config({"indicators": {"sma": {"windows": [0]}}})
        with pytest.raises(ValueError, match="window must be >= 1"):
            validate_config(bad_config)

    def test_window_exceeds_session_raises(self):
        bad_config = merge_config({"indicators": {"sma": {"windows": [BARS_PER_SESSION + 1]}}})
        with pytest.raises(ValueError, match="exceeds bars per session"):
            validate_config(bad_config)

    def test_macd_fast_ge_slow_raises(self):
        bad_config = merge_config({
            "indicators": {"macd": [{"fast": 20, "slow": 10, "signal": 5}]}
        })
        with pytest.raises(ValueError, match="fast.*must be < slow"):
            validate_config(bad_config)

    def test_bollinger_zero_std_raises(self):
        bad_config = merge_config({
            "indicators": {"bollinger": [{"window": 10, "num_std": 0}]}
        })
        with pytest.raises(ValueError, match="num_std must be > 0"):
            validate_config(bad_config)

    def test_bollinger_negative_std_raises(self):
        bad_config = merge_config({
            "indicators": {"bollinger": [{"window": 10, "num_std": -1.0}]}
        })
        with pytest.raises(ValueError, match="num_std must be > 0"):
            validate_config(bad_config)

    def test_ma_deviation_window_out_of_range_raises(self):
        bad_config = merge_config({
            "indicators": {"ma_deviation": {"windows": [-1], "types": ["sma"]}}
        })
        with pytest.raises(ValueError, match="ma_deviation window out of range"):
            validate_config(bad_config)

    def test_valid_custom_config_passes(self):
        good_config = merge_config({
            "indicators": {
                "sma": {"windows": [5, 10, 20]},
                "macd": [{"fast": 5, "slow": 12, "signal": 5}],
                "bollinger": [{"window": 20, "num_std": 2.0}],
            }
        })
        validate_config(good_config)  # Should not raise


class TestConstants:
    def test_bars_per_session(self):
        # 6.5 hours * 12 bars/hour = 78 bars
        assert BARS_PER_SESSION == 78

    def test_default_session_times(self):
        assert DEFAULT_CONFIG["session_start"] == "14:30"
        assert DEFAULT_CONFIG["session_end"] == "21:00"
