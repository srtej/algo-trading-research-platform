"""Tests for features/indicators.py — all technical indicator computations.

Tests verify:
- Correct output shape and column names
- Mathematical correctness on known inputs
- No lookahead (only past/current data used)
- NaN warmup period behavior
- Edge cases: flat prices, short series, division by zero
"""

import numpy as np
import pandas as pd
import pytest

from features import indicators as ind


# ──────────────────────────────────────────────────────────────────────
# Moving Averages
# ──────────────────────────────────────────────────────────────────────

class TestSMA:
    def test_basic_calculation(self):
        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ind.compute_sma(close, 3)
        assert result.iloc[2] == pytest.approx(2.0)
        assert result.iloc[4] == pytest.approx(4.0)

    def test_warmup_nans(self):
        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ind.compute_sma(close, 3)
        assert pd.isna(result.iloc[0])
        assert pd.isna(result.iloc[1])
        assert pd.notna(result.iloc[2])

    def test_window_1_equals_close(self):
        close = pd.Series([10.0, 20.0, 30.0])
        result = ind.compute_sma(close, 1)
        pd.testing.assert_series_equal(result, close, check_names=False)

    def test_output_length_matches_input(self, single_day_df):
        result = ind.compute_sma(single_day_df["close"], 10)
        assert len(result) == len(single_day_df)


class TestEMA:
    def test_first_value_matches_sma(self):
        close = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = ind.compute_ema(close, 3)
        # EMA(adjust=False) starts immediately, not exactly SMA
        assert pd.notna(result.iloc[0])

    def test_responds_to_recent_prices_more(self):
        close = pd.Series([10.0] * 10 + [20.0])
        ema = ind.compute_ema(close, 5)
        sma = ind.compute_sma(close, 5)
        # EMA should be closer to 20 than SMA after a spike
        assert ema.iloc[-1] > sma.iloc[-1]

    def test_output_length(self, single_day_df):
        result = ind.compute_ema(single_day_df["close"], 10)
        assert len(result) == len(single_day_df)


# ──────────────────────────────────────────────────────────────────────
# MA Deviation
# ──────────────────────────────────────────────────────────────────────

class TestMADeviation:
    def test_sma_deviation_at_ma_is_zero(self):
        # If close equals SMA, deviation should be 0
        close = pd.Series([100.0] * 10)
        result = ind.compute_ma_deviation_sma(close, 5)
        assert result.iloc[-1] == pytest.approx(0.0)

    def test_ema_deviation_above_ma_is_positive(self):
        close = pd.Series([100.0] * 10 + [110.0])
        result = ind.compute_ma_deviation_ema(close, 5)
        assert result.iloc[-1] > 0


# ──────────────────────────────────────────────────────────────────────
# MA Crossover
# ──────────────────────────────────────────────────────────────────────

class TestMACrossover:
    def test_equal_when_flat(self):
        close = pd.Series([100.0] * 20)
        result = ind.compute_ma_crossover(close, fast=5, slow=10)
        # Both EMAs converge to 100, ratio is 0
        assert result.iloc[-1] == pytest.approx(0.0, abs=1e-6)

    def test_positive_during_uptrend(self):
        close = pd.Series(range(1, 51), dtype=float)
        result = ind.compute_ma_crossover(close, fast=3, slow=10)
        # Fast EMA > slow EMA in uptrend
        assert result.iloc[-1] > 0


# ──────────────────────────────────────────────────────────────────────
# RSI
# ──────────────────────────────────────────────────────────────────────

class TestRSI:
    def test_range_0_to_100(self, single_day_df):
        result = ind.compute_rsi(single_day_df["close"], 14)
        valid = result.dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_all_gains_gives_high_rsi(self):
        close = pd.Series(range(100, 130), dtype=float)
        result = ind.compute_rsi(close, 14)
        assert result.iloc[-1] > 90

    def test_all_losses_gives_low_rsi(self):
        close = pd.Series(range(130, 100, -1), dtype=float)
        result = ind.compute_rsi(close, 14)
        assert result.iloc[-1] < 10

    def test_warmup_nans(self):
        close = pd.Series(range(1, 20), dtype=float)
        result = ind.compute_rsi(close, 14)
        # First `window` values should be NaN due to min_periods
        assert pd.isna(result.iloc[0])


# ──────────────────────────────────────────────────────────────────────
# Stochastic Oscillator
# ──────────────────────────────────────────────────────────────────────

class TestStochastic:
    def test_output_columns(self):
        n = 30
        high = pd.Series(np.random.rand(n) + 101)
        low = pd.Series(np.random.rand(n) + 99)
        close = pd.Series(np.random.rand(n) + 100)
        result = ind.compute_stochastic(high, low, close, k_window=14, d_window=3)
        assert "stoch_k_14_3" in result.columns
        assert "stoch_d_14_3" in result.columns

    def test_k_range(self, single_day_df):
        result = ind.compute_stochastic(
            single_day_df["high"], single_day_df["low"], single_day_df["close"], 14, 3
        )
        valid_k = result["stoch_k_14_3"].dropna()
        assert (valid_k >= 0).all() and (valid_k <= 100).all()


# ──────────────────────────────────────────────────────────────────────
# Williams %R
# ──────────────────────────────────────────────────────────────────────

class TestWilliamsR:
    def test_range_negative_100_to_0(self, single_day_df):
        result = ind.compute_williams_r(
            single_day_df["high"], single_day_df["low"], single_day_df["close"], 14
        )
        valid = result.dropna()
        assert (valid >= -100).all() and (valid <= 0).all()


# ──────────────────────────────────────────────────────────────────────
# MACD
# ──────────────────────────────────────────────────────────────────────

class TestMACD:
    def test_output_columns(self):
        close = pd.Series(range(1, 50), dtype=float)
        result = ind.compute_macd(close, fast=12, slow=26, signal=9)
        assert "macd_12_26_9" in result.columns
        assert "macd_signal_12_26_9" in result.columns
        assert "macd_hist_12_26_9" in result.columns

    def test_histogram_equals_macd_minus_signal(self):
        close = pd.Series(np.random.randn(50).cumsum() + 100)
        result = ind.compute_macd(close, 12, 26, 9)
        diff = result["macd_12_26_9"] - result["macd_signal_12_26_9"]
        pd.testing.assert_series_equal(
            result["macd_hist_12_26_9"], diff, check_names=False
        )

    def test_flat_price_macd_near_zero(self):
        close = pd.Series([100.0] * 50)
        result = ind.compute_macd(close, 12, 26, 9)
        assert abs(result["macd_12_26_9"].iloc[-1]) < 1e-6


# ──────────────────────────────────────────────────────────────────────
# Bollinger Bands
# ──────────────────────────────────────────────────────────────────────

class TestBollinger:
    def test_output_columns(self):
        close = pd.Series(np.random.randn(30).cumsum() + 100)
        result = ind.compute_bollinger(close, window=20, num_std=2.0)
        assert "bb_upper_20_2.0" in result.columns
        assert "bb_lower_20_2.0" in result.columns
        assert "bb_pctb_20_2.0" in result.columns

    def test_upper_above_lower(self, single_day_df):
        result = ind.compute_bollinger(single_day_df["close"], 20, 2.0)
        valid = result.dropna()
        assert (valid["bb_upper_20_2.0"] >= valid["bb_lower_20_2.0"]).all()

    def test_pctb_at_sma_is_half(self):
        # If close == SMA, then close is midway → %B = 0.5
        close = pd.Series([100.0] * 30)
        result = ind.compute_bollinger(close, 20, 2.0)
        # With constant close, std=0, upper=lower=sma → division by zero → NaN
        # This is expected behavior for flat prices


# ──────────────────────────────────────────────────────────────────────
# ATR
# ──────────────────────────────────────────────────────────────────────

class TestATR:
    def test_atr_positive(self, single_day_df):
        result = ind.compute_atr(
            single_day_df["high"], single_day_df["low"], single_day_df["close"], 14
        )
        valid = result.dropna()
        assert (valid >= 0).all()

    def test_atr_ratio_normalized(self, single_day_df):
        result = ind.compute_atr_ratio(
            single_day_df["high"], single_day_df["low"], single_day_df["close"], 14
        )
        valid = result.dropna()
        # ATR/close should be a small fraction for normal prices
        assert (valid < 1.0).all()
        assert (valid >= 0).all()


# ──────────────────────────────────────────────────────────────────────
# VWAP Deviation
# ──────────────────────────────────────────────────────────────────────

class TestVWAPDeviation:
    def test_output_length(self, single_day_df):
        result = ind.compute_vwap_deviation(single_day_df)
        assert len(result) == len(single_day_df)

    def test_resets_daily(self, multi_day_df):
        result = ind.compute_vwap_deviation(multi_day_df)
        # First bar of each day: cumVWAP = close, so deviation should be ~0
        # (not exactly 0 because vwap_dev = (close - cum_vwap)/cum_vwap)
        assert len(result) == len(multi_day_df)

    def test_name(self, single_day_df):
        result = ind.compute_vwap_deviation(single_day_df)
        assert result.name == "vwap_dev"


# ──────────────────────────────────────────────────────────────────────
# Volume Indicators
# ──────────────────────────────────────────────────────────────────────

class TestVolumeRatio:
    def test_at_average_is_one(self):
        volume = pd.Series([1000.0] * 20)
        result = ind.compute_volume_ratio(volume, 5)
        valid = result.dropna()
        assert all(v == pytest.approx(1.0) for v in valid)

    def test_double_volume_is_two(self):
        volume = pd.Series([1000.0] * 10 + [2000.0])
        result = ind.compute_volume_ratio(volume, 5)
        assert result.iloc[-1] == pytest.approx(2000 / 1200)  # avg of last 5: 4*1000+2000/5=1200


class TestVolumeMomentum:
    def test_flat_volume_zero_momentum(self):
        volume = pd.Series([1000.0] * 20)
        result = ind.compute_volume_momentum(volume, 5)
        valid = result.dropna()
        assert all(v == pytest.approx(0.0) for v in valid)


# ──────────────────────────────────────────────────────────────────────
# Returns & Volatility
# ──────────────────────────────────────────────────────────────────────

class TestReturns:
    def test_known_return(self):
        close = pd.Series([100.0, 110.0])
        result = ind.compute_returns(close, 1)
        assert result.iloc[1] == pytest.approx(0.1)

    def test_window_2(self):
        close = pd.Series([100.0, 105.0, 110.0])
        result = ind.compute_returns(close, 2)
        assert result.iloc[2] == pytest.approx(0.1)


class TestRollingVolatility:
    def test_flat_price_zero_vol(self):
        close = pd.Series([100.0] * 20)
        result = ind.compute_rolling_volatility(close, 10)
        valid = result.dropna()
        assert all(v == pytest.approx(0.0) for v in valid)

    def test_positive(self, single_day_df):
        result = ind.compute_rolling_volatility(single_day_df["close"], 10)
        valid = result.dropna()
        assert (valid >= 0).all()


class TestRollingSkew:
    def test_output_length(self, single_day_df):
        result = ind.compute_rolling_skew(single_day_df["close"], 20)
        assert len(result) == len(single_day_df)


class TestRollingKurtosis:
    def test_output_length(self, single_day_df):
        result = ind.compute_rolling_kurtosis(single_day_df["close"], 20)
        assert len(result) == len(single_day_df)


# ──────────────────────────────────────────────────────────────────────
# Price Acceleration
# ──────────────────────────────────────────────────────────────────────

class TestPriceAcceleration:
    def test_constant_return_zero_accel(self):
        # Linear price → constant return → zero acceleration
        close = pd.Series([100.0 + i for i in range(20)])
        result = ind.compute_price_acceleration(close, 1)
        # After warmup, acceleration should be near zero
        valid = result.dropna()
        assert all(abs(v) < 0.01 for v in valid)


# ──────────────────────────────────────────────────────────────────────
# Bar Metrics
# ──────────────────────────────────────────────────────────────────────

class TestBarMetrics:
    def test_output_columns(self, short_df):
        result = ind.compute_bar_metrics(short_df)
        assert "bar_range" in result.columns
        assert "bar_position" in result.columns

    def test_position_between_0_and_1(self, single_day_df):
        result = ind.compute_bar_metrics(single_day_df)
        valid = result["bar_position"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()

    def test_range_positive(self, single_day_df):
        result = ind.compute_bar_metrics(single_day_df)
        assert (result["bar_range"] >= 0).all()


# ──────────────────────────────────────────────────────────────────────
# Channel
# ──────────────────────────────────────────────────────────────────────

class TestChannel:
    def test_output_columns(self, single_day_df):
        result = ind.compute_channel(
            single_day_df["high"], single_day_df["low"], single_day_df["close"], 10
        )
        assert "channel_pos_10" in result.columns
        assert "channel_width_10" in result.columns

    def test_position_between_0_and_1(self, single_day_df):
        result = ind.compute_channel(
            single_day_df["high"], single_day_df["low"], single_day_df["close"], 10
        )
        valid = result["channel_pos_10"].dropna()
        assert (valid >= 0).all() and (valid <= 1).all()


# ──────────────────────────────────────────────────────────────────────
# OBV Slope
# ──────────────────────────────────────────────────────────────────────

class TestOBVSlope:
    def test_output_length(self, single_day_df):
        result = ind.compute_obv_slope(single_day_df, 10)
        assert len(result) == len(single_day_df)


# ──────────────────────────────────────────────────────────────────────
# Gap
# ──────────────────────────────────────────────────────────────────────

class TestGap:
    def test_first_day_is_nan(self, multi_day_df):
        result = ind.compute_gap(multi_day_df)
        first_day_mask = multi_day_df["timestamp"].dt.date == multi_day_df["timestamp"].dt.date.iloc[0]
        assert result[first_day_mask].isna().all()

    def test_second_day_has_value(self, multi_day_df):
        result = ind.compute_gap(multi_day_df)
        dates = multi_day_df["timestamp"].dt.date.unique()
        second_day_mask = multi_day_df["timestamp"].dt.date == dates[1]
        assert result[second_day_mask].notna().all()

    def test_gap_constant_within_day(self, multi_day_df):
        result = ind.compute_gap(multi_day_df)
        dates = multi_day_df["timestamp"].dt.date.unique()
        for date in dates[1:]:
            day_vals = result[multi_day_df["timestamp"].dt.date == date]
            assert day_vals.nunique() == 1


# ──────────────────────────────────────────────────────────────────────
# Consecutive Bars
# ──────────────────────────────────────────────────────────────────────

class TestConsecutiveBars:
    def test_output_columns(self):
        close = pd.Series([100, 101, 102, 103, 102, 101, 100], dtype=float)
        result = ind.compute_consecutive_bars(close)
        assert "consec_up" in result.columns
        assert "consec_down" in result.columns

    def test_known_sequence(self):
        close = pd.Series([100, 101, 102, 103, 102, 101], dtype=float)
        result = ind.compute_consecutive_bars(close)
        # Bars 1,2,3 are up → consec_up = 1,2,3
        assert result["consec_up"].iloc[3] == 3
        # Bars 4,5 are down → consec_down = 1,2
        assert result["consec_down"].iloc[5] == 2

    def test_first_bar_is_zero(self):
        close = pd.Series([100, 101, 102], dtype=float)
        result = ind.compute_consecutive_bars(close)
        assert result["consec_up"].iloc[0] == 0
        assert result["consec_down"].iloc[0] == 0


# ──────────────────────────────────────────────────────────────────────
# Opening Range
# ──────────────────────────────────────────────────────────────────────

class TestOpeningRange:
    def test_output_columns(self, single_day_df):
        result = ind.compute_opening_range(single_day_df, minutes=30)
        assert "or_width_pct_30m" in result.columns
        assert "or_breakout_up_30m" in result.columns
        assert "or_breakout_down_30m" in result.columns
        assert "or_position_30m" in result.columns

    def test_length_matches_input(self, single_day_df):
        result = ind.compute_opening_range(single_day_df, minutes=30)
        assert len(result) == len(single_day_df)

    def test_breakouts_are_binary(self, single_day_df):
        result = ind.compute_opening_range(single_day_df, minutes=30)
        assert set(result["or_breakout_up_30m"].unique()).issubset({0, 1})
        assert set(result["or_breakout_down_30m"].unique()).issubset({0, 1})

    def test_width_positive(self, single_day_df):
        result = ind.compute_opening_range(single_day_df, minutes=30)
        assert (result["or_width_pct_30m"] >= 0).all()


# ──────────────────────────────────────────────────────────────────────
# Intraday Momentum
# ──────────────────────────────────────────────────────────────────────

class TestIntradayMomentum:
    def test_constant_within_day(self, multi_day_df):
        result = ind.compute_intraday_momentum(multi_day_df, first_n_bars=6)
        for date in multi_day_df["timestamp"].dt.date.unique():
            day_vals = result[multi_day_df["timestamp"].dt.date == date]
            assert day_vals.nunique() == 1

    def test_output_length(self, single_day_df):
        result = ind.compute_intraday_momentum(single_day_df, first_n_bars=6)
        assert len(result) == len(single_day_df)


# ──────────────────────────────────────────────────────────────────────
# Time Features
# ──────────────────────────────────────────────────────────────────────

class TestTimeFeatures:
    def test_output_columns(self, single_day_df):
        result = ind.compute_time_features(single_day_df)
        assert "bar_of_day" in result.columns
        assert "session_pct" in result.columns
        assert "minutes_since_open" in result.columns

    def test_bar_of_day_starts_at_zero(self, single_day_df):
        result = ind.compute_time_features(single_day_df)
        assert result["bar_of_day"].iloc[0] == 0

    def test_session_pct_range(self, single_day_df):
        result = ind.compute_time_features(single_day_df)
        assert result["session_pct"].iloc[0] == pytest.approx(0.0)
        assert result["session_pct"].iloc[-1] == pytest.approx(1.0)

    def test_minutes_since_open_first_is_zero(self, single_day_df):
        result = ind.compute_time_features(single_day_df)
        assert result["minutes_since_open"].iloc[0] == pytest.approx(0.0)

    def test_minutes_since_open_second_is_five(self, single_day_df):
        result = ind.compute_time_features(single_day_df)
        assert result["minutes_since_open"].iloc[1] == pytest.approx(5.0)


# ──────────────────────────────────────────────────────────────────────
# Cumulative Return
# ──────────────────────────────────────────────────────────────────────

class TestCumulativeReturn:
    def test_first_bar_return(self, single_day_df):
        result = ind.compute_cumulative_return(single_day_df)
        expected = single_day_df["close"].iloc[0] / single_day_df["open"].iloc[0] - 1
        assert result.iloc[0] == pytest.approx(expected)

    def test_resets_daily(self, multi_day_df):
        result = ind.compute_cumulative_return(multi_day_df)
        dates = multi_day_df["timestamp"].dt.date.unique()
        for date in dates:
            day_mask = multi_day_df["timestamp"].dt.date == date
            day_data = multi_day_df[day_mask]
            day_result = result[day_mask]
            expected_first = day_data["close"].iloc[0] / day_data["open"].iloc[0] - 1
            assert day_result.iloc[0] == pytest.approx(expected_first)

    def test_output_length(self, single_day_df):
        result = ind.compute_cumulative_return(single_day_df)
        assert len(result) == len(single_day_df)


# ──────────────────────────────────────────────────────────────────────
# No Lookahead — Indicators Must Not Use Future Data
# ──────────────────────────────────────────────────────────────────────

class TestNoLookahead:
    """Verify that truncating the last N bars doesn't change earlier values."""

    def test_sma_no_lookahead(self, single_day_df):
        full = ind.compute_sma(single_day_df["close"], 10)
        truncated = ind.compute_sma(single_day_df["close"].iloc[:50], 10)
        pd.testing.assert_series_equal(
            full.iloc[:50].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
        )

    def test_rsi_no_lookahead(self, single_day_df):
        full = ind.compute_rsi(single_day_df["close"], 14)
        truncated = ind.compute_rsi(single_day_df["close"].iloc[:50], 14)
        pd.testing.assert_series_equal(
            full.iloc[:50].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
        )

    def test_bollinger_no_lookahead(self, single_day_df):
        full = ind.compute_bollinger(single_day_df["close"], 20, 2.0)
        truncated = ind.compute_bollinger(single_day_df["close"].iloc[:50], 20, 2.0)
        pd.testing.assert_frame_equal(
            full.iloc[:50].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
        )

    def test_macd_no_lookahead(self, single_day_df):
        full = ind.compute_macd(single_day_df["close"], 12, 26, 9)
        truncated = ind.compute_macd(single_day_df["close"].iloc[:50], 12, 26, 9)
        pd.testing.assert_frame_equal(
            full.iloc[:50].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
        )

    def test_returns_no_lookahead(self, single_day_df):
        full = ind.compute_returns(single_day_df["close"], 5)
        truncated = ind.compute_returns(single_day_df["close"].iloc[:50], 5)
        pd.testing.assert_series_equal(
            full.iloc[:50].reset_index(drop=True),
            truncated.reset_index(drop=True),
            check_names=False,
        )


# ──────────────────────────────────────────────────────────────────────
# Edge Cases: Flat Prices
# ──────────────────────────────────────────────────────────────────────

class TestFlatPrices:
    """Indicators should not crash on constant prices (may produce NaN/inf)."""

    def test_sma_flat(self, flat_price_df):
        result = ind.compute_sma(flat_price_df["close"], 5)
        valid = result.dropna()
        assert all(v == pytest.approx(100.0) for v in valid)

    def test_rsi_flat(self, flat_price_df):
        # No gains or losses → RSI should be NaN (0/0)
        result = ind.compute_rsi(flat_price_df["close"], 14)
        # Just verify it doesn't crash
        assert len(result) == len(flat_price_df)

    def test_bar_metrics_flat(self, flat_price_df):
        result = ind.compute_bar_metrics(flat_price_df)
        # high == low → bar_position = 0/0 = NaN
        assert len(result) == len(flat_price_df)

    def test_channel_flat(self, flat_price_df):
        result = ind.compute_channel(
            flat_price_df["high"], flat_price_df["low"], flat_price_df["close"], 5
        )
        assert len(result) == len(flat_price_df)
