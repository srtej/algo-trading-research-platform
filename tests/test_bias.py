"""Integration tests for bias and leakage prevention.

These tests verify the most critical invariants of the trading research system:
1. No lookahead bias in features (indicators only use past/present data)
2. No survivorship bias (point-in-time membership is available)
3. Walk-forward CV never leaks future data into training
4. Targets are correctly isolated from features
5. Feature/target separation is enforced in modeling code
"""

import numpy as np
import pandas as pd
import pytest

from features import indicators as ind
from features.targets import forward_return, forward_direction
from features.config import DEFAULT_CONFIG
from features.pipeline import _compute_indicators, _compute_target
from models.walk_forward import WalkForwardCV
from models.stage1_lasso import _get_feature_cols, META_COLS


# ──────────────────────────────────────────────────────────────────────
# Lookahead Bias: Features must NOT use future data
# ──────────────────────────────────────────────────────────────────────

class TestNoLookaheadInPipeline:
    """Adding more bars at the end must not change previously computed features."""

    def test_pipeline_no_lookahead(self, multi_day_df):
        """Compute features on full data vs truncated data — earlier rows must match."""
        config = DEFAULT_CONFIG.copy()
        full = _compute_indicators(multi_day_df, config)

        # Truncate: only use first 2 days (156 bars out of 234)
        truncated_df = multi_day_df.iloc[:156].copy().reset_index(drop=True)
        partial = _compute_indicators(truncated_df, config)

        # Get feature columns (exclude OHLCV/meta)
        feature_cols = [c for c in partial.columns if c not in
                        ["timestamp", "open", "high", "low", "close", "volume",
                         "vwap", "trade_count"]]

        for col in feature_cols:
            full_vals = full[col].iloc[:156].reset_index(drop=True)
            partial_vals = partial[col].reset_index(drop=True)
            # Use allclose for float comparison, ignoring NaN positions
            mask = partial_vals.notna()
            if mask.sum() == 0:
                continue
            np.testing.assert_allclose(
                full_vals[mask].values,
                partial_vals[mask].values,
                rtol=1e-10,
                err_msg=f"Lookahead detected in feature '{col}'"
            )


# ──────────────────────────────────────────────────────────────────────
# Target Isolation: Targets must use future data (and only targets)
# ──────────────────────────────────────────────────────────────────────

class TestTargetIsolation:
    """Targets MUST look ahead — and nothing else should."""

    def test_target_columns_prefixed(self, single_day_df):
        """All target columns must start with 'target_' prefix."""
        ret = _compute_target(single_day_df, "fwd_ret_6")
        assert ret.name.startswith("target_")

        dir_ = _compute_target(single_day_df, "fwd_dir_1")
        assert dir_.name.startswith("target_")

    def test_target_uses_future_close(self):
        """Forward return at bar i depends on close at bar i+N."""
        close = pd.Series([100.0, 105.0, 110.0, 115.0, 120.0])
        ret = forward_return(close, bars=2)
        # Bar 0: (110/100 - 1) = 0.1
        assert ret.iloc[0] == pytest.approx(0.1)
        # Verify it's using close[i+2], not close[i-2]
        assert ret.iloc[0] > 0  # price goes up

    def test_feature_model_exclusion(self):
        """_get_feature_cols must exclude all target_ columns."""
        df = pd.DataFrame({
            "timestamp": [1], "ticker": ["A"], "open": [1], "high": [1],
            "low": [1], "close": [1], "volume": [1], "vwap": [1],
            "trade_count": [1],
            "sma_5": [1], "rsi_14": [1],
            "target_fwd_ret_1": [0.01], "target_fwd_ret_6": [0.05],
            "target_fwd_dir_1": [1],
        })
        features = _get_feature_cols(df)
        assert "sma_5" in features
        assert "rsi_14" in features
        assert "target_fwd_ret_1" not in features
        assert "target_fwd_ret_6" not in features
        assert "target_fwd_dir_1" not in features


# ──────────────────────────────────────────────────────────────────────
# Walk-Forward CV: Training data must NEVER include test-period data
# ──────────────────────────────────────────────────────────────────────

class TestWalkForwardBias:
    def test_train_strictly_before_test_in_time(self):
        """For every fold, max(train_date) < min(test_date)."""
        cv = WalkForwardCV(n_splits=5, test_days=20, min_train_days=60, embargo_days=1)
        n_days = 250
        dates = pd.bdate_range("2024-01-01", periods=n_days)
        all_dates = np.repeat(dates.date, 78)
        X = np.zeros((len(all_dates), 5))

        for train_idx, test_idx in cv.split(X, dates=all_dates):
            train_max = all_dates[train_idx].max()
            test_min = all_dates[test_idx].min()
            assert train_max < test_min, \
                f"Training data ({train_max}) overlaps with test ({test_min})"

    def test_no_future_test_data_in_any_training_fold(self):
        """No test data from ANY fold should appear in training of earlier folds."""
        cv = WalkForwardCV(n_splits=5, test_days=20, min_train_days=60, embargo_days=1)
        n_days = 300
        dates = pd.bdate_range("2024-01-01", periods=n_days)
        all_dates = np.repeat(dates.date, 78)
        X = np.zeros((len(all_dates), 5))

        folds = list(cv.split(X, dates=all_dates))
        for i, (train_idx, _) in enumerate(folds):
            for j in range(i + 1, len(folds)):
                _, future_test_idx = folds[j]
                overlap = set(train_idx) & set(future_test_idx)
                # Training data for fold i should NOT contain test data from fold j
                # This is allowed in expanding window (train grows), but train dates
                # should always be before test dates of later folds
                train_dates_set = set(all_dates[train_idx])
                future_test_dates = set(all_dates[future_test_idx])
                for td in train_dates_set:
                    for ftd in future_test_dates:
                        assert td < ftd, \
                            f"Fold {i} train date {td} >= fold {j} test date {ftd}"

    def test_test_folds_dont_overlap(self):
        """Test folds should not share any rows."""
        cv = WalkForwardCV(n_splits=5, test_days=20, min_train_days=60)
        n_days = 250
        dates = pd.bdate_range("2024-01-01", periods=n_days)
        all_dates = np.repeat(dates.date, 78)
        X = np.zeros((len(all_dates), 5))

        folds = list(cv.split(X, dates=all_dates))
        for i in range(len(folds)):
            for j in range(i + 1, len(folds)):
                overlap = set(folds[i][1]) & set(folds[j][1])
                assert len(overlap) == 0, \
                    f"Test folds {i} and {j} share {len(overlap)} rows"


# ──────────────────────────────────────────────────────────────────────
# NaN Handling: Warmup periods should be NaN, not zero-filled
# ──────────────────────────────────────────────────────────────────────

class TestWarmupNaN:
    """Indicators with lookback windows must produce NaN during warmup,
    not forward-filled or zero-filled values (which would hide data gaps)."""

    def test_sma_warmup_is_nan(self):
        close = pd.Series(range(1, 21), dtype=float)
        result = ind.compute_sma(close, 10)
        assert result.iloc[:9].isna().all()
        assert result.iloc[9:].notna().all()

    def test_rsi_warmup_has_nan(self):
        close = pd.Series(range(1, 30), dtype=float)
        result = ind.compute_rsi(close, 14)
        # RSI with window=14 needs at least 14 periods
        assert result.iloc[0].item() != result.iloc[0].item()  # NaN check

    def test_bollinger_warmup_is_nan(self):
        close = pd.Series(range(1, 30), dtype=float)
        result = ind.compute_bollinger(close, 20, 2.0)
        assert result.iloc[:19].isna().all().all()

    def test_atr_warmup_is_nan(self):
        n = 30
        np.random.seed(99)
        high = pd.Series(np.random.rand(n) + 101)
        low = pd.Series(np.random.rand(n) + 99)
        close = pd.Series(np.random.rand(n) + 100)
        result = ind.compute_atr(high, low, close, 14)
        # ATR uses shift(1) + rolling(14). First bar TR uses NaN prev_close,
        # so the first valid rolling value appears at index 14.
        assert result.iloc[:14].isna().any()  # warmup period has NaNs
        assert result.iloc[14:].notna().all()  # after warmup, all valid


# ──────────────────────────────────────────────────────────────────────
# Meta Column Exclusion
# ──────────────────────────────────────────────────────────────────────

class TestIntradayMomentumNoLookahead:
    """compute_intraday_momentum must not broadcast bar N's close to bars before N."""

    def _make_session_df(self, n_bars: int = 10, n_days: int = 2) -> pd.DataFrame:
        rows = []
        base = pd.Timestamp("2024-01-02 14:30:00", tz="UTC")
        for day in range(n_days):
            day_open = base + pd.Timedelta(days=day)
            for bar in range(n_bars):
                rows.append({
                    "timestamp": day_open + pd.Timedelta(minutes=5 * bar),
                    "open": 100.0 + bar,
                    "close": 100.0 + bar + 0.5,
                    "high": 101.0 + bar,
                    "low": 99.0 + bar,
                    "volume": 1000,
                    "vwap": 100.0 + bar,
                    "trade_count": 10,
                })
        return pd.DataFrame(rows).reset_index(drop=True)

    def test_early_session_bars_are_nan(self):
        """Bars before bar N must be NaN — they haven't seen bar N's close yet."""
        df = self._make_session_df(n_bars=10, n_days=2)
        first_n = 6
        result = ind.compute_intraday_momentum(df, first_n_bars=first_n)
        idx = first_n - 1  # 0-based index of reference bar
        for day_start in [0, 10]:
            for bar in range(idx):
                assert pd.isna(result.iloc[day_start + bar]), (
                    f"Bar {bar} (before reference bar {idx}) should be NaN, got {result.iloc[day_start + bar]}"
                )
            for bar in range(idx, 10):
                assert not pd.isna(result.iloc[day_start + bar]), (
                    f"Bar {bar} (at or after reference bar {idx}) should be non-NaN"
                )

    def test_changing_reference_bar_close_does_not_affect_early_bars(self):
        """Mutating bar N's close must not change bars 0..N-2 — proves no broadcast."""
        df = self._make_session_df(n_bars=10, n_days=1)
        first_n = 5
        result_before = ind.compute_intraday_momentum(df.copy(), first_n_bars=first_n)

        df2 = df.copy()
        df2.loc[first_n - 1, "close"] = 999.0  # drastically change bar N's close
        result_after = ind.compute_intraday_momentum(df2, first_n_bars=first_n)

        idx = first_n - 1
        for bar in range(idx):
            before = result_before.iloc[bar]
            after = result_after.iloc[bar]
            both_nan = pd.isna(before) and pd.isna(after)
            assert both_nan or before == after, (
                f"Bar {bar} changed from {before} to {after} after mutating bar {idx}'s close — intra-session lookahead!"
            )


class TestMetaColumnExclusion:
    """Raw price data should never leak into model features."""

    def test_meta_cols_complete(self):
        """META_COLS should include all raw OHLCV columns."""
        expected = {"timestamp", "ticker", "open", "high", "low", "close",
                    "volume", "vwap", "trade_count"}
        assert META_COLS == expected

    def test_raw_prices_excluded_from_features(self):
        df = pd.DataFrame({
            "timestamp": [1], "ticker": ["A"], "open": [100], "high": [101],
            "low": [99], "close": [100.5], "volume": [10000], "vwap": [100.2],
            "trade_count": [50],
            "sma_5": [100.3], "rsi_14": [55.0],
            "target_fwd_ret_6": [0.01],
        })
        features = _get_feature_cols(df)
        for meta in META_COLS:
            assert meta not in features
