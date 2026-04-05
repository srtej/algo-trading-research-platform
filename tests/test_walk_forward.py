"""Tests for models/walk_forward.py — walk-forward cross-validation splitter.

Tests verify:
- Temporal ordering (train always before test)
- No overlap between train and test
- Embargo gap is respected
- Expanding vs sliding window behavior
- Edge cases: insufficient data, single split
- scikit-learn compatibility
"""

import numpy as np
import pandas as pd
import pytest

from models.walk_forward import WalkForwardCV


def _make_dates(n_days, bars_per_day=78):
    """Helper: generate n_days of business dates with bars_per_day rows each."""
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    all_dates = np.repeat(dates.date, bars_per_day)
    return all_dates


class TestWalkForwardBasic:
    def test_yields_correct_number_of_folds(self):
        cv = WalkForwardCV(n_splits=5, test_days=20, min_train_days=60)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))
        folds = list(cv.split(X, dates=dates))
        assert len(folds) == 5

    def test_requires_dates(self):
        cv = WalkForwardCV()
        X = np.zeros((100, 3))
        with pytest.raises(ValueError, match="requires a `dates` argument"):
            list(cv.split(X))

    def test_insufficient_data_raises(self):
        cv = WalkForwardCV(n_splits=5, test_days=20, min_train_days=60)
        # Need 60 + 5*20 = 160 days, only provide 50
        dates = _make_dates(50)
        X = np.zeros((len(dates), 3))
        with pytest.raises(ValueError, match="Not enough data"):
            list(cv.split(X, dates=dates))


class TestTemporalIntegrity:
    """Core invariant: train must always precede test in time."""

    def test_train_before_test(self):
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        for train_idx, test_idx in cv.split(X, dates=dates):
            train_dates = dates[train_idx]
            test_dates = dates[test_idx]
            assert train_dates.max() < test_dates.min(), \
                "Train dates must end before test dates begin"

    def test_no_overlap(self):
        cv = WalkForwardCV(n_splits=5, test_days=20, min_train_days=60)
        dates = _make_dates(250)
        X = np.zeros((len(dates), 3))

        for train_idx, test_idx in cv.split(X, dates=dates):
            overlap = set(train_idx) & set(test_idx)
            assert len(overlap) == 0, "Train and test indices must not overlap"

    def test_folds_are_chronological(self):
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        folds = list(cv.split(X, dates=dates))
        for i in range(1, len(folds)):
            prev_test_start = dates[folds[i - 1][1]].min()
            curr_test_start = dates[folds[i][1]].min()
            assert curr_test_start > prev_test_start, \
                "Test windows should advance chronologically"


class TestEmbargo:
    """Embargo gap prevents information leakage from overlapping targets."""

    def test_embargo_gap_respected(self):
        embargo_days = 3
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60,
                           embargo_days=embargo_days)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        for train_idx, test_idx in cv.split(X, dates=dates):
            train_max_date = dates[train_idx].max()
            test_min_date = dates[test_idx].min()
            unique_dates = np.sort(np.unique(dates))
            train_pos = np.searchsorted(unique_dates, train_max_date)
            test_pos = np.searchsorted(unique_dates, test_min_date)
            gap = test_pos - train_pos
            assert gap >= embargo_days, \
                f"Embargo gap of {gap} days is less than required {embargo_days}"


class TestExpandingVsSliding:
    def test_expanding_window_grows(self):
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60, expanding=True)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        folds = list(cv.split(X, dates=dates))
        train_sizes = [len(f[0]) for f in folds]
        # Each subsequent fold should have more training data
        for i in range(1, len(train_sizes)):
            assert train_sizes[i] > train_sizes[i - 1], \
                "Expanding window: train size should grow"

    def test_sliding_window_roughly_constant(self):
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60, expanding=False)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        folds = list(cv.split(X, dates=dates))
        train_day_counts = []
        for train_idx, _ in folds:
            train_day_counts.append(len(np.unique(dates[train_idx])))
        # Sliding window: all folds should have same # of training days
        assert train_day_counts[0] == train_day_counts[1] == train_day_counts[2]


class TestSingleSplit:
    def test_single_fold(self):
        cv = WalkForwardCV(n_splits=1, test_days=20, min_train_days=60)
        dates = _make_dates(100)
        X = np.zeros((len(dates), 3))
        folds = list(cv.split(X, dates=dates))
        assert len(folds) == 1
        train_idx, test_idx = folds[0]
        assert len(train_idx) > 0
        assert len(test_idx) > 0


class TestGetNSplits:
    def test_returns_n_splits(self):
        cv = WalkForwardCV(n_splits=7)
        assert cv.get_n_splits() == 7

    def test_repr(self):
        cv = WalkForwardCV(n_splits=5, test_days=20)
        repr_str = repr(cv)
        assert "n_splits=5" in repr_str
        assert "test_days=20" in repr_str


class TestNoRandomness:
    """Walk-forward CV must never use random splits on time-series data."""

    def test_deterministic(self):
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        folds1 = [(t.copy(), v.copy()) for t, v in cv.split(X, dates=dates)]
        folds2 = [(t.copy(), v.copy()) for t, v in cv.split(X, dates=dates)]

        for (t1, v1), (t2, v2) in zip(folds1, folds2):
            np.testing.assert_array_equal(t1, t2)
            np.testing.assert_array_equal(v1, v2)

    def test_all_test_data_is_contiguous(self):
        """Test folds should cover contiguous date ranges (no random sampling)."""
        cv = WalkForwardCV(n_splits=3, test_days=20, min_train_days=60)
        dates = _make_dates(200)
        X = np.zeros((len(dates), 3))

        for train_idx, test_idx in cv.split(X, dates=dates):
            test_dates_unique = np.unique(dates[test_idx])
            # Check that test dates are contiguous business days
            expected = pd.bdate_range(
                start=str(test_dates_unique[0]),
                periods=len(test_dates_unique),
            ).date
            np.testing.assert_array_equal(test_dates_unique, expected)
