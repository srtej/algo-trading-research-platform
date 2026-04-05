"""
Walk-forward cross-validation for time-series data.

Implements expanding-window and sliding-window walk-forward splits.
Never uses random splits — always trains on past, tests on future.
"""

import numpy as np
import pandas as pd


class WalkForwardCV:
    """Walk-forward cross-validation splitter compatible with scikit-learn's CV interface.

    Splits data chronologically: each fold trains on all data before the test
    window, then tests on the next `test_days` of data.

    Args:
        n_splits: Number of train/test folds.
        test_days: Number of trading days per test fold.
        min_train_days: Minimum trading days required for the first training window.
        embargo_days: Gap between train and test to prevent information leakage
                      from overlapping target windows (e.g., if target is fwd_ret_6,
                      the last 6 bars of training could overlap with test targets).
        expanding: If True, training window expands from the start of data.
                   If False, training window slides with fixed size.

    The splitter works on the row-index level and uses a `date` array to
    determine day boundaries. Pass the date column when calling `split()`.
    """

    def __init__(
        self,
        n_splits: int = 5,
        test_days: int = 20,
        min_train_days: int = 60,
        embargo_days: int = 1,
        expanding: bool = True,
    ):
        self.n_splits = n_splits
        self.test_days = test_days
        self.min_train_days = min_train_days
        self.embargo_days = embargo_days
        self.expanding = expanding

    def split(self, X, y=None, dates=None):
        """Yield (train_indices, test_indices) tuples.

        Args:
            X: Feature matrix (used only for length).
            y: Ignored (present for scikit-learn compatibility).
            dates: Array-like of dates corresponding to rows in X.
                   Required — used to determine day boundaries.

        Yields:
            (train_idx, test_idx) numpy arrays of integer indices.
        """
        if dates is None:
            raise ValueError(
                "WalkForwardCV requires a `dates` argument. "
                "Pass the date column: cv.split(X, dates=df['timestamp'].dt.date)"
            )

        dates = np.asarray(dates)
        unique_dates = np.sort(np.unique(dates))
        n_dates = len(unique_dates)

        # Calculate how many dates we need total
        total_needed = self.min_train_days + self.n_splits * self.test_days
        if n_dates < total_needed:
            raise ValueError(
                f"Not enough data: have {n_dates} unique dates, need at least "
                f"{total_needed} (min_train={self.min_train_days} + "
                f"{self.n_splits}×test={self.test_days})"
            )

        # Work backwards from the end: last n_splits * test_days are for testing
        # Each fold gets test_days consecutive days
        test_end_idx = n_dates  # exclusive end of last test fold
        folds = []

        for i in range(self.n_splits - 1, -1, -1):
            test_start_date_idx = test_end_idx - self.test_days
            test_dates = unique_dates[test_start_date_idx:test_end_idx]

            # Training ends before embargo
            train_end_date_idx = test_start_date_idx - self.embargo_days
            if self.expanding:
                train_start_date_idx = 0
            else:
                train_start_date_idx = max(0, train_end_date_idx - self.min_train_days)

            if train_end_date_idx <= train_start_date_idx:
                test_end_idx = test_start_date_idx
                continue

            train_dates = unique_dates[train_start_date_idx:train_end_date_idx]

            # Convert date ranges to row indices
            train_mask = np.isin(dates, train_dates)
            test_mask = np.isin(dates, test_dates)

            train_idx = np.where(train_mask)[0]
            test_idx = np.where(test_mask)[0]

            if len(train_idx) > 0 and len(test_idx) > 0:
                folds.append((train_idx, test_idx))

            test_end_idx = test_start_date_idx

        # Reverse so folds go from earliest to latest
        folds.reverse()

        for train_idx, test_idx in folds:
            yield train_idx, test_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def __repr__(self):
        return (
            f"WalkForwardCV(n_splits={self.n_splits}, test_days={self.test_days}, "
            f"min_train_days={self.min_train_days}, embargo_days={self.embargo_days}, "
            f"expanding={self.expanding})"
        )
