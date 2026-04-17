"""Tests for models/stage1_lasso.py — Lasso/Elastic Net feature selection.

Tests verify:
- Data preparation (target validation, NaN handling)
- Feature column identification
- Fold evaluation metrics
- End-to-end Stage 1 with synthetic data
- Stage1Results serialization
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from models.stage1_lasso import (
    _get_feature_cols, _prepare_data, _evaluate_fold, Stage1Results, run_stage1,
    META_COLS,
)


class TestGetFeatureCols:
    def test_excludes_meta_columns(self):
        df = pd.DataFrame({
            "timestamp": [1], "ticker": ["A"], "open": [1], "high": [1],
            "low": [1], "close": [1], "volume": [1], "vwap": [1],
            "trade_count": [1], "feat_a": [1], "feat_b": [1],
            "target_fwd_ret_6": [1],
        })
        result = _get_feature_cols(df)
        assert "feat_a" in result
        assert "feat_b" in result
        assert "timestamp" not in result
        assert "ticker" not in result
        assert "close" not in result
        assert "target_fwd_ret_6" not in result

    def test_no_target_in_features(self):
        df = pd.DataFrame({
            "timestamp": [1], "ticker": ["A"], "open": [1], "high": [1],
            "low": [1], "close": [1], "volume": [1], "vwap": [1],
            "trade_count": [1], "feat_a": [1],
            "target_fwd_ret_1": [1], "target_fwd_dir_6": [1],
        })
        result = _get_feature_cols(df)
        assert not any(c.startswith("target_") for c in result)


class TestPrepareData:
    def test_missing_target_raises(self, feature_matrix_for_modeling):
        with pytest.raises(ValueError, match="not found"):
            _prepare_data(feature_matrix_for_modeling, "target_nonexistent")

    def test_drops_nan_targets(self, feature_matrix_for_modeling):
        X, y, dates, _ = _prepare_data(feature_matrix_for_modeling, "target_fwd_ret_6")
        assert y.notna().all()
        assert len(y) < len(feature_matrix_for_modeling)

    def test_returns_correct_shapes(self, feature_matrix_for_modeling):
        X, y, dates, feature_cols = _prepare_data(
            feature_matrix_for_modeling, "target_fwd_ret_6"
        )
        assert X.shape[1] == len(feature_cols)
        assert len(X) == len(y) == len(dates)

    def test_all_nan_target_raises(self):
        df = pd.DataFrame({
            "timestamp": pd.date_range("2024-01-01", periods=10, freq="5min"),
            "ticker": "A", "open": 1, "high": 1, "low": 1, "close": 1,
            "volume": 1, "vwap": 1, "trade_count": 1,
            "feat_a": range(10),
            "target_fwd_ret_6": [np.nan] * 10,
        })
        with pytest.raises(ValueError, match="No rows remain"):
            _prepare_data(df, "target_fwd_ret_6")


class TestEvaluateFold:
    def test_returns_expected_keys(self):
        from sklearn.linear_model import Lasso
        from sklearn.preprocessing import StandardScaler

        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = np.random.randn(100)
        X_test = np.random.randn(20, 5)
        y_test = np.random.randn(20)

        model = Lasso(alpha=0.01, random_state=42)
        scaler = StandardScaler()
        metrics = _evaluate_fold(model, scaler, X_train, y_train, X_test, y_test)

        assert "r2" in metrics
        assert "mae" in metrics
        assert "n_nonzero" in metrics
        assert "train_size" in metrics
        assert "test_size" in metrics
        assert metrics["train_size"] == 100
        assert metrics["test_size"] == 20

    def test_mae_non_negative(self):
        from sklearn.linear_model import Lasso
        from sklearn.preprocessing import StandardScaler

        np.random.seed(42)
        model = Lasso(alpha=0.01, random_state=42)
        scaler = StandardScaler()
        metrics = _evaluate_fold(
            model, scaler,
            np.random.randn(100, 3), np.random.randn(100),
            np.random.randn(20, 3), np.random.randn(20),
        )
        assert metrics["mae"] >= 0


class TestRunStage1:
    def test_end_to_end_lasso(self, feature_matrix_for_modeling):
        results = run_stage1(
            feature_matrix_for_modeling,
            target_col="target_fwd_ret_6",
            model_type="lasso",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            n_alphas=10,
            save=False,
        )
        assert isinstance(results, Stage1Results)
        assert results.model_type == "lasso"
        assert results.n_features_in == 3
        assert results.n_features_selected <= results.n_features_in
        assert len(results.fold_scores) == 3
        assert results.mean_test_mae >= 0

    def test_end_to_end_elasticnet(self, feature_matrix_for_modeling):
        results = run_stage1(
            feature_matrix_for_modeling,
            target_col="target_fwd_ret_6",
            model_type="elasticnet",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            n_alphas=10,
            save=False,
        )
        assert isinstance(results, Stage1Results)
        assert results.model_type == "elasticnet"
        assert results.l1_ratio is not None

    def test_selected_features_subset_of_input(self, feature_matrix_for_modeling):
        results = run_stage1(
            feature_matrix_for_modeling,
            target_col="target_fwd_ret_6",
            model_type="lasso",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            n_alphas=10,
            save=False,
        )
        feature_cols = ["feat_momentum", "feat_volume", "feat_volatility"]
        for feat in results.selected_features:
            assert feat in feature_cols


class TestStage1Results:
    def test_summary_string(self, capsys):
        from models.stage1_lasso import _print_results
        results = Stage1Results(
            model_type="lasso",
            n_features_in=100,
            n_features_selected=10,
            selected_features=["feat_a", "feat_b"],
            feature_coefs={"feat_a": 0.5, "feat_b": -0.3},
            alpha=0.001,
            l1_ratio=None,
            fold_scores=[{"r2": 0.01, "mae": 0.005}],
            mean_test_r2=0.01,
            std_test_r2=0.005,
            mean_test_mae=0.005,
        )
        _print_results(results)
        out = capsys.readouterr().out
        assert "Lasso" in out
        assert "feat_a" in out

    def test_save_and_load(self):
        results = Stage1Results(
            model_type="lasso",
            n_features_in=50,
            n_features_selected=5,
            selected_features=["a", "b"],
            feature_coefs={"a": 0.1, "b": -0.2},
            alpha=0.01,
            l1_ratio=None,
            fold_scores=[],
            mean_test_r2=0.02,
            std_test_r2=0.01,
            mean_test_mae=0.005,
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            results.save(path)
            with open(path) as f:
                data = json.load(f)
            assert data["model_type"] == "lasso"
            assert data["selected_features"] == ["a", "b"]
            assert data["alpha"] == 0.01
        finally:
            os.unlink(path)
