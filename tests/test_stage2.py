"""Tests for models/stage2_xgboost.py — gradient boosting + SHAP.

Tests verify:
- Data preparation
- R² computation
- Model building with custom params
- End-to-end Stage 2 with synthetic data
- SHAP importance/direction output
- Stage2Results serialization
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from models.stage2_xgboost import (
    _prepare_data, _compute_r2, _build_model, Stage2Results, run_stage2,
)


class TestPrepareDataStage2:
    def test_missing_target_raises(self, feature_matrix_for_modeling):
        with pytest.raises(ValueError, match="not found"):
            _prepare_data(feature_matrix_for_modeling, ["feat_momentum"], "target_nonexistent")

    def test_missing_feature_raises(self, feature_matrix_for_modeling):
        with pytest.raises(ValueError, match="Features not found"):
            _prepare_data(
                feature_matrix_for_modeling,
                ["feat_momentum", "nonexistent_feat"],
                "target_fwd_ret_6",
            )

    def test_drops_nan_targets(self, feature_matrix_for_modeling):
        X, y, dates, _ = _prepare_data(
            feature_matrix_for_modeling,
            ["feat_momentum", "feat_volume"],
            "target_fwd_ret_6",
        )
        assert y.notna().all()

    def test_returns_only_specified_features(self, feature_matrix_for_modeling):
        features = ["feat_momentum", "feat_volume"]
        X, y, dates, _ = _prepare_data(
            feature_matrix_for_modeling, features, "target_fwd_ret_6"
        )
        assert list(X.columns) == features


class TestComputeR2:
    def test_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        assert _compute_r2(y, y) == pytest.approx(1.0)

    def test_mean_prediction_gives_zero(self):
        y = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.full_like(y, y.mean())
        assert _compute_r2(y, y_pred) == pytest.approx(0.0)

    def test_worse_than_mean_is_negative(self):
        y = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([10.0, 10.0, 10.0])
        assert _compute_r2(y, y_pred) < 0

    def test_constant_target_returns_zero(self):
        y = np.array([5.0, 5.0, 5.0])
        y_pred = np.array([5.0, 5.0, 5.0])
        # ss_tot = 0, should return 0.0 by convention
        assert _compute_r2(y, y_pred) == 0.0


class TestBuildModel:
    def test_default_params(self):
        model = _build_model({})
        assert model.max_depth == 4
        assert model.learning_rate == 0.05

    def test_custom_params(self):
        model = _build_model({"max_depth": 2, "learning_rate": 0.01})
        assert model.max_depth == 2
        assert model.learning_rate == 0.01


class TestRunStage2:
    def test_end_to_end(self, feature_matrix_for_modeling):
        features = ["feat_momentum", "feat_volume", "feat_volatility"]
        results = run_stage2(
            feature_matrix_for_modeling,
            features=features,
            target_col="target_fwd_ret_6",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            compute_interactions=False,  # Skip for speed
            save=False,
        )
        assert isinstance(results, Stage2Results)
        assert results.n_features == 3
        assert results.features_used == features
        assert len(results.fold_scores) == 3
        assert results.mean_test_mae >= 0

    def test_shap_importance_has_all_features(self, feature_matrix_for_modeling):
        features = ["feat_momentum", "feat_volume"]
        results = run_stage2(
            feature_matrix_for_modeling,
            features=features,
            target_col="target_fwd_ret_6",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            compute_interactions=False,
            save=False,
        )
        for feat in features:
            assert feat in results.shap_importance
            assert feat in results.shap_direction

    def test_shap_importance_non_negative(self, feature_matrix_for_modeling):
        features = ["feat_momentum", "feat_volume"]
        results = run_stage2(
            feature_matrix_for_modeling,
            features=features,
            target_col="target_fwd_ret_6",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            compute_interactions=False,
            save=False,
        )
        for imp in results.shap_importance.values():
            assert imp >= 0

    def test_overfit_gap_computed(self, feature_matrix_for_modeling):
        features = ["feat_momentum", "feat_volume"]
        results = run_stage2(
            feature_matrix_for_modeling,
            features=features,
            target_col="target_fwd_ret_6",
            n_splits=3,
            test_days=20,
            min_train_days=60,
            compute_interactions=False,
            save=False,
        )
        # mean_train_r2 should be populated
        assert results.mean_train_r2 is not None


class TestStage2Results:
    def test_summary_string(self, capsys):
        from models.stage2_xgboost import _print_results
        results = Stage2Results(
            target_col="target_fwd_ret_6",
            n_features=5,
            features_used=["a", "b"],
            model_params={"max_depth": 2},
            fold_scores=[],
            mean_test_r2=0.01,
            std_test_r2=0.005,
            mean_test_mae=0.005,
            mean_train_r2=0.02,
            shap_importance={"a": 0.1, "b": 0.05},
            shap_direction={"a": 0.5, "b": -0.3},
            shap_interactions_top=None,
        )
        _print_results(results)
        out = capsys.readouterr().out
        assert "Gradient Boosting" in out
        assert "Overfit gap" in out

    def test_save_and_load(self):
        results = Stage2Results(
            target_col="target_fwd_ret_6",
            n_features=2,
            features_used=["a", "b"],
            model_params={"max_depth": 2},
            fold_scores=[],
            mean_test_r2=0.01,
            std_test_r2=0.005,
            mean_test_mae=0.005,
            mean_train_r2=0.02,
            shap_importance={"a": 0.1},
            shap_direction={"a": 0.5},
            shap_interactions_top=None,
        )
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            results.save(path)
            with open(path) as f:
                data = json.load(f)
            assert data["target_col"] == "target_fwd_ret_6"
            assert data["n_features"] == 2
        finally:
            os.unlink(path)
