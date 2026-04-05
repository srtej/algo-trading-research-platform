"""
Stage 2: Nonlinear modeling via gradient boosted trees with walk-forward CV
and SHAP interpretation.

Takes the feature survivors from Stage 1 (Lasso/Elastic Net) and fits gradient
boosted trees to capture interactions and nonlinear effects. SHAP values
decompose predictions into per-feature contributions.

Uses scikit-learn's HistGradientBoostingRegressor (histogram-based gradient
boosting, similar to LightGBM/XGBoost) for portability. Falls back gracefully
without needing OpenMP/libomp.

Usage:
    from models import run_stage2
    results = run_stage2(df, features=stage1_results.selected_features,
                         target_col="target_fwd_ret_6")
"""

import json
import os
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from models.walk_forward import WalkForwardCV

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "data", "processed", "models", "stage2")

# Columns that are metadata, not features
META_COLS = {
    "timestamp", "ticker", "open", "high", "low", "close",
    "volume", "vwap", "trade_count",
}


@dataclass
class Stage2Results:
    """Container for Stage 2 gradient boosting + SHAP results."""
    target_col: str
    n_features: int
    features_used: list[str]
    model_params: dict
    fold_scores: list[dict]  # per-fold metrics
    mean_test_r2: float
    std_test_r2: float
    mean_test_mae: float
    mean_train_r2: float  # to check for overfitting gap
    shap_importance: dict[str, float]  # feature -> mean |SHAP|
    shap_direction: dict[str, float]  # feature -> SHAP-weighted sign (+ = positive predictor)
    shap_interactions_top: list[dict] | None  # top feature interaction pairs

    def summary(self) -> str:
        lines = [
            f"Stage 2 Gradient Boosting + SHAP Results",
            f"{'=' * 50}",
            f"Target: {self.target_col}",
            f"Features used: {self.n_features}",
            f"Walk-forward CV R² (test):  {self.mean_test_r2:.4f} ± {self.std_test_r2:.4f}",
            f"Walk-forward CV R² (train): {self.mean_train_r2:.4f}",
            f"Walk-forward CV MAE (test): {self.mean_test_mae:.6f}",
            f"Overfit gap (train - test): {self.mean_train_r2 - self.mean_test_r2:.4f}",
            "",
            "SHAP Feature Importance (mean |SHAP value|):",
        ]
        sorted_imp = sorted(
            self.shap_importance.items(), key=lambda x: x[1], reverse=True
        )
        for name, imp in sorted_imp:
            direction = self.shap_direction.get(name, 0)
            arrow = "↑" if direction > 0 else "↓" if direction < 0 else "—"
            lines.append(f"  {imp:.6f}  {arrow} {name}")

        if self.shap_interactions_top:
            lines.extend(["", "Top Feature Interactions (SHAP interaction values):"])
            for pair in self.shap_interactions_top[:10]:
                lines.append(
                    f"  {pair['strength']:.6f}  {pair['feature_1']} × {pair['feature_2']}"
                )

        return "\n".join(lines)

    def save(self, path: str | None = None) -> str:
        if path is None:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            target_tag = self.target_col.replace("target_", "")
            path = os.path.join(RESULTS_DIR, f"gbm_{target_tag}_results.json")
        data = {
            "target_col": self.target_col,
            "n_features": self.n_features,
            "features_used": self.features_used,
            "model_params": self.model_params,
            "fold_scores": self.fold_scores,
            "mean_test_r2": self.mean_test_r2,
            "std_test_r2": self.std_test_r2,
            "mean_test_mae": self.mean_test_mae,
            "mean_train_r2": self.mean_train_r2,
            "shap_importance": self.shap_importance,
            "shap_direction": self.shap_direction,
            "shap_interactions_top": self.shap_interactions_top,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path


def _prepare_data(df: pd.DataFrame, features: list[str], target_col: str):
    """Extract feature matrix, target, and dates. Drops NaN targets."""
    if target_col not in df.columns:
        available = [c for c in df.columns if c.startswith("target_")]
        raise ValueError(
            f"Target column '{target_col}' not found. Available: {available}"
        )

    missing_feats = [f for f in features if f not in df.columns]
    if missing_feats:
        raise ValueError(f"Features not found in DataFrame: {missing_feats}")

    mask = df[target_col].notna()
    df_clean = df.loc[mask].copy()

    if df_clean.empty:
        raise ValueError("No rows remain after dropping NaN targets")

    X = df_clean[features]
    y = df_clean[target_col]
    dates = df_clean["timestamp"].dt.date

    nan_cols = X.columns[X.isna().any()].tolist()
    if nan_cols:
        warnings.warn(
            f"Found NaN in {len(nan_cols)} feature columns. Filling with 0."
        )
        X = X.fillna(0)

    return X, y, dates


def _compute_r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else 0.0


def _build_model(params: dict) -> HistGradientBoostingRegressor:
    """Create a HistGradientBoostingRegressor with the given params."""
    return HistGradientBoostingRegressor(
        max_depth=params.get("max_depth", 4),
        learning_rate=params.get("learning_rate", 0.05),
        max_iter=params.get("max_iter", 500),
        min_samples_leaf=params.get("min_samples_leaf", 20),
        l2_regularization=params.get("l2_regularization", 1.0),
        max_features=params.get("max_features", 0.8),
        early_stopping=params.get("early_stopping", True),
        n_iter_no_change=params.get("n_iter_no_change", 30),
        validation_fraction=params.get("validation_fraction", 0.15),
        random_state=params.get("random_state", 42),
        verbose=0,
    )


def _evaluate_fold(params, X_train, y_train, X_test, y_test):
    """Fit on train, evaluate on test. Returns model and metrics."""
    model = _build_model(params)
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)
    y_pred_train = model.predict(X_train)

    test_r2 = _compute_r2(y_test.values, y_pred_test)
    train_r2 = _compute_r2(y_train.values, y_pred_train)
    test_mae = float(mean_absolute_error(y_test, y_pred_test))
    n_iter = model.n_iter_

    metrics = {
        "test_r2": float(test_r2),
        "train_r2": float(train_r2),
        "test_mae": float(test_mae),
        "n_iterations": int(n_iter),
        "train_size": len(y_train),
        "test_size": len(y_test),
    }

    return model, metrics


def _compute_shap(model, X, features):
    """Compute SHAP values and return importance + direction dicts."""
    import shap

    # Use TreeExplainer for fast exact SHAP on tree models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # Mean absolute SHAP = feature importance
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    importance = {features[i]: float(mean_abs_shap[i]) for i in range(len(features))}

    # SHAP-weighted direction: correlation between feature values and SHAP values
    direction = {}
    X_arr = X.values if hasattr(X, "values") else X
    for i, feat in enumerate(features):
        corr = np.corrcoef(X_arr[:, i], shap_values[:, i])[0, 1]
        direction[feat] = float(corr) if not np.isnan(corr) else 0.0

    return importance, direction, shap_values


def _compute_shap_interactions(model, X_sample, features, top_n=10):
    """Compute SHAP interaction values on a sample of data."""
    import shap

    explainer = shap.TreeExplainer(model)

    try:
        interaction_values = explainer.shap_interaction_values(X_sample)
    except Exception as e:
        warnings.warn(f"SHAP interaction computation failed: {e}")
        return None

    # Average absolute interaction values across samples
    mean_interactions = np.mean(np.abs(interaction_values), axis=0)

    # Extract top off-diagonal pairs
    pairs = []
    n_feats = len(features)
    for i in range(n_feats):
        for j in range(i + 1, n_feats):
            pairs.append({
                "feature_1": features[i],
                "feature_2": features[j],
                "strength": float(mean_interactions[i, j]),
            })

    pairs.sort(key=lambda x: x["strength"], reverse=True)
    return pairs[:top_n]


def run_stage2(
    df: pd.DataFrame,
    features: list[str],
    target_col: str = "target_fwd_ret_6",
    n_splits: int = 5,
    test_days: int = 20,
    min_train_days: int = 60,
    embargo_days: int = 1,
    gbm_params: dict | None = None,
    compute_interactions: bool = True,
    interaction_sample_size: int = 2000,
    save: bool = True,
) -> Stage2Results:
    """Run Stage 2 gradient boosting + SHAP with walk-forward cross-validation.

    Args:
        df: Feature matrix with target column.
        features: List of feature columns to use (Stage 1 survivors).
        target_col: Name of the target column.
        n_splits: Number of walk-forward CV folds.
        test_days: Trading days per test fold.
        min_train_days: Minimum training days for first fold.
        embargo_days: Gap days between train/test.
        gbm_params: Model parameters override. Defaults to conservative settings
                    designed to avoid overfitting on small feature sets.
        compute_interactions: Compute SHAP interaction values (slower but
                             reveals feature pairs like "RSI matters more
                             when volume is high").
        interaction_sample_size: Number of rows to sample for interaction
                                computation (full dataset is slow).
        save: Save results JSON to data/processed/models/stage2/.

    Returns:
        Stage2Results with SHAP importance, directions, and interactions.
    """
    print(f"Stage 2: Gradient Boosting + SHAP")
    print(f"{'=' * 50}")

    X, y, dates = _prepare_data(df, features, target_col)
    print(f"Data: {len(X)} rows, {len(features)} features")
    print(f"Target: {target_col}")
    print(f"Date range: {dates.min()} to {dates.max()}")

    # Default params: heavily regularized to avoid overfitting.
    # Initial testing showed max_depth=4 produced 0.88+ overfit gaps (train R²
    # ~0.65, test R² ~ -0.22). These conservative defaults keep the gap < 0.02.
    default_params = {
        "max_depth": 2,
        "learning_rate": 0.01,
        "max_iter": 300,
        "min_samples_leaf": 100,
        "l2_regularization": 10.0,
        "max_features": 0.6,
        "early_stopping": True,
        "n_iter_no_change": 15,
        "validation_fraction": 0.15,
        "random_state": 42,
    }
    if gbm_params:
        default_params.update(gbm_params)
    params = default_params

    # Walk-forward CV
    cv = WalkForwardCV(
        n_splits=n_splits,
        test_days=test_days,
        min_train_days=min_train_days,
        embargo_days=embargo_days,
    )

    print(f"\nModel params: max_depth={params['max_depth']}, "
          f"lr={params['learning_rate']}, max_iter={params['max_iter']}, "
          f"min_samples_leaf={params['min_samples_leaf']}")
    print(f"\nEvaluating {n_splits} walk-forward folds...")

    fold_scores = []
    fold_models = []
    for i, (train_idx, test_idx) in enumerate(cv.split(X, dates=dates)):
        model, metrics = _evaluate_fold(
            params,
            X.iloc[train_idx], y.iloc[train_idx],
            X.iloc[test_idx], y.iloc[test_idx],
        )
        fold_scores.append(metrics)
        fold_models.append(model)
        print(
            f"  Fold {i + 1}: test_R²={metrics['test_r2']:.4f}, "
            f"train_R²={metrics['train_r2']:.4f}, "
            f"MAE={metrics['test_mae']:.6f}, "
            f"iters={metrics['n_iterations']}, "
            f"train={metrics['train_size']}, test={metrics['test_size']}"
        )

    # Aggregate metrics
    test_r2s = [f["test_r2"] for f in fold_scores]
    train_r2s = [f["train_r2"] for f in fold_scores]
    test_maes = [f["test_mae"] for f in fold_scores]

    mean_test_r2 = float(np.mean(test_r2s))
    std_test_r2 = float(np.std(test_r2s))
    mean_train_r2 = float(np.mean(train_r2s))
    mean_test_mae = float(np.mean(test_maes))

    print(f"\nMean test R²:  {mean_test_r2:.4f} ± {std_test_r2:.4f}")
    print(f"Mean train R²: {mean_train_r2:.4f}")
    print(f"Overfit gap:   {mean_train_r2 - mean_test_r2:.4f}")

    # Fit final model on all data for SHAP analysis
    print("\nFitting final model on full data for SHAP analysis...")
    # Disable internal early stopping for the final fit (no validation split)
    final_params = params.copy()
    final_params["early_stopping"] = False
    # Use the median iteration count from CV folds
    median_iters = int(np.median([f["n_iterations"] for f in fold_scores]))
    final_params["max_iter"] = median_iters
    print(f"  Using {median_iters} iterations (median from CV folds)")

    final_model = _build_model(final_params)
    final_model.fit(X, y)

    # SHAP analysis
    print("Computing SHAP values...")
    importance, direction, shap_values = _compute_shap(
        final_model, X, list(features)
    )

    # SHAP interactions (on a sample for speed)
    interactions = None
    if compute_interactions and len(features) > 1:
        sample_size = min(interaction_sample_size, len(X))
        print(f"Computing SHAP interaction values (sample={sample_size})...")
        sample_idx = np.random.RandomState(42).choice(
            len(X), size=sample_size, replace=False
        )
        X_sample = X.iloc[sample_idx]
        interactions = _compute_shap_interactions(
            final_model, X_sample, list(features)
        )

    # Record params for saving
    params_for_save = {k: v for k, v in params.items()}
    params_for_save["final_iterations"] = median_iters

    results = Stage2Results(
        target_col=target_col,
        n_features=len(features),
        features_used=list(features),
        model_params=params_for_save,
        fold_scores=fold_scores,
        mean_test_r2=mean_test_r2,
        std_test_r2=std_test_r2,
        mean_test_mae=mean_test_mae,
        mean_train_r2=mean_train_r2,
        shap_importance=importance,
        shap_direction=direction,
        shap_interactions_top=interactions,
    )

    print(f"\n{results.summary()}")

    if save:
        path = results.save()
        print(f"\nResults saved to {path}")

    return results
