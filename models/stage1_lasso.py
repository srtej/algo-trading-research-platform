"""
Stage 1: Feature selection via Lasso / Elastic Net with walk-forward cross-validation.

Cuts ~194 candidate features down to the ones with non-zero coefficients.
Uses walk-forward CV (never random splits) per the overfitting safeguards.

Usage:
    from models import run_stage1
    results = run_stage1(df, target_col="target_fwd_ret_6")
"""

import json
import os
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, Lasso, lasso_path, enet_path
from sklearn.preprocessing import StandardScaler

from models.walk_forward import WalkForwardCV

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "data", "processed", "models", "stage1")

# Columns that are metadata, not features
META_COLS = {
    "timestamp", "ticker", "open", "high", "low", "close",
    "volume", "vwap", "trade_count",
}


@dataclass
class Stage1Results:
    """Container for Stage 1 Lasso/Elastic Net results."""
    model_type: str  # "lasso" or "elasticnet"
    n_features_in: int
    n_features_selected: int
    selected_features: list[str]
    feature_coefs: dict[str, float]  # feature_name -> coefficient
    alpha: float  # regularization strength chosen by CV
    l1_ratio: float | None  # only for elastic net
    fold_scores: list[dict]  # per-fold metrics
    mean_test_r2: float
    std_test_r2: float
    mean_test_mae: float
    # Fraction of CV folds that selected each feature (1.0 = selected every fold)
    feature_selection_freq: dict[str, float] = field(default_factory=dict)

    def save(self, path: str | None = None) -> str:
        if path is None:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            path = os.path.join(RESULTS_DIR, f"{self.model_type}_results.json")
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        return path


def _print_results(r: Stage1Results) -> None:
    lines = [
        f"Stage 1 {r.model_type.title()} Results",
        f"{'=' * 40}",
        f"Features in: {r.n_features_in} → selected: {r.n_features_selected}",
        f"Alpha: {r.alpha:.6f}",
    ]
    if r.l1_ratio is not None:
        lines.append(f"L1 ratio: {r.l1_ratio:.2f}")
    lines.extend([
        f"Walk-forward CV R²: {r.mean_test_r2:.4f} ± {r.std_test_r2:.4f}",
        f"Walk-forward CV MAE: {r.mean_test_mae:.6f}",
        "",
        "Top features by |coefficient|:",
    ])
    for name, coef in sorted(r.feature_coefs.items(), key=lambda x: abs(x[1]), reverse=True)[:30]:
        lines.append(f"  {coef:+.6f}  {name}")
    print("\n".join(lines))


def _get_feature_cols(df: pd.DataFrame) -> list[str]:
    """Identify feature columns (everything except metadata and targets)."""
    return [
        c for c in df.columns
        if c not in META_COLS and not c.startswith("target_")
    ]


def _prepare_data(df: pd.DataFrame, target_col: str):
    """Extract feature matrix X, target y, and dates. Drops rows with NaN targets."""
    feature_cols = _get_feature_cols(df)

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. "
            f"Available target columns: {[c for c in df.columns if c.startswith('target_')]}"
        )

    # Drop rows where target is NaN (end-of-day bars with no forward return)
    mask = df[target_col].notna()
    df_clean = df.loc[mask].copy()

    if df_clean.empty:
        raise ValueError("No rows remain after dropping NaN targets")

    X = df_clean[feature_cols]
    y = df_clean[target_col]
    dates = df_clean["timestamp"].dt.date

    # Check for remaining NaN in features (shouldn't happen after warmup drop, but be safe)
    nan_cols = X.columns[X.isna().any()].tolist()
    if nan_cols:
        warnings.warn(
            f"Found NaN in {len(nan_cols)} feature columns after cleanup: {nan_cols[:5]}... "
            f"Filling with 0 (these are likely from cross-ticker alignment)."
        )
        X = X.fillna(0)

    return X, y, dates, feature_cols


def _evaluate_fold(model, scaler, X_train, y_train, X_test, y_test):
    """Fit on train, predict on test, return metrics."""
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)

    # R² score
    ss_res = np.sum((y_test - y_pred) ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    # MAE
    mae = np.mean(np.abs(y_test - y_pred))

    # Non-zero features and their names (for selection stability tracking)
    nonzero_mask = model.coef_ != 0
    n_nonzero = int(np.sum(nonzero_mask))
    col_names = list(X_train.columns) if hasattr(X_train, "columns") else []
    selected_in_fold = [col_names[i] for i, nz in enumerate(nonzero_mask) if nz] if col_names else []

    return {
        "r2": float(r2),
        "mae": float(mae),
        "n_nonzero": n_nonzero,
        "selected_features": selected_in_fold,
        "train_size": len(y_train),
        "test_size": len(y_test),
    }


def _find_best_alpha(
    X: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    model_type: str,
    cv: WalkForwardCV,
    l1_ratio: float = 0.5,
    n_alphas: int = 50,
    sparsity_penalty: float = 0.02,
) -> tuple[float, float | None]:
    """Find alpha using sparsity-penalized walk-forward CV score.

    Uses the regularisation path (warm starts) so all alphas are evaluated
    efficiently in one pass per fold.

    Adjusted score = mean_cv_R² − sparsity_penalty × (mean_n_nonzero / n_features)

    This prefers solutions with fewer features when R² is similar, directly
    addressing the failure mode where CV picks a small alpha that passes 80+
    weak features through to Stage 2.

    sparsity_penalty calibration guide:
      0.005 — light nudge toward sparsity (behaviorally close to plain CV)
      0.02  — moderate: ~20 features preferred over ~80 at equal R² (default)
      0.05  — aggressive: only keep features with clear individual signal
    """
    n_features = X.shape[1]
    splits = list(cv.split(X, dates=dates))

    # Build alpha grid from the first fold's training data using the path.
    # This mirrors how sklearn's LassoCV generates its grid internally.
    scaler0 = StandardScaler()
    X0_s = scaler0.fit_transform(X[splits[0][0]])
    y0 = y[splits[0][0]]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        if model_type == "lasso":
            alphas_grid, _, _ = lasso_path(X0_s, y0, n_alphas=n_alphas)
        else:
            alphas_grid, _, _ = enet_path(X0_s, y0, l1_ratio=l1_ratio, n_alphas=n_alphas)

    # For each fold × each alpha: accumulate R² and feature count
    fold_r2s = np.zeros((len(splits), len(alphas_grid)))
    fold_nonzeros = np.zeros((len(splits), len(alphas_grid)))

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X[train_idx])
        X_test_s = scaler.transform(X[test_idx])
        y_train = y[train_idx]
        y_test = y[test_idx]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            if model_type == "lasso":
                _, coefs, _ = lasso_path(
                    X_train_s, y_train, alphas=alphas_grid, max_iter=10000
                )
            else:
                _, coefs, _ = enet_path(
                    X_train_s, y_train, alphas=alphas_grid,
                    l1_ratio=l1_ratio, max_iter=10000
                )
        # coefs: (n_features, n_alphas)
        y_preds = X_test_s @ coefs          # (n_test, n_alphas)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        for j in range(len(alphas_grid)):
            ss_res = np.sum((y_test - y_preds[:, j]) ** 2)
            fold_r2s[fold_i, j] = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            fold_nonzeros[fold_i, j] = int(np.sum(coefs[:, j] != 0))

    mean_r2s = fold_r2s.mean(axis=0)
    mean_nonzeros = fold_nonzeros.mean(axis=0)

    # Penalised score: reward R², penalise feature bloat
    adj_scores = mean_r2s - sparsity_penalty * (mean_nonzeros / n_features)
    best_idx = int(np.argmax(adj_scores))
    best_alpha = float(alphas_grid[best_idx])

    return best_alpha, l1_ratio if model_type == "elasticnet" else None


def run_stage1(
    df: pd.DataFrame,
    target_col: str = "target_fwd_ret_6",
    model_type: str = "elasticnet",
    l1_ratio: float | list[float] = 0.5,
    n_splits: int = 5,
    test_days: int = 20,
    min_train_days: int = 60,
    embargo_days: int = 1,
    n_alphas: int = 50,
    sparsity_penalty: float = 0.02,
    save: bool = True,
) -> Stage1Results:
    """Run Stage 1 feature selection with walk-forward cross-validation.

    Args:
        df: Feature matrix from build_features() with target column.
        target_col: Name of the target column (must start with 'target_').
        model_type: 'lasso' or 'elasticnet'. Elastic Net is recommended when
                    features are correlated (trading indicators usually are).
        l1_ratio: Elastic Net mixing parameter. 1.0 = pure Lasso, 0.0 = pure Ridge.
                  Can be a list to search over (e.g., [0.1, 0.3, 0.5, 0.7, 0.9]).
        n_splits: Number of walk-forward CV folds.
        test_days: Trading days per test fold.
        min_train_days: Minimum training days for first fold.
        embargo_days: Gap days between train/test to prevent target leakage.
        n_alphas: Number of alpha values to try in CV grid.
        save: Save results JSON to data/processed/models/stage1/.

    Returns:
        Stage1Results with selected features, coefficients, and CV scores.
    """
    print(f"Stage 1: {model_type.title()} feature selection")
    print(f"{'=' * 50}")

    # Prepare data
    X, y, dates, feature_cols = _prepare_data(df, target_col)
    print(f"Data: {len(X)} rows, {len(feature_cols)} features")
    print(f"Target: {target_col}")
    print(f"Date range: {dates.min()} to {dates.max()}")
    print(f"Unique dates: {len(np.unique(dates))}")

    # Set up walk-forward CV
    cv = WalkForwardCV(
        n_splits=n_splits,
        test_days=test_days,
        min_train_days=min_train_days,
        embargo_days=embargo_days,
    )

    # Standardize features for alpha search
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Find best alpha via walk-forward CV
    print(f"\nSearching for best alpha ({n_alphas} candidates, {n_splits} folds, "
          f"sparsity_penalty={sparsity_penalty})...")
    best_alpha, best_l1 = _find_best_alpha(
        X_scaled, y.values, np.asarray(dates),
        model_type, cv, l1_ratio, n_alphas, sparsity_penalty,
    )
    print(f"Best alpha: {best_alpha:.6f}")
    if best_l1 is not None:
        print(f"Best l1_ratio: {best_l1:.2f}")

    # Evaluate each fold with the best alpha
    print(f"\nEvaluating {n_splits} walk-forward folds...")
    if model_type == "lasso":
        final_model_cls = lambda: Lasso(alpha=best_alpha, max_iter=10000, random_state=42)
    else:
        final_model_cls = lambda: ElasticNet(
            alpha=best_alpha, l1_ratio=best_l1 or l1_ratio,
            max_iter=10000, random_state=42,
        )

    fold_scores = []
    for i, (train_idx, test_idx) in enumerate(cv.split(X, dates=dates)):
        fold_model = final_model_cls()
        fold_scaler = StandardScaler()

        metrics = _evaluate_fold(
            fold_model, fold_scaler,
            X.iloc[train_idx], y.iloc[train_idx],
            X.iloc[test_idx], y.iloc[test_idx],
        )
        fold_scores.append(metrics)
        print(
            f"  Fold {i + 1}: R²={metrics['r2']:.4f}, "
            f"MAE={metrics['mae']:.6f}, "
            f"non-zero={metrics['n_nonzero']}, "
            f"train={metrics['train_size']}, test={metrics['test_size']}"
        )

    # Fit final model on all data to get definitive feature selection
    print("\nFitting final model on full training data...")
    final_model = final_model_cls()
    final_scaler = StandardScaler()
    X_final = final_scaler.fit_transform(X)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        final_model.fit(X_final, y)

    # Extract selected features
    coefs = final_model.coef_
    nonzero_mask = coefs != 0
    selected = [feature_cols[i] for i in range(len(feature_cols)) if nonzero_mask[i]]
    coef_dict = {
        feature_cols[i]: float(coefs[i])
        for i in range(len(feature_cols))
        if nonzero_mask[i]
    }

    # Aggregate fold metrics
    r2_scores = [f["r2"] for f in fold_scores]
    mae_scores = [f["mae"] for f in fold_scores]

    # Feature selection stability: fraction of folds that selected each feature
    n_folds = len(fold_scores)
    selection_counts = Counter()
    for fs in fold_scores:
        selection_counts.update(fs.get("selected_features", []))
    selection_freq = {feat: selection_counts[feat] / n_folds for feat in feature_cols if selection_counts[feat] > 0}

    results = Stage1Results(
        model_type=model_type,
        n_features_in=len(feature_cols),
        n_features_selected=len(selected),
        selected_features=selected,
        feature_coefs=coef_dict,
        alpha=best_alpha,
        l1_ratio=best_l1,
        fold_scores=fold_scores,
        mean_test_r2=float(np.mean(r2_scores)),
        std_test_r2=float(np.std(r2_scores)),
        mean_test_mae=float(np.mean(mae_scores)),
        feature_selection_freq=selection_freq,
    )

    print()
    _print_results(results)

    if save:
        path = results.save()
        print(f"\nResults saved to {path}")

    return results
