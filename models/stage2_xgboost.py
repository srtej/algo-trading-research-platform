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
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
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
    # Cost-adjusted trading metrics (default 10 bps round-trip threshold)
    cost_threshold: float = 0.001
    mean_hit_rate: float = 0.0           # directional accuracy across all bars
    mean_hit_rate_filtered: float = 0.0  # directional accuracy on |pred| > threshold bars only
    mean_trade_frequency: float = 0.0   # fraction of bars that exceed the threshold
    mean_net_return_per_bar: float = 0.0  # mean P&L per bar after subtracting round-trip cost
    # Information Coefficient: Spearman rank-corr between predictions and actuals
    mean_ic: float = 0.0     # mean IC across folds
    std_ic: float = 0.0      # std of IC across folds
    icir: float = 0.0        # IC Information Ratio: mean_ic / std_ic
    # Breakdown by calendar year (keys are year strings e.g. "2023")
    per_year_r2: dict[str, float] = field(default_factory=dict)
    per_year_ic: dict[str, float] = field(default_factory=dict)
    # Breakdown by ticker (requires ticker column in input df)
    per_ticker_r2: dict[str, float] = field(default_factory=dict)
    per_ticker_ic: dict[str, float] = field(default_factory=dict)

    def save(self, path: str | None = None) -> str:
        if path is None:
            os.makedirs(RESULTS_DIR, exist_ok=True)
            target_tag = self.target_col.replace("target_", "")
            path = os.path.join(RESULTS_DIR, f"gbm_{target_tag}_results.json")
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)
        return path


def _print_results(r: Stage2Results) -> None:
    lines = [
        "Stage 2 Gradient Boosting + SHAP Results",
        f"{'=' * 50}",
        f"Target: {r.target_col}",
        f"Features used: {r.n_features}",
        f"Walk-forward CV R² (test):  {r.mean_test_r2:.4f} ± {r.std_test_r2:.4f}",
        f"Walk-forward CV R² (train): {r.mean_train_r2:.4f}",
        f"Walk-forward CV MAE (test): {r.mean_test_mae:.6f}",
        f"Overfit gap (train - test): {r.mean_train_r2 - r.mean_test_r2:.4f}",
        "",
        "SHAP Feature Importance (mean |SHAP value|):",
    ]
    for name, imp in sorted(r.shap_importance.items(), key=lambda x: x[1], reverse=True):
        direction = r.shap_direction.get(name, 0)
        arrow = "↑" if direction > 0 else "↓" if direction < 0 else "—"
        lines.append(f"  {imp:.6f}  {arrow} {name}")
    if r.shap_interactions_top:
        lines.extend(["", "Top Feature Interactions (SHAP interaction values):"])
        for pair in r.shap_interactions_top[:10]:
            lines.append(f"  {pair['strength']:.6f}  {pair['feature_1']} × {pair['feature_2']}")
    print("\n".join(lines))


def _prepare_data(df: pd.DataFrame, features: list[str], target_col: str):
    """Extract feature matrix, target, dates, and tickers. Drops NaN targets."""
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
    tickers = df_clean["ticker"] if "ticker" in df_clean.columns else None

    nan_cols = X.columns[X.isna().any()].tolist()
    if nan_cols:
        warnings.warn(
            f"Found NaN in {len(nan_cols)} feature columns. Filling with 0."
        )
        X = X.fillna(0)

    return X, y, dates, tickers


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


def _cost_metrics(y_true: np.ndarray, y_pred: np.ndarray, cost_threshold: float) -> dict:
    """Compute cost-adjusted trading metrics for one fold's test set.

    Simulates a simple long/short strategy: go long when pred > threshold,
    short when pred < -threshold, flat otherwise. Subtracts the round-trip
    cost from every executed trade.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    # Directional accuracy on all bars (ignoring magnitude)
    hit_rate = float(np.mean(np.sign(y_pred) == np.sign(y_true)))

    # Bars where conviction exceeds round-trip cost
    active = np.abs(y_pred) > cost_threshold
    trade_frequency = float(np.mean(active))

    if active.any():
        hit_rate_filtered = float(
            np.mean(np.sign(y_pred[active]) == np.sign(y_true[active]))
        )
        # P&L = actual_return × trade_direction − cost per trade
        pnl = np.sign(y_pred[active]) * y_true[active] - cost_threshold
        mean_net_return_per_bar = float(np.sum(pnl) / n)  # per bar, not per trade
    else:
        hit_rate_filtered = 0.0
        mean_net_return_per_bar = 0.0

    return {
        "hit_rate": hit_rate,
        "hit_rate_filtered": hit_rate_filtered,
        "trade_frequency": trade_frequency,
        "net_return_per_bar": mean_net_return_per_bar,
    }


def _evaluate_fold(params, X_train, y_train, X_test, y_test, cost_threshold: float = 0.001):
    """Fit on train, evaluate on test. Returns model, metrics, and test predictions."""
    model = _build_model(params)
    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)
    y_pred_train = model.predict(X_train)

    test_r2 = _compute_r2(y_test.values, y_pred_test)
    train_r2 = _compute_r2(y_train.values, y_pred_train)
    test_mae = float(mean_absolute_error(y_test, y_pred_test))
    n_iter = model.n_iter_

    # IC: Spearman rank-correlation between predictions and actuals
    ic_val = spearmanr(y_pred_test, y_test.values).statistic if len(y_test) > 2 else 0.0
    ic = float(ic_val) if not np.isnan(ic_val) else 0.0

    metrics = {
        "test_r2": float(test_r2),
        "train_r2": float(train_r2),
        "test_mae": float(test_mae),
        "n_iterations": int(n_iter),
        "train_size": len(y_train),
        "test_size": len(y_test),
        "ic": ic,
        **_cost_metrics(y_test.values, y_pred_test, cost_threshold),
    }

    return model, metrics, y_pred_test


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
    cost_threshold: float = 0.001,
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

    X, y, dates, tickers = _prepare_data(df, features, target_col)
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
    # Accumulate OOS predictions for cross-sectional breakdowns
    oos_y_true = []
    oos_y_pred = []
    oos_years = []
    oos_tickers = []

    for i, (train_idx, test_idx) in enumerate(cv.split(X, dates=dates)):
        model, metrics, y_pred_test = _evaluate_fold(
            params,
            X.iloc[train_idx], y.iloc[train_idx],
            X.iloc[test_idx], y.iloc[test_idx],
            cost_threshold=cost_threshold,
        )
        # Tag fold with test year (use mode year of test period)
        test_dates = dates.iloc[test_idx]
        test_year = int(pd.Series([d.year for d in test_dates]).mode()[0])
        metrics["test_year"] = test_year

        fold_scores.append(metrics)
        fold_models.append(model)

        oos_y_true.extend(y.iloc[test_idx].values)
        oos_y_pred.extend(y_pred_test)
        oos_years.extend([d.year for d in test_dates])
        if tickers is not None:
            oos_tickers.extend(tickers.iloc[test_idx].values)

        print(
            f"  Fold {i + 1} ({test_year}): test_R²={metrics['test_r2']:.4f}, "
            f"IC={metrics['ic']:.4f}, "
            f"train_R²={metrics['train_r2']:.4f}, "
            f"MAE={metrics['test_mae']:.6f}, "
            f"iters={metrics['n_iterations']}"
        )

    # Aggregate scalar metrics
    test_r2s = [f["test_r2"] for f in fold_scores]
    train_r2s = [f["train_r2"] for f in fold_scores]
    test_maes = [f["test_mae"] for f in fold_scores]
    fold_ics = [f["ic"] for f in fold_scores]

    mean_test_r2 = float(np.mean(test_r2s))
    std_test_r2 = float(np.std(test_r2s))
    mean_train_r2 = float(np.mean(train_r2s))
    mean_test_mae = float(np.mean(test_maes))

    mean_hit_rate = float(np.mean([f["hit_rate"] for f in fold_scores]))
    mean_hit_rate_filtered = float(np.mean([f["hit_rate_filtered"] for f in fold_scores]))
    mean_trade_frequency = float(np.mean([f["trade_frequency"] for f in fold_scores]))
    mean_net_return_per_bar = float(np.mean([f["net_return_per_bar"] for f in fold_scores]))

    # IC / ICIR
    mean_ic = float(np.mean(fold_ics))
    std_ic = float(np.std(fold_ics))
    icir = float(mean_ic / std_ic) if std_ic > 1e-9 else 0.0

    # Per-year breakdown from accumulated OOS predictions
    oos_y_true_arr = np.array(oos_y_true)
    oos_y_pred_arr = np.array(oos_y_pred)
    oos_years_arr = np.array(oos_years)

    per_year_r2: dict[str, float] = {}
    per_year_ic: dict[str, float] = {}
    for yr in sorted(set(oos_years_arr)):
        mask = oos_years_arr == yr
        yt, yp = oos_y_true_arr[mask], oos_y_pred_arr[mask]
        per_year_r2[str(yr)] = float(_compute_r2(yt, yp))
        ic_yr = spearmanr(yp, yt).statistic if mask.sum() > 2 else 0.0
        per_year_ic[str(yr)] = float(ic_yr) if not np.isnan(ic_yr) else 0.0

    # Per-ticker breakdown
    per_ticker_r2: dict[str, float] = {}
    per_ticker_ic: dict[str, float] = {}
    if oos_tickers:
        oos_tickers_arr = np.array(oos_tickers)
        for tkr in sorted(set(oos_tickers_arr)):
            mask = oos_tickers_arr == tkr
            if mask.sum() < 10:
                continue
            yt, yp = oos_y_true_arr[mask], oos_y_pred_arr[mask]
            per_ticker_r2[tkr] = float(_compute_r2(yt, yp))
            ic_t = spearmanr(yp, yt).statistic if mask.sum() > 2 else 0.0
            per_ticker_ic[tkr] = float(ic_t) if not np.isnan(ic_t) else 0.0

    print(f"\nMean test R²:  {mean_test_r2:.4f} ± {std_test_r2:.4f}")
    print(f"Mean train R²: {mean_train_r2:.4f}")
    print(f"Overfit gap:   {mean_train_r2 - mean_test_r2:.4f}")
    print(f"Mean IC:       {mean_ic:.4f} ± {std_ic:.4f}  (ICIR={icir:.2f})")
    if per_year_r2:
        year_str = "  ".join(f"{yr}: R²={r2:.4f} IC={per_year_ic[yr]:.4f}" for yr, r2 in sorted(per_year_r2.items()))
        print(f"Per-year:      {year_str}")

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
        cost_threshold=cost_threshold,
        mean_hit_rate=mean_hit_rate,
        mean_hit_rate_filtered=mean_hit_rate_filtered,
        mean_trade_frequency=mean_trade_frequency,
        mean_net_return_per_bar=mean_net_return_per_bar,
        mean_ic=mean_ic,
        std_ic=std_ic,
        icir=icir,
        per_year_r2=per_year_r2,
        per_year_ic=per_year_ic,
        per_ticker_r2=per_ticker_r2,
        per_ticker_ic=per_ticker_ic,
    )

    print()
    _print_results(results)

    if save:
        path = results.save()
        print(f"\nResults saved to {path}")

    return results
