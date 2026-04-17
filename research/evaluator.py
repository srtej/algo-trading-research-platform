"""
Evaluator: computes a composite score from Stage1Results + Stage2Results and
extracts a compact summary dict for display and logging.

Scoring philosophy:
  Primary signal  — mean out-of-sample R² (higher = better predictive power)
  Overfitting gap — penalise when train_r2 >> test_r2
  Instability     — penalise high variance across CV folds
  ICIR boost      — reward consistent rank-correlation signal (ICIR > 1 is a good sign)

All three penalty components are in R² units so the composite is interpretable.
Scores are typically in the range [-0.01, 0.01] for intraday strategies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from models.stage1_lasso import Stage1Results
    from models.stage2_xgboost import Stage2Results


def score(s1: "Stage1Results", s2: "Stage2Results") -> float:
    """
    Composite score for ranking experiments.

      score = mean_test_r2
              - 0.5 * max(0, train_r2 - test_r2)   [overfit penalty]
              - 0.3 * std_test_r2                   [instability penalty]
              + 0.001 * max(0, icir)                [ICIR bonus: consistent rank signal]
    """
    r2 = s2.mean_test_r2
    gap = max(0.0, s2.mean_train_r2 - r2)
    icir_bonus = 0.001 * max(0.0, getattr(s2, "icir", 0.0))
    return r2 - 0.5 * gap - 0.3 * s2.std_test_r2 + icir_bonus


def summarize(s1: "Stage1Results", s2: "Stage2Results") -> dict:
    """Extract key metrics into a flat dict for display and JSON logging."""
    top = sorted(s2.shap_importance.items(), key=lambda x: x[1], reverse=True)[:5]

    # Feature stability: top features by selection frequency across folds
    sel_freq = getattr(s1, "feature_selection_freq", {})
    stable_features = sorted(sel_freq.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "n_features_in": s1.n_features_in,
        "n_features_selected": s1.n_features_selected,
        "s1_r2": s1.mean_test_r2,
        "s2_r2": s2.mean_test_r2,
        "s2_r2_std": s2.std_test_r2,
        "s2_train_r2": s2.mean_train_r2,
        "s2_mae": s2.mean_test_mae,
        "overfitting_gap": s2.mean_train_r2 - s2.mean_test_r2,
        "score": score(s1, s2),
        "top_features": [
            (feat, imp, s2.shap_direction.get(feat, 0.0))
            for feat, imp in top
        ],
        # Feature selection stability (fraction of CV folds that selected each feature)
        "feature_stability": stable_features,
        # Information Coefficient metrics
        "mean_ic": getattr(s2, "mean_ic", None),
        "std_ic": getattr(s2, "std_ic", None),
        "icir": getattr(s2, "icir", None),
        # Per-year breakdown
        "per_year_r2": getattr(s2, "per_year_r2", {}),
        "per_year_ic": getattr(s2, "per_year_ic", {}),
        # Cross-sectional breadth: how many tickers have positive R² and IC
        "n_tickers_positive_r2": sum(
            1 for v in getattr(s2, "per_ticker_r2", {}).values() if v > 0
        ),
        "n_tickers_positive_ic": sum(
            1 for v in getattr(s2, "per_ticker_ic", {}).values() if v > 0
        ),
        "per_ticker_r2": getattr(s2, "per_ticker_r2", {}),
        "per_ticker_ic": getattr(s2, "per_ticker_ic", {}),
        # Cost-adjusted trading metrics
        "cost_threshold": s2.cost_threshold,
        "hit_rate": s2.mean_hit_rate,
        "hit_rate_filtered": s2.mean_hit_rate_filtered,
        "trade_frequency": s2.mean_trade_frequency,
        "net_return_per_bar": s2.mean_net_return_per_bar,
    }
