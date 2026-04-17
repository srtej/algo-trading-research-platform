"""
Evaluator: computes a composite score from Stage1Results + Stage2Results and
extracts a compact summary dict for display and logging.

Scoring philosophy:
  Primary signal  — mean out-of-sample R² (higher = better predictive power)
  Overfitting gap — penalise when train_r2 >> test_r2
  Instability     — penalise high variance across CV folds

All three components are in R² units so the composite is interpretable.
Scores are typically in the range [-0.01, 0.01] for intraday strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from models.stage1_lasso import Stage1Results
    from models.stage2_xgboost import Stage2Results


@dataclass
class ExperimentSummary:
    n_features_in: int
    n_features_selected: int
    s1_r2: float
    s2_r2: float
    s2_r2_std: float
    s2_train_r2: float
    s2_mae: float
    overfitting_gap: float
    score: float
    top_features: list[tuple[str, float, float]]  # (name, importance, direction)


def score(s1: "Stage1Results", s2: "Stage2Results") -> float:
    """
    Composite score for ranking experiments.

      score = mean_test_r2
              - 0.5 * max(0, train_r2 - test_r2)   [overfit penalty]
              - 0.3 * std_test_r2                   [instability penalty]
    """
    r2 = s2.mean_test_r2
    gap = max(0.0, s2.mean_train_r2 - r2)
    return r2 - 0.5 * gap - 0.3 * s2.std_test_r2


def summarize(s1: "Stage1Results", s2: "Stage2Results") -> ExperimentSummary:
    """Extract key metrics into a flat summary for display and JSON logging."""
    top = sorted(s2.shap_importance.items(), key=lambda x: x[1], reverse=True)[:5]
    top_with_dir = [
        (feat, imp, s2.shap_direction.get(feat, 0.0))
        for feat, imp in top
    ]
    gap = s2.mean_train_r2 - s2.mean_test_r2
    return ExperimentSummary(
        n_features_in=s1.n_features_in,
        n_features_selected=s1.n_features_selected,
        s1_r2=s1.mean_test_r2,
        s2_r2=s2.mean_test_r2,
        s2_r2_std=s2.std_test_r2,
        s2_train_r2=s2.mean_train_r2,
        s2_mae=s2.mean_test_mae,
        overfitting_gap=gap,
        score=score(s1, s2),
        top_features=top_with_dir,
    )
