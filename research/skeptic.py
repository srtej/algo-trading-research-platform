"""
Skeptic agent: checks experiment results for red flags.

Flags are strings describing a concern. An empty list means the experiment
looks clean. Flags don't disqualify an experiment — they're signals to
investigate before trusting or scaling the result.

Thresholds are calibrated for intraday S&P 500 strategies:
  - R² is typically small (0.001–0.02). Anything above 0.05 is suspicious.
  - Overfitting gap should be < 0.01 for shallow trees (depth=2).
  - Instability: std_r2 > 3× mean_r2 means results are noisy across folds.
  - 0 features selected = the regulariser found nothing; don't proceed to Stage 2.
  - Too many features (>60/~194) suggests insufficient regularisation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from models.stage1_lasso import Stage1Results
    from models.stage2_xgboost import Stage2Results


def check(s1: "Stage1Results", s2: "Stage2Results") -> list[str]:
    """Return a list of flag strings. Empty = clean."""
    flags: list[str] = []

    r2 = s2.mean_test_r2
    train_r2 = s2.mean_train_r2
    std_r2 = s2.std_test_r2
    gap = train_r2 - r2
    n_sel = s1.n_features_selected

    # Suspiciously good — possible leakage
    if r2 > 0.05:
        flags.append(
            f"HIGH_R2: test_r2={r2:.4f} is unusually high for intraday — "
            "check for lookahead bias or data leakage"
        )

    # Model worse than predicting the mean
    if r2 < -0.005:
        flags.append(
            f"NEGATIVE_R2: test_r2={r2:.4f} — model underperforms a constant predictor"
        )

    # Overfitting
    if gap > 0.01:
        flags.append(
            f"OVERFIT: train_r2={train_r2:.4f} vs test_r2={r2:.4f}, "
            f"gap={gap:.4f} — consider shallower trees or stronger regularisation"
        )

    # Fold-to-fold instability
    if std_r2 > 0 and abs(r2) > 0 and std_r2 > 3 * abs(r2):
        flags.append(
            f"UNSTABLE: std_r2={std_r2:.4f} >> |mean_r2|={abs(r2):.4f} — "
            "results vary too much across folds to trust the mean"
        )

    # Stage 1 selected nothing
    if n_sel == 0:
        flags.append(
            "NO_FEATURES: Stage 1 selected 0 features — "
            "regularisation is too aggressive or signal is absent"
        )

    # Too many features
    if n_sel > 60:
        flags.append(
            f"MANY_FEATURES: {n_sel}/{s1.n_features_in} features selected — "
            "regularisation may be too weak, risk of overfitting in Stage 2"
        )

    # Stage 1 itself has poor linear signal
    if s1.mean_test_r2 < -0.01:
        flags.append(
            f"S1_POOR: Stage 1 walk-forward R²={s1.mean_test_r2:.4f} — "
            "linear model finds no signal; Stage 2 results unreliable"
        )

    return flags
