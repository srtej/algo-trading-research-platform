"""
Proposer: formats experiment history for Claude Code analysis.

The two public functions here are used by research/propose.py to print a
structured summary of completed experiments. Proposals are then generated
by asking Claude Code directly in the terminal session (no API needed).

    build_experiment_context(index)  — ranked summary + SHAP signals
    build_design_space()             — reference: all tunable dimensions
"""

from __future__ import annotations

import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def build_experiment_context(index: dict[str, dict]) -> str:
    """Format completed experiment history as structured text."""
    if not index:
        return "No experiments completed yet."

    sorted_recs = sorted(
        index.values(),
        key=lambda r: r["score"] if r["score"] != float("-inf") else -999,
        reverse=True,
    )

    lines = ["## Completed Experiments (ranked by composite score)\n"]
    lines.append(f"{'ID':<10} {'Score':>9} {'R²test':>8} {'R²train':>8} {'Gap':>7} {'Sel':>4} {'Status':<6}  Description")
    lines.append("─" * 90)

    for rec in sorted_recs:
        s = rec.get("summary", {})
        score_str = f"{rec['score']:9.5f}" if rec["score"] != float("-inf") else "     -inf"
        r2 = s.get("s2_r2", 0.0)
        r2tr = s.get("s2_train_r2", 0.0)
        gap = s.get("overfitting_gap", 0.0)
        n_sel = s.get("n_features_selected", "?")
        lines.append(
            f"{rec['id']:<10} {score_str} {r2:8.5f} {r2tr:8.5f} {gap:7.5f} "
            f"{str(n_sel):>4} {rec['status']:<6}  {rec['description']}"
        )

    lines.append("")

    # Aggregate SHAP signal across top-5
    lines.append("## SHAP Feature Signals Across Top-5 Experiments\n")
    feat_imps: dict[str, list[float]] = {}
    feat_dirs: dict[str, list[float]] = {}
    for rec in sorted_recs[:5]:
        for feat, imp, direction in rec.get("summary", {}).get("top_features", []):
            feat_imps.setdefault(feat, []).append(imp)
            feat_dirs.setdefault(feat, []).append(direction)

    if feat_imps:
        ranked = sorted(feat_imps.items(), key=lambda x: sum(x[1]), reverse=True)
        for feat, imps in ranked[:15]:
            avg_dir = sum(feat_dirs.get(feat, [0])) / len(feat_dirs.get(feat, [1]))
            sign = "+" if avg_dir >= 0 else "−"
            lines.append(
                f"  {feat:<30} appears {len(imps)}x  "
                f"avg_imp={sum(imps)/len(imps):.7f}  dir={sign}{abs(avg_dir):.2f}"
            )
    lines.append("")

    # Per-experiment details for top 5
    lines.append("## Top-5 Experiment Configs and Results\n")
    for rec in sorted_recs[:5]:
        s = rec.get("summary", {})
        lines.append(f"### {rec['id']}: {rec['description']}")
        if rec.get("config_delta"):
            lines.append(f"  config_delta  : {json.dumps(rec['config_delta'])}")
        if rec.get("stage1_args"):
            lines.append(f"  stage1_args   : {json.dumps(rec['stage1_args'])}")
        if rec.get("stage2_args"):
            lines.append(f"  stage2_args   : {json.dumps(rec['stage2_args'])}")
        lines.append(
            f"  score={rec['score']:.6f}  test_r2={s.get('s2_r2',0):.6f}  "
            f"train_r2={s.get('s2_train_r2',0):.6f}  gap={s.get('overfitting_gap',0):.6f}  "
            f"std={s.get('s2_r2_std',0):.6f}  sel={s.get('n_features_selected','?')}"
        )
        top = s.get("top_features", [])
        if top:
            lines.append(f"  top features  : {', '.join(f[0] for f in top[:5])}")
        if rec.get("skeptic_flags"):
            lines.append(f"  flags         : {'; '.join(rec['skeptic_flags'])}")
        lines.append("")

    # Bottom 5 for contrast
    if len(sorted_recs) > 5:
        lines.append("## Bottom-5 Experiments (for contrast)\n")
        for rec in sorted_recs[-5:]:
            s = rec.get("summary", {})
            flags_str = f"  flags: {'; '.join(rec['skeptic_flags'][:2])}" if rec.get("skeptic_flags") else ""
            lines.append(
                f"  {rec['id']} ({rec['description']}): "
                f"score={rec['score']:.5f}  gap={s.get('overfitting_gap',0):.5f}{flags_str}"
            )
        lines.append("")

    # All configs for de-duplication
    lines.append("## All Completed Experiment Configs\n")
    for rec in sorted_recs:
        has_changes = rec.get("config_delta") or rec.get("stage1_args") or rec.get("stage2_args")
        if has_changes:
            lines.append(
                f"  {rec['id']}: config_delta={json.dumps(rec.get('config_delta', {}))}  "
                f"s1={json.dumps(rec.get('stage1_args', {}))}  "
                f"s2={json.dumps(rec.get('stage2_args', {}))}"
            )
        else:
            lines.append(f"  {rec['id']}: (baseline — no overrides)")
    lines.append("")

    return "\n".join(lines)


def build_design_space() -> str:
    """Reference description of all tunable experiment dimensions."""
    return """\
## Tunable Experiment Dimensions

### Target Variables (stage1_args / stage2_args: "target_col")
- target_fwd_ret_3   (15-min forward return)
- target_fwd_ret_6   (30-min forward return)  ← baseline
- target_fwd_ret_12  (1-hour forward return)
- target_fwd_ret_24  (2-hour forward return)
- target_fwd_dir_6   (30-min binary direction)
- target_fwd_dir_12  (1-hour binary direction)

### Stage 1 (stage1_args)
- model_type: "lasso" | "elasticnet" (default)
- l1_ratio: 0.0–1.0 (default 0.5)
- sparsity_penalty: float (default 0.02; higher = fewer features)

### Stage 2 GBM (stage2_args: "gbm_params")
- max_depth: 1, 2 (default), 3, 4
- learning_rate: 0.001, 0.005, 0.01 (default), 0.05, 0.1
- l2_regularization: 0.1, 1.0, 5.0, 10.0 (default), 50.0
- max_features: 0.3, 0.5, 0.6 (default), 0.8, 1.0
- max_iter: 100, 200, 300 (default), 500

### Feature Config (config_delta.indicators) [needs_rebuild=true]
- sma/ema windows: default [3,5,8,10,15,20,30,40,50,60]
- rsi windows: default [5,6,8,10,14,20,28]
- intraday_momentum first_hour_bars: default [6,12,18]
- macd: list of {fast,slow,signal} dicts (fast < slow required)
- bollinger: list of {window, num_std} dicts
- Toggle off: {"stochastic": []}, {"williams_r": {"windows": []}},
              {"macd": []}, {"rolling_skew": {"windows": []}},
              {"rolling_kurtosis": {"windows": []}},
              {"vwap_deviation": false}, {"cumulative_return": false}
- All windows must be integers in [1, 78]
"""
