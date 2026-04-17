"""
Predefined experiment queue for the research loop.

Each mutation defines one experiment to run. The loop works through these in
order, skipping completed ones (tracked in docs/experiments/index.json).

Fields:
  id           -- unique experiment identifier (never reuse)
  description  -- human-readable name shown in review tables
  config_delta -- overrides passed to build_features(config=...). Empty = baseline.
  stage1_args  -- overrides to run_stage1() kwargs
  stage2_args  -- overrides to run_stage2() kwargs
  needs_rebuild-- True if config_delta changes feature parquets (rebuild required)

Ordering rule: CLI-only mutations (needs_rebuild=False) come before config
mutations (needs_rebuild=True) so they reuse the baseline feature parquets.
"""

MUTATIONS: list[dict] = [

    # ── Baseline ───────────────────────────────────────────────────────────────
    {
        "id": "EXP-001",
        "description": "Baseline (default config, 30-min target)",
        "config_delta": {},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },

    # ── Target horizon exploration (reuse baseline features) ───────────────────
    {
        "id": "EXP-002",
        "description": "Target: 15-min horizon (fwd_ret_3)",
        "config_delta": {},
        "stage1_args": {"target_col": "target_fwd_ret_3"},
        "stage2_args": {"target_col": "target_fwd_ret_3"},
        "needs_rebuild": False,
    },
    {
        "id": "EXP-003",
        "description": "Target: 1-hr horizon (fwd_ret_12)",
        "config_delta": {},
        "stage1_args": {"target_col": "target_fwd_ret_12"},
        "stage2_args": {"target_col": "target_fwd_ret_12"},
        "needs_rebuild": False,
    },
    {
        "id": "EXP-004",
        "description": "Target: 2-hr horizon (fwd_ret_24)",
        "config_delta": {},
        "stage1_args": {"target_col": "target_fwd_ret_24"},
        "stage2_args": {"target_col": "target_fwd_ret_24"},
        "needs_rebuild": False,
    },

    # ── Stage 1 model variants ─────────────────────────────────────────────────
    {
        "id": "EXP-005",
        "description": "Stage1: pure Lasso (aggressive sparsity)",
        "config_delta": {},
        "stage1_args": {"model_type": "lasso"},
        "stage2_args": {},
        "needs_rebuild": False,
    },
    {
        "id": "EXP-006",
        "description": "Stage1: Elastic Net L1=0.8 (sparser)",
        "config_delta": {},
        "stage1_args": {"l1_ratio": 0.8},
        "stage2_args": {},
        "needs_rebuild": False,
    },
    {
        "id": "EXP-007",
        "description": "Stage1: Elastic Net L1=0.2 (more ridge regularization)",
        "config_delta": {},
        "stage1_args": {"l1_ratio": 0.2},
        "stage2_args": {},
        "needs_rebuild": False,
    },

    # ── Stage 2 model capacity ─────────────────────────────────────────────────
    {
        "id": "EXP-008",
        "description": "Stage2: depth=1 stumps (maximum regularization)",
        "config_delta": {},
        "stage1_args": {},
        "stage2_args": {"gbm_params": {"max_depth": 1, "learning_rate": 0.01, "max_iter": 300}},
        "needs_rebuild": False,
    },
    {
        "id": "EXP-009",
        "description": "Stage2: depth=3 (more nonlinear capacity)",
        "config_delta": {},
        "stage1_args": {},
        "stage2_args": {"gbm_params": {"max_depth": 3, "learning_rate": 0.01, "max_iter": 300}},
        "needs_rebuild": False,
    },
    {
        "id": "EXP-010",
        "description": "Stage2: higher learning rate (lr=0.05)",
        "config_delta": {},
        "stage1_args": {},
        "stage2_args": {"gbm_params": {"max_depth": 2, "learning_rate": 0.05, "max_iter": 300}},
        "needs_rebuild": False,
    },

    # ── Feature ablations (each rebuilds feature parquets) ─────────────────────
    {
        "id": "EXP-011",
        "description": "Ablate: remove stochastic oscillator",
        "config_delta": {"indicators": {"stochastic": []}},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },
    {
        "id": "EXP-012",
        "description": "Ablate: remove MACD",
        "config_delta": {"indicators": {"macd": []}},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },
    {
        "id": "EXP-013",
        "description": "Ablate: remove Williams %R",
        "config_delta": {"indicators": {"williams_r": {"windows": []}}},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },
    {
        "id": "EXP-014",
        "description": "Ablate: remove rolling skew + kurtosis (noisy higher moments)",
        "config_delta": {"indicators": {
            "rolling_skew": {"windows": []},
            "rolling_kurtosis": {"windows": []},
        }},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },

    # ── Window reduction ───────────────────────────────────────────────────────
    {
        "id": "EXP-015",
        "description": "Slim MA: SMA/EMA windows = [5, 20, 60] only",
        "config_delta": {"indicators": {
            "sma": {"windows": [5, 20, 60]},
            "ema": {"windows": [5, 20, 60]},
            "ma_deviation": {"windows": [5, 20, 60], "types": ["sma", "ema"]},
        }},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },
    {
        "id": "EXP-016",
        "description": "Slim RSI: windows = [5, 14, 28] only",
        "config_delta": {"indicators": {"rsi": {"windows": [5, 14, 28]}}},
        "stage1_args": {},
        "stage2_args": {},
        "needs_rebuild": True,
    },

    # ── Combinations (run after individual experiments identify winners) ────────
    {
        "id": "EXP-017",
        "description": "Combo: 15-min target + Lasso + slim MA + no stochastic",
        "config_delta": {"indicators": {
            "sma": {"windows": [5, 20, 60]},
            "ema": {"windows": [5, 20, 60]},
            "ma_deviation": {"windows": [5, 20, 60], "types": ["sma", "ema"]},
            "stochastic": [],
        }},
        "stage1_args": {"model_type": "lasso", "target_col": "target_fwd_ret_3"},
        "stage2_args": {"target_col": "target_fwd_ret_3"},
        "needs_rebuild": True,
    },
    {
        "id": "EXP-018",
        "description": "Combo: 1-hr target + Lasso + slim MA + no stochastic",
        "config_delta": {"indicators": {
            "sma": {"windows": [5, 20, 60]},
            "ema": {"windows": [5, 20, 60]},
            "ma_deviation": {"windows": [5, 20, 60], "types": ["sma", "ema"]},
            "stochastic": [],
        }},
        "stage1_args": {"model_type": "lasso", "target_col": "target_fwd_ret_12"},
        "stage2_args": {"target_col": "target_fwd_ret_12"},
        "needs_rebuild": True,
    },
]
