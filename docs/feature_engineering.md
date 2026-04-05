# Feature Engineering & Modeling Approach

## Overview

We generate a wide feature matrix (~194 technical indicators) from raw 5-minute OHLCV bars, then use a two-stage modeling pipeline to identify which features have predictive power for intraday price moves. The goal is to let data determine which indicators matter, rather than manually testing combinations.

## Why This Approach

Previous attempts at momentum strategies failed because the parameter space (which moving averages, which lookback windows, which cooldown periods, etc.) was too large to explore manually. Instead of testing strategy variants one at a time, we:

1. Compute all candidate indicators up front as a feature matrix
2. Use regularized models to automatically identify which features carry signal
3. Use tree-based models to capture nonlinear interactions between features

## Feature Categories

The default configuration generates ~194 features across these categories. All windows are in bars (1 bar = 5 minutes). Regular session = 78 bars.

### Trend / Moving Averages (48 features)

| Feature | Description | Windows |
|---------|-------------|---------|
| `sma_{w}` | Simple moving average of close | 3, 5, 8, 10, 15, 20, 30, 40, 50, 60 |
| `ema_{w}` | Exponential moving average of close | 3, 5, 8, 10, 15, 20, 30, 40, 50, 60 |
| `ma_dev_sma_{w}` | (close / SMA) - 1: how far price deviates from SMA | 3, 5, 8, 10, 15, 20, 30, 40, 50, 60 |
| `ma_dev_ema_{w}` | (close / EMA) - 1: how far price deviates from EMA | 3, 5, 8, 10, 15, 20, 30, 40, 50, 60 |
| `ma_cross_{f}_{s}` | Fast EMA / slow EMA - 1 (positive = bullish crossover) | (3,8), (5,10), (5,20), (5,40), (8,20), (8,40), (10,30), (10,40) |

### Oscillators (20 features)

| Feature | Description | Configs |
|---------|-------------|---------|
| `rsi_{w}` | Relative Strength Index (Wilder smoothing) | 5, 6, 8, 10, 14, 20, 28 |
| `stoch_k_{k}_{d}` | Stochastic %K | (5,3), (10,3), (14,3), (28,5) |
| `stoch_d_{k}_{d}` | Stochastic %D (smoothed %K) | (5,3), (10,3), (14,3), (28,5) |
| `williams_r_{w}` | Williams %R | 5, 7, 10, 14, 28 |

### MACD (9 features)

| Feature | Description | Configs |
|---------|-------------|---------|
| `macd_{f}_{s}_{sig}` | MACD line (fast EMA - slow EMA) | (5,12,5), (8,17,9), (12,26,9) |
| `macd_signal_{f}_{s}_{sig}` | Signal line (EMA of MACD) | same |
| `macd_hist_{f}_{s}_{sig}` | Histogram (MACD - signal) | same |

### Volatility (35 features)

| Feature | Description | Windows |
|---------|-------------|---------|
| `bb_upper_{w}_{std}` | Bollinger upper band | (10,1.0), (10,2.0), (20,1.0), (20,2.0), (40,2.0) |
| `bb_lower_{w}_{std}` | Bollinger lower band | same |
| `bb_pctb_{w}_{std}` | %B: where close sits in Bollinger range (0=lower, 1=upper) | same |
| `atr_{w}` | Average True Range (absolute volatility) | 5, 10, 14, 20, 28 |
| `atr_ratio_{w}` | ATR / close (normalized volatility) | 5, 10, 14, 20, 28 |
| `rvol_{w}` | Rolling standard deviation of 1-bar returns | 3, 5, 8, 10, 15, 20, 30, 40 |
| `rskew_{w}` | Rolling skewness of 1-bar returns | 8, 10, 15, 20, 30, 40 |
| `rkurt_{w}` | Rolling kurtosis of 1-bar returns | 8, 10, 15, 20, 30, 40 |

### Price Momentum (27 features)

| Feature | Description | Windows |
|---------|-------------|---------|
| `ret_{w}` | Price return over last N bars | 1, 2, 3, 5, 8, 10, 15, 20, 30, 40 |
| `price_accel_{w}` | Rate of change of returns (2nd derivative of price) | 2, 3, 5, 8, 10, 15, 20 |
| `channel_pos_{w}` | Where close sits in rolling high-low channel (0=low, 1=high) | 3, 5, 8, 10, 15, 20, 30, 40 |
| `channel_width_{w}` | Rolling channel width / close (normalized) | same |

### Volume (19 features)

| Feature | Description | Windows |
|---------|-------------|---------|
| `vwap_dev` | (close - cumulative VWAP) / VWAP, resets daily | — |
| `vol_ratio_{w}` | Current volume / rolling average volume | 5, 8, 10, 15, 20, 30, 40 |
| `vol_mom_{w}` | Volume percentage change over N bars | 1, 3, 5, 10, 20 |
| `obv_slope_{w}` | Slope of on-balance volume (linear regression over window) | 3, 5, 8, 10, 20, 30 |

### Intraday Structure (19 features)

| Feature | Description | |
|---------|-------------|---|
| `or_width_pct_{N}m` | Opening range width as % of price | 15m, 30m |
| `or_breakout_up_{N}m` | Binary: close above opening range high | 15m, 30m |
| `or_breakout_down_{N}m` | Binary: close below opening range low | 15m, 30m |
| `or_position_{N}m` | Where close sits in the opening range (0=low, 1=high) | 15m, 30m |
| `intraday_mom_{N}` | Return from session open to bar N (broadcast to all bars) | 6, 12, 18 bars |
| `cum_ret` | Running return from session open | — |
| `gap` | (session open - previous close) / previous close | — |
| `consec_up` | Count of consecutive up bars ending at current bar | — |
| `consec_down` | Count of consecutive down bars | — |
| `bar_range` | (high - low) / close for current bar | — |
| `bar_position` | (close - low) / (high - low) for current bar | — |

### Time Features (3 features)

| Feature | Description |
|---------|-------------|
| `bar_of_day` | Bar index within the session (0, 1, 2, ...) |
| `session_pct` | Session progress as percentage (0.0 = open, 1.0 = close) |
| `minutes_since_open` | Minutes elapsed since session open |

## Target Variables

Target variables are forward-looking and **strictly isolated** from features to prevent lookahead bias. They are computed in a separate module (`features/targets.py`) and prefixed with `target_` so they can be easily excluded from the feature matrix during training.

| Target | Description | Example |
|--------|-------------|---------|
| `target_fwd_ret_{N}` | Percentage return over the next N bars | `fwd_ret_6` = return over next 30 min |
| `target_fwd_dir_{N}` | Binary: 1 if price goes up over next N bars, 0 otherwise | `fwd_dir_6` = direction over next 30 min |

Choose the target based on what you want to predict:
- **Lasso/regression**: Use `fwd_ret_N` (continuous target)
- **Logistic regression / classification**: Use `fwd_dir_N` (binary target)

## Two-Stage Modeling Pipeline

### Stage 1: Feature Selection via Lasso (L1-regularized regression)

**Purpose**: Cut ~194 features down to the ~20-30 that actually carry signal.

**How it works**: Lasso regression adds an L1 penalty that forces weak feature coefficients to exactly zero. After fitting, you're left with only the features that survive — a natural "which indicators matter" answer.

**Why Lasso first**:
- Fast to run, even with many features
- Fully interpretable: non-zero coefficients tell you direction and magnitude
- Handles the "200 features, many are noise" problem directly
- Use Elastic Net variant if features are heavily correlated (and trading indicators often are — SMA-10 and SMA-12 move together)

**Practical steps**:
1. Build the feature matrix: `python scripts/build_features.py --sp500 --start ... --end ... --target fwd_ret_6`
2. Standardize features (zero mean, unit variance) — required for Lasso coefficients to be comparable
3. Fit Lasso with cross-validation (`LassoCV` from scikit-learn) using walk-forward splits
4. Extract features with non-zero coefficients — these are your survivors

### Stage 2: Nonlinear Modeling via XGBoost + SHAP

**Purpose**: Capture interactions and nonlinear effects that Lasso misses.

**Why after Lasso**: Running XGBoost on 194 features works, but is more prone to overfitting and harder to interpret. Starting with the Lasso survivors (~20-30 features) gives XGBoost a cleaner input and makes SHAP analysis more tractable.

**How it works**:
- Gradient boosted trees naturally learn nonlinear relationships and feature interactions (e.g., "RSI matters more when volume is high")
- SHAP (SHapley Additive exPlanations) values decompose each prediction into per-feature contributions, revealing *how* each feature drives the model

**Practical steps**:
1. Take the Lasso survivor features
2. Fit XGBoost with walk-forward cross-validation
3. Compute SHAP values for interpretation:
   - **Feature importance**: Which features have the highest average |SHAP| across all predictions?
   - **Interaction effects**: SHAP interaction values show pairwise feature interactions
   - **Dependence plots**: How does the model's output change as a single feature varies?

## Overfitting Safeguards

These three rules are **mandatory** for all modeling work. See `docs/decisions.md` (2026-04-05 entry) for full rationale.

### 1. Walk-Forward Validation Only

Never use random train/test splits on time-series financial data. Always train on past data and test on future data.

```
[--- train ---][--- test ---]
               [--- train ------][--- test ---]
                                 [--- train ---------][--- test ---]
```

This mimics real trading: you only know the past when making decisions. Random splits leak future information and produce unrealistically good backtest results.

### 2. Multiple Testing Correction

When evaluating many features or strategies simultaneously, some *will* appear significant by pure chance. With 200 features tested at p=0.05, you'd expect ~10 false positives even if none have real predictive power.

Apply corrections:
- **Bonferroni**: Divide significance threshold by number of tests (conservative)
- **Benjamini-Hochberg**: Controls false discovery rate (less conservative, often preferred)

### 3. Out-of-Sample Holdout

Reserve a contiguous block of recent data (e.g., the last 3 months) that is **never** touched during development, feature selection, or hyperparameter tuning. Use it only for final evaluation.

Once you evaluate on the holdout set, it's "burned" — do not iterate based on holdout results, or you've turned it into another validation set.

## NaN Handling

- **Indicator warmup**: The first `max(windows)` bars of each day produce NaN values (e.g., SMA-60 needs 60 bars of history). These rows are **dropped, not filled**. Forward-filling or interpolating would be fabricating data.
- **Gap feature**: The first day in the dataset will have NaN for the gap feature (no previous session close). This row is dropped.
- **Target variables**: The last N bars of each day have NaN targets (no future bars to compute forward returns). These are dropped during modeling.

## Configuration

Features are config-driven via `features/config.py`. Override any setting by passing a dict:

```python
from features import build_features

# Use only RSI and returns, with custom windows
custom = {
    "indicators": {
        "rsi": {"windows": [10, 14]},
        "returns": {"windows": [1, 5, 10]},
    }
}
df = build_features(["AAPL"], "2024-01-02", "2024-06-30", config=custom)
```

The override dict merges with defaults — unspecified indicators use default settings. Set an indicator to `False` or an empty config to disable it.

## Output Format

Features are saved as parquet files mirroring the raw data layout:

```
data/processed/features/{TICKER}/{YYYY-MM-DD}.parquet
```

Each file contains: timestamp, ticker, OHLCV columns, all feature columns, and optional target column. Feature columns can be identified by excluding the known metadata columns (`timestamp`, `ticker`, `open`, `high`, `low`, `close`, `volume`, `vwap`, `trade_count`) and any `target_` prefixed columns.

Load pre-computed features:

```python
from features import load_feature_matrix

df = load_feature_matrix(["AAPL", "MSFT"], "2024-01-02", "2024-06-30")
```
