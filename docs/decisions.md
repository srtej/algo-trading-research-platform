# Decision Log

Records key decisions and their rationale so they don't get re-debated in future sessions.

## 2026-04-04: 5-minute bar granularity
- **Decision**: Use 5-minute bars, not 1-minute or 15-minute
- **Why**: 78 bars per regular session — granular enough for momentum, mean reversion, and breakout strategies. 1-min would be ~5x more data with limited free history. 15-min (26 bars/day) is too coarse for opening range breakouts and VWAP strategies.

## 2026-04-04: Parquet over CSV for price storage
- **Decision**: Store intraday bars as parquet files, one file per ticker per day
- **Why**: ~5x smaller than CSV, faster reads, preserves dtypes (especially datetime). Per-ticker-per-day layout makes it easy to track fetch progress, resume interrupted downloads, and load specific date ranges.

## 2026-04-04: Alpaca as primary data source
- **Decision**: Use Alpaca (free tier) instead of yfinance or paid sources
- **Why**: 5+ years of historical 5-min data, free with account signup. yfinance only has 60 days of 5-min history. Paid sources (Polygon $29/mo) not needed at this stage.

## 2026-04-04: Store raw unadjusted prices
- **Decision**: No split/dividend adjustments at collection time
- **Why**: Different strategies may need different adjustment methods. Adjusting at analysis time preserves flexibility and keeps raw data as a clean source of truth.

## 2026-04-04: Include extended hours in raw data
- **Decision**: Raw data includes pre-market and after-hours bars, not just regular session
- **Why**: Pre-market gaps and after-hours moves are relevant for intraday strategies. Easier to filter down to regular hours in analysis than to re-fetch with extended hours later.

## 2026-04-04: Wikipedia for S&P 500 membership history
- **Decision**: Scrape Wikipedia for constituent changes rather than using a paid dataset
- **Why**: Free, well-maintained, covers changes back to ~1976. Sufficient for strategies testing recent years (2020+). May need cross-referencing with paid sources (Sharadar, Siblis) if testing pre-2000 strategies.

## 2026-04-04: Auto-validation after every fetch
- **Decision**: Validation runs automatically at the end of both fetch scripts, not as a separate manual step
- **Why**: User works in short sessions across days and shouldn't need to remember to validate. Baking it into the fetch scripts means it's impossible to skip. Checks membership against known facts, prices against known values, and scans for file corruption.

## 2026-04-04: 30-second timeout + 3 retries on API calls
- **Decision**: Each Alpaca API call has a 30-second timeout with up to 3 retries (2s, 4s backoff) before skipping
- **Why**: The initial fetcher had no timeout, causing it to hang indefinitely on slow/stuck API responses during large backfills. Failed requests are logged and skipped so one bad call doesn't block a multi-hour run.

## 2026-04-05: Expanded validation with holiday-aware bar count checks
- **Decision**: Increased validation from ~14 checks to 29 membership checks, 16 price checks, and 12 integrity checks per file. Bar count checks use a known-short-days allowlist (Thanksgiving, Christmas Eve, July 3, etc.) instead of a flat minimum.
- **Why**: Initial MIN_BARS_PER_DAY=50 caused hundreds of false failures on legitimate half-days and holidays. Rather than disabling the check, we distinguish between expected short days and suspicious ones (< 20 bars on a normal trading day).

## 2026-04-05: Two-stage feature selection approach (Lasso → XGBoost+SHAP)
- **Decision**: Use L1-regularized logistic regression (Lasso) to cut a wide feature set down to ~20-30 survivors, then use gradient boosted trees with SHAP values to capture nonlinear interactions.
- **Why**: The space of possible momentum indicator combinations (SMA vs EMA, lookback windows, cooldown periods, etc.) is too large to explore manually. Lasso zeroes out noise features fast; XGBoost+SHAP captures interactions like "EMA crossover only matters with high volume."

## 2026-04-05: Three mandatory overfitting safeguards
- **Decision**: All modeling and backtesting must follow these three rules:
  1. **Walk-forward validation only** — always train on past data and test on future data. Never use random train/test splits for time-series financial data, as this leaks future information.
  2. **Multiple testing correction** — when evaluating many features/strategies, apply corrections (e.g., Bonferroni, Benjamini-Hochberg) to account for the fact that some will appear significant by pure chance. With 200 features at p=0.05, expect ~10 false positives.
  3. **Out-of-sample holdout** — reserve a contiguous block of recent data that is never touched during development or tuning. Only use it for final evaluation. Once used, it's "burned" — do not iterate on results from this set.
- **Why**: Prior attempts at momentum strategies failed partly due to overfitting. With hundreds of candidate features, spurious patterns are guaranteed without these safeguards.

## 2026-04-05: Elastic Net default over pure Lasso for Stage 1
- **Decision**: Default to Elastic Net (L1+L2, l1_ratio=0.5) instead of pure Lasso for feature selection.
- **Why**: Trading indicators are heavily correlated (e.g., SMA-10 and SMA-12 move together). Pure Lasso arbitrarily picks one from a group of correlated features and zeros out the rest, which is unstable — small data changes flip which feature survives. Elastic Net's L2 component distributes weight across correlated features, giving more stable selection. Pure Lasso is still available via `--model lasso`.

## 2026-04-05: Embargo gap in walk-forward CV
- **Decision**: Walk-forward CV splitter includes a configurable `embargo_days` gap (default: 1 day) between training and test windows.
- **Why**: When the target is a forward return (e.g., fwd_ret_6 = next 30 min), the last few bars of training data have targets that overlap temporally with the first test bars. The embargo gap prevents this subtle information leakage.

## 2026-04-05: HistGradientBoosting over XGBoost for Stage 2
- **Decision**: Use scikit-learn's `HistGradientBoostingRegressor` instead of XGBoost for the Stage 2 nonlinear model.
- **Why**: XGBoost and LightGBM both require libomp (OpenMP runtime) on macOS, which needs Homebrew to install. HistGradientBoosting is the same histogram-based gradient boosting algorithm, ships with scikit-learn (no extra deps), and SHAP supports it natively. Performance is comparable.

## 2026-04-05: Conservative GBM defaults (max_depth=2, heavy regularization)
- **Decision**: Stage 2 defaults to max_depth=2, min_samples_leaf=100, l2_regularization=10.0, learning_rate=0.01.
- **Why**: Initial testing with max_depth=4 and lighter regularization produced catastrophic overfitting: train R² ~0.65-0.70 but test R² ~ -0.22 (overfit gap of 0.88+). The conservative defaults keep the gap under 0.02. On AAPL 2024 data with 24 features, even the conservative GBM doesn't beat the linear model (Elastic Net R²=0.011 vs GBM R²≈0.000), suggesting the signal at this scale is predominantly linear. The GBM's value is in SHAP interaction analysis, not raw prediction improvement.

## 2026-04-05: 30-min and 60-min as primary prediction horizons
- **Decision**: Carry both fwd_ret_6 (30-min) and fwd_ret_12 (60-min) as primary targets.
- **Why**: Multi-horizon comparison on AAPL showed: 15-min (R²=0.007, noisy), 30-min (R²=0.011, best linear R²), 60-min (R²=0.009, similar with only 13 features), 120-min (R²≈0, no linear signal). 30-min is strongest; 60-min is interesting for its sparse feature set (less overfitting risk). 120-min may only show signal via nonlinear models or cross-sectional analysis.

## 2026-04-05: Fix VWAP deviation pandas compatibility bug
- **Decision**: Rewrote `compute_vwap_deviation` to use `groupby().cumsum()` instead of `groupby.apply(...).droplevel(0)`.
- **Why**: The original `groupby.apply` approach produced a MultiIndex for multi-day data but a flat index for single-day data. On newer pandas versions, `.droplevel(0)` crashed on single-day data with "Cannot remove 1 levels from an index with 1 levels." The new approach using `groupby["_vol_price"].cumsum()` is simpler, avoids the MultiIndex entirely, and works for both single-day and multi-day inputs.

## 2026-04-05: Add comprehensive pytest suite (167 tests)
- **Decision**: Added a `tests/` directory with 8 test files covering all modules. Tests use synthetic data only (no API keys or raw data needed).
- **Why**: The codebase now has substantial logic across indicators, targets, pipeline, walk-forward CV, and two modeling stages. Before building more functionality (strategies, backtesting), we need a safety net to catch regressions — especially around bias (lookahead, survivorship) and temporal integrity (walk-forward CV leakage). The test suite found and fixed the VWAP bug above during its first run.

## 2026-04-05: Cross-sectional screen confirms universal signals
- **Decision**: Three features — `cum_ret`, `intraday_mom_18`, `vwap_dev` — are the core predictors. Focus future work on these.
- **Why**: Screened 105 tickers with Stage 1 Elastic Net (30-min horizon, 2024 data). 85% had positive OOS R² (mean 0.019, max 0.062). `cum_ret` and `intraday_mom_18` appeared as top-3 features in 20/20 top tickers; `vwap_dev` in 17/20. The signal is broad and structural, not stock-specific. Financials (AIG, BK, CFG, AXP, C, BAC) showed strongest R²; mega-cap tech (AAPL, AMD, AMZN, AVGO) was hardest to predict — likely because the most liquid stocks are most efficiently priced. Most consistent tickers: ADI (R²=0.037, positive all 5 folds, std=0.018), CMCSA (R²=0.035, positive all 5 folds, std=0.013).
