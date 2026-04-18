# Decision Log

Records key decisions and their rationale so they don't get re-debated in future sessions.

## 2026-04-18: Barrier-breach target + double model + stop-loss — no edge; pivot to overnight features
- **Decision**: Close out the "predict +X% barrier breach within 2h" research path. Best variant reached gross PnL = −0.4 bps/trade (net −5.4 bps after 5 bps costs). Not tradeable. Pivot candidate: predict morning breakout using overnight / pre-market / prior-day features.
- **Why**: Reframed the problem from continuous return prediction to a binary barrier-touch target to improve signal-to-noise. EDA confirmed tradeable base rates (X=0.8%: 11%, X=1.2%: 3.7%) with heavy vol-regime concentration (Q4 vol → 4–10× the Q1 hit rate). Baseline L1 logit with 196 features showed real precision lift (top-5% at X=0.8%: 19.8% vs 6.25% base, 3.2× lift; in-quartile lifts 1.5–2.8× confirming info beyond vol regime). PnL simulation then broke it:
  - Upper-only + time-out: −6.6 bps net (wins capped at +80bps, losses uncapped avg −53 bps).
  - + symmetric stop-loss at −X%: no improvement; PnL just swapped cap for stop.
  - + directional "down" model with combined score `p_up × (1 − p_dn)`: best variant, added ~1.6 bps/trade (real directional info) but still gross ≈ 0.
  - Exit-rule test: selling at +X% strictly beats holding to t+H by ~1.5 bps/trade → intraday mean reversion confirmed.
- **Diagnosis**: The features predict *volatility* (both barriers hit at elevated rates) with a thin directional tilt. Zero net gross edge after accounting for symmetric downside. This is consistent with the earlier walk-forward-ridge finding that the 196-feature set has no reliable OOS power on continuous returns — same underlying problem, different target shape.
- **Related discovery**: Feature pipeline has a 1h 55min warmup (features unavailable until 16:25 UTC every day), discarding the 14:30–16:00 window which has the highest barrier-touch rate (5.19% at X=1.2% vs 2.62% midday). Reducing warmup — or computing overnight/prior-day features that are available at the open — would unlock the richest window.
- **Path forward (parked)**: Morning-breakout prediction using previous-day metrics + overnight gap + pre-market signals, targeting first 60–120 min of RTH. One prediction per (ticker, day), cleaner label, ~5,000 independent observations, different information set. See `memory/project_pnl_backtest_idea.md` for a fallback full-PnL backtest variant.
- **Artifacts**: `research/eda_barrier_base_rate.py`, `research/baseline_barrier_logit.py`, `research/pnl_barrier_strategy.py`, `research/pnl_double_barrier.py`.

## 2026-04-18: Walk-forward ridge confirms 196-feature set has no reliable OOS power
- **Decision**: Confirmed (not re-opened) the prior "no signal" conclusion. Kept `scripts/verify_r2.py` as a reusable sanity harness; discarded an exploratory signal-hunter / signal-verifier workstream and a grouped-IC feature scan that both produced misleading positives.
- **Why**: A single 80/20 time split on all 196 features with Ridge gave test R² = +0.005, which looked like real signal. Under 5-fold expanding walk-forward on the same data, mean test R² was **−0.015** (folds: −0.055, −0.009, −0.000, −0.013, +0.004 — only 1/5 positive). The 80/20 result was one lucky late-2024 window. Shuffled-y and constant-prediction baselines both sat at ~0, so the metric is correct. Separately, a grouped-within-(ticker, date) Spearman IC scan surfaced |IC| ≈ 0.44 for close-level features (cum_ret, or_position_*, EMAs) — but three of these had bit-identical ICs because they are rank-equivalent to close within a day, and the "signal" is a target-construction artifact of `close_{t+N}/close_t − 1` regressing toward the within-day mean. Lag-1 microstructure tests do not discriminate this artifact.
- **Path forward**: Do not re-test the existing 196 features expecting different answers. Before more feature work, address the target itself (VWAP-to-VWAP, or `close_{t+N}/close_{t+1}` to decouple numerator/denominator) or change the problem (different horizon, different universe, published effects like opening-range breakout or overnight-gap reversal with a direct cost-aware P&L backtest instead of IC ranking).

## 2026-04-17: Clean rerun confirms no signal in current feature set
- **Decision**: Discard all 31 prior experiment results and stop tuning model hyperparameters until the feature set is redesigned.
- **Why**: A lookahead bug in `compute_intraday_momentum` contaminated all prior experiments. After fixing the bug and rerunning EXP-032–036 on clean features, all five showed near-zero or negative R² (range: −0.0029 to −0.0005), ICIR < 1.0, and only 1–3 of 10 tickers with positive R². The prior positive scores (0.002–0.035) were entirely artificial — `intraday_mom_18` which dominated SHAP in every prior experiment is now absent from all top feature lists. The current feature set (volume oscillators, MA crossovers, RSI, Bollinger, stochastic) has no demonstrated predictive power for 30-minute forward returns on the 10-ticker universe once the bias is removed.
- **Path forward**: Rethink feature engineering. Candidates with genuine predictive literature: opening range breakout (position relative to first-N-bar high/low, valid only after bar N closes), VWAP deviation trajectory (rate of change, not just current level), overnight gap + first-bar reaction, and relative sector momentum (cross-sectional signal). Do not resume hyperparameter tuning until at least one feature shows positive IC on clean data.

## 2026-04-17: Intraday momentum lookahead bug — fix and test coverage
- **Decision**: Fixed `compute_intraday_momentum` in `features/indicators.py` to NaN-pad bars before the reference bar, and added two tests to `tests/test_bias.py` to permanently guard the invariant.
- **Why**: The original implementation used `momentum.extend([ret] * len(group))` — broadcasting bar N's close value to all 78 bars of the session, including bars 0 through N−2 which hadn't seen bar N yet. The contamination fraction scaled with window size: mom_18 contaminated 22% of rows per session; mom_36 contaminated 45%. This is why HIGH_R2 flags appeared on EXP-030/031 (which added mom_30/36) but not on earlier experiments — the bias grew as windows widened.
- **Fix**: `momentum.append(ret if i >= idx else float("nan"))` — early-session bars are NaN and are dropped from training. Two tests were added: `test_early_session_bars_are_nan` (structural invariant) and `test_changing_reference_bar_close_does_not_affect_early_bars` (adversarial: mutates bar N's close to an extreme value to prove no broadcast).

## 2026-04-17: New evaluation metrics: IC/ICIR, per-year, per-ticker, feature stability
- **Decision**: Added four new metrics categories to `Stage1Results` and `Stage2Results`, surfaced in experiment logs and the evaluator summary.
- **Why**: R² alone is insufficient. It doesn't distinguish consistent signal from one lucky fold; it doesn't reveal whether the signal holds across years or is driven by one ticker; and it doesn't show whether Stage 1 is stably selecting the same features across folds.
  - **IC/ICIR** (`mean_ic`, `std_ic`, `icir`): Spearman rank-correlation between predictions and actuals. ICIR = mean IC / std IC. ICIR > 1.0 is the threshold for a signal worth trading; it directly measures cross-fold consistency.
  - **Per-year R²/IC** (`per_year_r2`, `per_year_ic`): Does the signal hold in 2023 AND 2024? A result that works in only one year is likely a regime artifact.
  - **Per-ticker R²/IC** (`per_ticker_r2`, `per_ticker_ic`, `n_tickers_positive_r2`): Is the signal broad across stocks or driven by 1–2 outliers? A genuine structural signal should be positive in ≥ 6/10 tickers.
  - **Feature selection stability** (`feature_selection_freq` in Stage1Results): What fraction of CV folds selected each feature? A feature selected in 1/5 folds is noise that got through regularisation by chance.
- **Composite score** updated: `score = R²(test) − 0.5 × overfit_gap − 0.3 × std(R²) + 0.001 × max(0, ICIR)`.

## 2026-04-17: Autonomous research loop (multi-agent experiment system)
- **Decision**: Built `research/` package with an autonomous experiment loop, replacing ad-hoc manual runs.
- **Why**: Manual iteration (change config → run stage1 → run stage2 → read output → repeat) doesn't scale. The loop codifies 18 experiments, runs them sequentially, applies consistent scoring, and persists results to `docs/experiments/`. Four agent roles: Quant (proposes mutations), Evaluator (scores), Skeptic (flags bias/overfit), Archivist (writes logs). Currently the Quant uses a static queue; the upgrade path is a Claude API call that reads the leaderboard and proposes adaptively.
- **Key finding from first 18 experiments**: Morning momentum (`intraday_mom_18`, `intraday_mom_12`) is the dominant signal across all configurations. Learning rate 0.05 with depth=2 (EXP-010) produced R²=0.019 — 6× baseline — and should be the default going forward. Signal weakened in H2 2024 across all experiments; holdout validation on 2025 data is the next critical step.

## 2026-04-17: Feature/target separation in processed data
- **Decision**: Features and targets are now saved to separate directories. Features go to `data/processed/features/` with no target columns. All standard targets (`fwd_ret_3/6/12/24`, `fwd_dir_6/12`) are computed once and saved to `data/processed/targets/` at build time.
- **Why**: Previously, `build_features(target="fwd_ret_6")` saved features + one target to the same parquet. Changing the prediction horizon overwrote the file, forcing a full rebuild (10 tickers × 2 years ≈ 2 minutes) just to swap a target column. With separation, targets are merged on load via `load_feature_matrix(target="fwd_ret_12")` — free operation. All 6 standard targets are precomputed in one build pass.

## 2026-04-17: Sparsity-penalized alpha selection in Stage 1
- **Decision**: Stage 1 alpha selection now uses a penalised CV score: `adjusted_score = mean_cv_R² − sparsity_penalty × (n_selected / n_total)`. Default `sparsity_penalty=0.02`. Exposed as `--sparsity-penalty` in `run_stage1.py` and `research/loop.py`.
- **Why**: Plain CV-R² optimisation always chose a small alpha, consistently selecting 80-85 of 194 features. Stage 2 then found only 3-4 features with meaningful SHAP importance — the other 80 were noise being passed through. Tweaking L1 ratio alone couldn't solve this because the CV adapts alpha to compensate. The sparsity penalty directly taxes feature bloat: with penalty=0.02, keeping 84 features instead of 34 costs 0.009 R² units. After applying the penalty, EXP-001 baseline dropped from 84 → 34 features selected, and Stage 2 R² improved slightly (0.0027 → 0.0030).

## 2026-04-17: 30-min target and lr=0.05 as new defaults for experiments
- **Decision**: Update recommended Stage 2 defaults from `learning_rate=0.01` to `learning_rate=0.05`. Keep `max_depth=2`.
- **Why**: EXP-010 demonstrated that lr=0.05 with depth=2 produces R²=0.019 vs. baseline R²=0.003 — a 6× improvement. The zero overfitting gap (train R² = test R²) confirms the model is well-regularised at this setting. EXP-009 (depth=3, lr=0.01) gave R²=0.005 — depth=3 helps but lr=0.05 is the bigger lever. The combination of lr=0.05 + depth=3 has not yet been tested and is the highest-priority next experiment.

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
