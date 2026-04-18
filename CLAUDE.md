# Project Rules

## What This Project Is

Algorithmic trading research platform focused on intraday (same-day) strategies for S&P 500 stocks. We collect bias-free historical data and use it for backtesting.

## Raw Data Protection

The `data/raw/` directory is the single source of truth for market data. **Only the scripts in `scripts/fetch_*.py` may write to `data/raw/`.** All other code (strategies, analysis, notebooks) must treat `data/raw/` as read-only.

- Never write, modify, or delete files in `data/raw/` from strategy or analysis code.
- Derived/transformed data goes in `data/processed/`.
- Temporary intermediates go in `data/cache/`.

## Survivorship Bias

Always use point-in-time S&P 500 membership when working with historical data. Use `scripts/reconstruct_constituents.py:get_sp500_members(date)` to get the correct member list for any historical date. Never use the current constituent list for backtesting past dates.

## Data Format

- Intraday prices: 5-minute bars stored as parquet files at `data/raw/prices/intraday/{TICKER}/{YYYY-MM-DD}.parquet`
- Columns: timestamp (UTC), open, high, low, close, volume, vwap, trade_count
- Data includes extended hours (pre-market + after-hours). Regular session is 14:30-21:00 UTC.
- Raw prices are unadjusted — apply split/dividend adjustments in analysis code, not in raw data.

## Overfitting Safeguards

All modeling, feature selection, and backtesting code must enforce:

1. **Walk-forward validation** — train on past, test on future. No random splits on time-series data.
2. **Multiple testing correction** — apply statistical corrections (Bonferroni, Benjamini-Hochberg, etc.) when evaluating many features or strategies simultaneously.
3. **Out-of-sample holdout** — reserve a contiguous block of recent data for final evaluation only. Never tune on it.

See `docs/decisions.md` (2026-04-05 entry) for full rationale.

## Feature Definitions

`docs/feature_definitions.md` contains the precise mathematical definition, formula, and default configuration for every feature. **Whenever features are added, removed, or their computation changes in `features/indicators.py`, `features/targets.py`, or `features/config.py`, you MUST update `docs/feature_definitions.md` to match.** This includes:

- New indicator functions → add a new section with formula, description, default windows
- Changed formulas → update the formula and description
- Changed default windows/configs → update the defaults table and the summary count table at the bottom
- New target variables → add to the Target Variables section

## Data Validation

`scripts/validate_data.py` runs automatically after every fetch (both constituent and price fetches). It checks S&P 500 membership against known historical facts, verifies prices against known values, and scans all parquet files for corruption. If adding new validation checks, add them to this script.

## Project Structure

- `scripts/` — data collection, validation, and CLI entry points
  - `fetch_sp500_constituents.py` — scrape current + historical S&P 500 membership
  - `fetch_intraday_prices.py` — download 5-min bars via Alpaca
  - `reconstruct_constituents.py` — point-in-time membership lookup
  - `validate_data.py` — data quality checks (runs automatically after fetches)
  - `build_features.py` — CLI entry point for feature generation
  - `run_stage1.py` — CLI entry point for Stage 1 Lasso/Elastic Net feature selection (accepts `--sparsity-penalty`)
  - `run_stage2.py` — CLI entry point for Stage 2 gradient boosting + SHAP
- `models/` — modeling pipeline (importable from notebooks/scripts)
  - `walk_forward.py` — walk-forward cross-validation splitter (never random splits)
  - `stage1_lasso.py` — Stage 1 Lasso/Elastic Net feature selection with walk-forward CV
  - `stage2_xgboost.py` — Stage 2 gradient boosting + SHAP interpretation
- `features/` — feature generation package (importable from notebooks/scripts)
  - `config.py` — default indicator config, validation
  - `loader.py` — load raw parquet files, filter to session hours
  - `indicators.py` — pure-function indicator computations (SMA, EMA, RSI, MACD, Bollinger, ATR, VWAP deviation, volume ratios, returns, opening range, intraday momentum)
  - `targets.py` — forward-looking target variables (isolated to prevent lookahead bias)
  - `pipeline.py` — orchestrator: load → compute → assemble → save
- `research/` — autonomous experiment loop (multi-agent research system)
  - `loop.py` — main orchestrator; run with `python research/loop.py --tickers ... --start ... --end ...`; supports `--from-proposed` to run experiments from `proposed_mutations.json`; each experiment log includes a **Baseline Comparison** section when `baseline_experiment` is set in the mutation
  - `mutations.py` — hardcoded experiment queue (18 experiments across horizons, model params, ablations)
  - `proposer.py` — formats completed experiment history as context for the quant agent (no API calls; paste output into Claude Code conversation to propose next experiments)
  - `propose.py` — CLI: `python research/propose.py` — prints formatted experiment context for pasting into conversation
  - `evaluator.py` — composite scoring: R²(test) − overfit penalty − instability penalty + ICIR bonus; `summarize()` also returns IC/ICIR, per-year R²/IC, per-ticker R²/IC, feature selection stability
  - `skeptic.py` — QA checks: flags leakage, overfitting, instability, empty/bloated feature sets
  - `eda_barrier_base_rate.py` — EDA for barrier-touch targets (P(+X% within H bars)); base rates by year, ticker, TOD, vol quartile
  - `baseline_barrier_logit.py` — L1 logit baseline for barrier target; walk-forward; precision@top-K overall and within vol quartiles
  - `pnl_barrier_strategy.py` — PnL backtest for barrier strategy (upper-only barrier, time-out exit, round-trip costs)
  - `pnl_double_barrier.py` — triple-barrier PnL with two models (p_up, p_dn) and exit-rule comparison (triple / hold-to-timeout / upper-cap-only)
- `data/raw/` — immutable source data (prices, constituents)
- `data/processed/` — derived datasets:
  - `data/processed/features/` — indicator parquets (no target columns)
  - `data/processed/targets/` — all target columns separately (fwd_ret_3/6/12/24, fwd_dir_6/12)
  - `data/processed/models/` — Stage 1 and Stage 2 result JSONs
- `data/cache/` — throwaway intermediates
- `docs/experiments/` — per-experiment markdown logs + `index.json` (persistent state)
- `tests/` — pytest unit tests (run with `python3 -m pytest tests/ -v`)
  - `conftest.py` — shared fixtures (synthetic OHLCV data, modeling matrices)
  - `test_config.py` — config merge/validation
  - `test_indicators.py` — all indicator functions (math, shapes, no-lookahead, edge cases)
  - `test_targets.py` — forward return/direction targets
  - `test_pipeline.py` — feature pipeline orchestration
  - `test_walk_forward.py` — walk-forward CV splitter (temporal integrity, embargo, expanding/sliding)
  - `test_stage1.py` — Stage 1 Lasso/Elastic Net feature selection
  - `test_stage2.py` — Stage 2 gradient boosting + SHAP
  - `test_bias.py` — cross-cutting bias/leakage integration tests
- `docs/` — methodology and user documentation
  - `docs/data_collection_approach.md` — detailed methodology, bias mitigation, data format spec
  - `docs/feature_engineering.md` — feature catalog, two-stage modeling approach, overfitting safeguards
  - `docs/feature_definitions.md` — precise mathematical formulas for every feature (MUST be kept in sync with code)
  - `docs/user_guide.md` — operational guide for running scripts and updating data
  - `docs/decisions.md` — log of key technical decisions with rationale

## API Keys

Alpaca API keys are stored in `.env` in the project root (gitignored). Scripts read from `ALPACA_API_KEY` and `ALPACA_SECRET_KEY` environment variables. Never hardcode API keys.

## Session Wrap-Up Protocol

When the user says "let's wrap up", "wrap up", or "end session" — run through this checklist before closing:

1. **CLAUDE.md** — Does it still reflect the current project structure, data formats, rules, and key file paths? If any of these changed during the session, update it.
2. **docs/user_guide.md** — Were any new scripts, workflows, or operational steps added? If so, add them to the user guide.
3. **docs/data_collection_approach.md** — Did data format, sources, or methodology change? If so, update.
4. **docs/decisions.md** — Were any non-obvious technical decisions made this session? Log them with rationale so they don't get re-debated.
5. **.gitignore** — Are any new data directories or sensitive files properly ignored?
6. **Commit** — Offer to commit the session's work with a clear message summarizing what changed.
7. **Brief summary** — Tell the user what was accomplished this session and what the natural next steps are.

Only update docs that actually drifted. Don't touch docs that are still accurate.
