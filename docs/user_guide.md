# User Guide

## First-Time Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create an `.env` file in the project root with your Alpaca API keys (get them free at https://alpaca.markets):
   ```bash
   echo 'export ALPACA_API_KEY="your-key"' > .env
   echo 'export ALPACA_SECRET_KEY="your-secret"' >> .env
   ```

3. Load the keys into your terminal session:
   ```bash
   source .env
   ```
   You need to run `source .env` each time you open a new terminal.

4. Fetch S&P 500 constituent data:
   ```bash
   python scripts/fetch_sp500_constituents.py
   ```

5. Fetch your initial batch of price data. Start small to test, then go bigger:
   ```bash
   # Test with 3 tickers, 1 week
   python scripts/fetch_intraday_prices.py --tickers AAPL MSFT GOOGL --start 2024-01-02 --end 2024-01-05

   # When ready, fetch all S&P 500 for a month
   python scripts/fetch_intraday_prices.py --sp500 --start 2024-01-02 --end 2024-01-31
   ```

6. Validate the data:
   ```bash
   python scripts/validate_data.py
   ```

## Keeping Data Up to Date

### Update prices (run weekly or as needed)

```bash
source .env

# Fetch recent data — set --start to a date you know you already have
# (it skips anything already downloaded, so overlap is fine)
python scripts/fetch_intraday_prices.py --sp500 --start 2026-03-01 --end 2026-04-04
```

Adjust the `--end` date to yesterday. The fetcher won't have data for today until the market closes.

### Validate after every update

```bash
python scripts/validate_data.py
```

This checks S&P 500 membership against known historical facts, verifies stock prices against known values, and scans all parquet files for corruption. Should take a few seconds.

### Update S&P 500 membership (run monthly or after rebalances)

```bash
python scripts/fetch_sp500_constituents.py
```

This refreshes the current member list and historical changes from Wikipedia. Run this before a large price fetch to make sure the `--sp500` flag uses the latest membership.

### Preview before fetching

Use `--dry-run` to see what will be downloaded without actually downloading:

```bash
python scripts/fetch_intraday_prices.py --sp500 --start 2024-01-02 --end 2024-06-30 --dry-run
```

## Generating Features

Once you have raw price data, generate the feature matrix:

### Quick test (single ticker, small date range)

```bash
python scripts/build_features.py --tickers AAPL --start 2024-01-02 --end 2024-01-10 --no-save
```

### Full feature build for all S&P 500 members

```bash
python scripts/build_features.py --sp500 --start 2024-01-02 --end 2024-06-30
```

### With a target variable (for modeling)

```bash
# Forward return over next 6 bars (30 min)
python scripts/build_features.py --sp500 --start 2024-01-02 --end 2024-06-30 --target fwd_ret_6

# Binary direction over next 6 bars
python scripts/build_features.py --sp500 --start 2024-01-02 --end 2024-06-30 --target fwd_dir_6
```

### From Python / notebooks

```python
from features import build_features, load_feature_matrix

# Generate and save features
df = build_features(["AAPL", "MSFT"], "2024-01-02", "2024-06-30", target="fwd_ret_6")

# Load previously saved features
df = load_feature_matrix(["AAPL", "MSFT"], "2024-01-02", "2024-06-30")
```

Features are saved to `data/processed/features/{TICKER}/{YYYY-MM-DD}.parquet`. The default config generates ~194 features. See `docs/feature_engineering.md` for the full feature catalog and modeling approach.

## Stage 1: Feature Selection (Lasso / Elastic Net)

After generating features, run Stage 1 to identify which of the ~194 indicators actually carry signal. This uses walk-forward cross-validation (never random splits).

### Quick test (single ticker, builds features on-the-fly)

```bash
python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build
```

### With pre-computed features

```bash
# Step 1: build features first
python scripts/build_features.py --tickers AAPL MSFT GOOGL --start 2024-01-01 --end 2025-12-31 --target fwd_ret_6

# Step 2: run Stage 1 on pre-computed features
python scripts/run_stage1.py --tickers AAPL MSFT GOOGL --start 2024-01-01 --end 2025-12-31
```

### Options

```bash
# Pure Lasso instead of Elastic Net
python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --model lasso

# Custom target (12-bar = 1hr forward return)
python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --target fwd_ret_12

# More CV folds, shorter test windows
python scripts/run_stage1.py --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --n-splits 8 --test-days 15
```

### From Python / notebooks

```python
from features import build_features
from models import run_stage1

df = build_features(["AAPL"], "2024-01-01", "2024-12-31", target="fwd_ret_6")
results = run_stage1(df, target_col="target_fwd_ret_6")

print(results.summary())
print(results.selected_features)  # list of feature names that survived
```

Results are saved to `data/processed/models/stage1/`. The output tells you which features survived (non-zero coefficients) and their walk-forward CV R² scores. These survivors become the input to Stage 2.

## Stage 2: Gradient Boosting + SHAP Interpretation

After Stage 1 identifies feature survivors, Stage 2 fits gradient boosted trees to capture nonlinear interactions, then uses SHAP to explain what the model learned.

### Quick test using Stage 1 results

```bash
python scripts/run_stage2.py --stage1-results data/processed/models/stage1/elasticnet_results.json \
    --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --target fwd_ret_6
```

### With manually specified features

```bash
python scripts/run_stage2.py --features cum_ret vwap_dev intraday_mom_18 session_pct \
    --tickers AAPL --start 2024-01-01 --end 2024-12-31 --build --target fwd_ret_6
```

### From Python / notebooks (full pipeline)

```python
from features import build_features
from features.targets import forward_return
from models import run_stage1, run_stage2

df = build_features(["AAPL"], "2024-01-01", "2024-12-31", target="fwd_ret_6")
s1 = run_stage1(df, target_col="target_fwd_ret_6")
s2 = run_stage2(df, features=s1.selected_features, target_col="target_fwd_ret_6")

print(s2.summary())
print(s2.shap_interactions_top)  # feature interaction pairs
```

The output includes:
- **Walk-forward CV R²** (test vs train) — watch the overfit gap
- **SHAP importance** — which features matter most
- **SHAP direction** — ↑ (positive predictor) or ↓ (negative predictor)
- **SHAP interactions** — feature pairs that interact (e.g., "momentum × session_pct")

Results saved to `data/processed/models/stage2/`.

**Note on overfitting**: Default params are deliberately conservative (max_depth=2, high regularization). Early testing showed deeper trees (depth=4) produced ~0.88 overfit gaps. If you relax params, always check the overfit gap.

## Autonomous Research Loop

The research loop runs a predefined queue of experiments automatically, scoring and logging each one. It implements a four-agent design: Quant (proposes experiments), Evaluator (scores), Skeptic (QA checks), and Archivist (writes logs).

### List all experiments

```bash
python research/loop.py --list
```

This prints all 18 experiments with their status (pending / completed / failed) without needing `--tickers` or `--start`/`--end`.

### Run the next batch (default: 3 at a time)

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2024-01-01 --end 2024-12-31
```

Runs the next 3 pending experiments, pauses for review. Run again to continue.

### Change how many experiments run per batch

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2024-01-01 --end 2024-12-31 \
    --batch-size 5
```

### Run all remaining experiments without pausing

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2024-01-01 --end 2024-12-31 \
    --auto
```

### Start from a specific experiment

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2024-01-01 --end 2024-12-31 \
    --from-exp EXP-010
```

### Re-run a specific experiment (clears its previous result)

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2024-01-01 --end 2024-12-31 \
    --rerun EXP-001
```

### Tune sparsity penalty

The sparsity penalty controls feature bloat in Stage 1. Higher values force fewer features to be selected:

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2024-01-01 --end 2024-12-31 \
    --sparsity-penalty 0.05   # aggressive, ~10-20 features
```

Default is `0.02` (moderate, ~30-40 features). See the 2026-04-17 entry in `docs/decisions.md` for calibration guidance.

### Output

Each experiment produces:
- **Console output**: real-time Stage 1 and Stage 2 progress
- **`docs/experiments/EXP-NNN.md`**: full log with config, scores, feature list, Skeptic flags, and Archivist narrative
- **`docs/experiments/index.json`**: machine-readable leaderboard with all experiment results

### Leaderboard / results

```bash
# See all experiment scores
python -c "
import json
data = json.load(open('docs/experiments/index.json'))
exps = sorted(data['experiments'], key=lambda x: x.get('composite_score', -999), reverse=True)
for e in exps:
    if e['status'] == 'completed':
        print(f\"{e['id']:10} score={e.get('composite_score', 'N/A'):.4f}  {e['description']}\")
"
```

Or open any `docs/experiments/EXP-NNN.md` file for the full narrative log.


### Skeptic flags to watch for

| Flag | Meaning |
|------|---------|
| `HIGH_R2` | R² > 0.05 — suspiciously good, check for data leakage |
| `OVERFIT` | Train R² exceeds test R² by > 0.01 |
| `UNSTABLE` | Fold std > 3× \|mean R²\| — signal isn't consistent |
| `MANY_FEATURES` | Stage 1 kept > 60 features — try higher `--sparsity-penalty` |
| `NO_FEATURES` | Stage 1 zeroed all features — alpha too aggressive |

### Running proposed experiments

The preferred way to run new experiments beyond the hardcoded 18 is via `docs/experiments/proposed_mutations.json`. Pre-assign real `EXP-NNN` IDs directly (the loop will skip re-assignment if IDs don't start with `PROP-`). Each proposal can specify a `baseline_experiment` field — the loop will then include a metric-by-metric comparison table in the markdown log:

```json
{
  "id": "EXP-033",
  "description": "Architecture champion: depth=3 + lr=0.05",
  "baseline_experiment": "EXP-032",
  "config_delta": {},
  "stage1_args": {},
  "stage2_args": {"gbm_params": {"max_depth": 3, "learning_rate": 0.05, "max_iter": 300}},
  "needs_rebuild": false
}
```

Run them with:

```bash
python research/loop.py --tickers AAPL MSFT GOOGL \
    --start 2023-01-03 --end 2024-12-31 \
    --from-proposed --auto
```

Use `python research/propose.py` to generate a formatted context block summarising the experiment leaderboard — paste the output into a Claude Code conversation to get proposed experiments.

### Composite score formula

```
score = R²(test) − 0.5 × max(0, train_R² − test_R²) − 0.3 × std(test_R²) + 0.001 × max(0, ICIR)
```

- **Rewards** high out-of-sample R² and consistent IC rank correlation (ICIR > 0)
- **Penalises** overfit gap (train >> test) and fold instability (high variance across folds)

Additional metrics logged per experiment:
- **IC / ICIR** — Spearman rank-correlation between predictions and actuals; ICIR = mean IC / std IC
- **Per-year R² and IC** — whether the signal holds across all calendar years in the dataset
- **Per-ticker R²/IC** — cross-sectional breadth; `n_tickers_positive_r2` should be > 5/10 for a robust signal
- **Feature selection stability** — fraction of CV folds that selected each feature; a feature at 1.0 was chosen every fold

### Adding new experiments

Edit `research/mutations.py` and append to the `MUTATIONS` list:

```python
{
    "id": "EXP-019",
    "description": "lr=0.05 + depth=3 (testing combined best settings)",
    "config_delta": {},                              # no feature rebuild needed
    "stage1_args": {},
    "stage2_args": {"learning_rate": 0.05, "max_depth": 3},
    "needs_rebuild": False,                          # reuse existing feature parquets
},
```

**`needs_rebuild` rule**: Set to `True` only if you change `config_delta` (indicator config changes require new features). Set to `False` for any experiment that only changes Stage 1 or Stage 2 hyperparameters.

**Ordering rule**: Put `needs_rebuild=False` experiments before `needs_rebuild=True` ones to maximise reuse of existing feature parquets.

## Running Tests

Run the full test suite (167 tests) to verify everything works:

```bash
python3 -m pytest tests/ -v
```

Run a specific test file:

```bash
python3 -m pytest tests/test_indicators.py -v
python3 -m pytest tests/test_bias.py -v        # bias/leakage checks
```

Run a single test class or function:

```bash
python3 -m pytest tests/test_walk_forward.py::TestTemporalIntegrity -v
python3 -m pytest tests/test_indicators.py::TestRSI::test_range_0_to_100 -v
```

The test suite uses synthetic data (no API keys or raw data files needed). Tests cover:
- **Correctness**: indicator math, output shapes, column names, value ranges
- **No lookahead bias**: truncating future bars doesn't change past feature values
- **Walk-forward integrity**: train always before test, embargo gap respected, no fold overlap
- **Target isolation**: targets use future data, features don't, modeling code excludes targets
- **Edge cases**: flat prices, short series, NaN warmup, missing data

## Checking What Data You Have

### See which tickers have data
```bash
ls data/raw/prices/intraday/
```

### See which dates exist for a ticker
```bash
ls data/raw/prices/intraday/AAPL/
```

### Check the collection log for errors
```bash
# Show any fetch errors
grep "error" data/raw/metadata/collection_log.csv
```

## Looking Up Historical S&P 500 Members

To find which companies were in the S&P 500 on a specific date:

```bash
python scripts/reconstruct_constituents.py 2023-06-15
```

This is important for backtesting — always use the membership as of the date you're testing, not today's membership (to avoid survivorship bias).

## Where to Put Your Work

| Directory | Purpose | Who writes here |
|-----------|---------|-----------------|
| `data/raw/` | Downloaded market data | Fetch scripts only — do not modify |
| `data/processed/` | Your transformed data (adjusted prices, features, signals) | Your analysis/strategy code |
| `data/cache/` | Temporary files (safe to delete anytime) | Anything |
| `scripts/` | Data collection scripts | — |
| `docs/` | Documentation | — |

**Important**: Never modify files in `data/raw/` from your analysis or strategy code. If you need a transformed version of the data, write it to `data/processed/`.

## Re-downloading Data

If you suspect corrupted data or want to re-fetch a specific ticker/date:

```bash
# Delete the specific file
rm data/raw/prices/intraday/AAPL/2024-01-02.parquet

# Re-fetch (the fetcher will see it's missing and download it)
python scripts/fetch_intraday_prices.py --tickers AAPL --start 2024-01-02 --end 2024-01-02
```

To re-download everything for a ticker, delete its folder and re-run the fetcher.

## Tips

- **Large fetches take time**: ~500 tickers x 250 trading days = 125,000 API calls at ~3/second = ~12 hours. Plan accordingly and let it run overnight if needed.
- **Safe to interrupt**: Press Ctrl+C anytime. The fetcher saves each file as it goes. Re-running picks up where you left off.
- **Overlap is free**: Setting `--start` earlier than needed costs nothing — existing files are skipped instantly.
- **Extended hours included**: The raw data includes pre-market and after-hours bars. Filter in your analysis code if you only want regular session (9:30 AM - 4:00 PM ET = 14:30-21:00 UTC).
