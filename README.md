# Algo-Trading Research Platform

An end-to-end platform for researching equity trading strategies — data collection and update, featurization, model selection, evaluation, and paper trading — built so the results are trustworthy by construction.

The hard part of financial ML isn't the models; it's that backtests lie by default. Lookahead leakage, survivorship bias, and overfitting to a single lucky window all produce convincing-but-fake results, and they don't announce themselves. This platform is built so those failures are hard to commit and easy to catch — so a signal that looks good on the way out is one you can actually believe.

Built by directing Claude Code on exactly that kind of problem: one where the failure modes aren't foreseeable up front, surface mid-stream, and take a disciplined ML approach to catch.

## Core capabilities

- **Trustworthy by construction.** The common ways a backtest lies — survivorship, lookahead, overfitting to one window — are defended structurally, not by convention: point-in-time membership, target isolation, walk-forward with an embargo, and an out-of-sample block never touched during development. → [Trustworthy by construction](#trustworthy-by-construction)
- **Modular, swappable stages.** Every stage is an independent module you can replace without touching the others — change the data granularity, add a feature, swap the model, or drop in a different live strategy. → [Modular by design](#modular-by-design)
- **Two-stage ML pipeline.** Linear selection (Lasso / Elastic Net) feeds a nonlinear model (gradient boosting + SHAP), and either stage runs alone. This decouples *what's predictive* from *how it predicts*, keeps a wide feature set from overfitting the nonlinear model, and lets you test whether nonlinearity actually adds anything. → [The pipeline](#the-pipeline)
- **Automated experiment harness with skepticism.** Runs experiments end-to-end, scores each on a composite metric, and a skeptic stage auto-flags leakage / overfit / instability — it caught the lookahead bug on its own ([EXP-030](docs/experiments/EXP-030.md)). Every run is logged with full config-and-result provenance. → [experiment logs](docs/experiments/)
- **Layered correctness.** Three independent lines of defense: 169 synthetic-data tests (including bias/leakage and walk-forward-integrity tests), automatic data validation after every fetch, and the runtime skeptic. → [Trustworthy by construction](#trustworthy-by-construction)
- **Research-to-execution.** Most research stops at a backtest; this one places real orders through a strategy-agnostic interface — broker integration, scheduling, a monitoring dashboard, and a free-tier cloud deploy. Paper trading only (Alpaca's paper API) — no real-money execution. → [paper-trading/](paper-trading/README.md)
- **Next — a self-tuning research system.** Everything above is the backbone. Two pieces remain: **(1) autonomous proposal**, a model reading the leaderboard and writing the next experiments (today a human/LLM step), and **(2) closed-loop orchestration with over-search guardrails** — feeding results back automatically under a compute budget and a multiple-testing correction, so the system self-tunes *without* overfitting the metric it optimizes. With those, the platform runs propose → test → critique → repeat on its own while preserving the bias defenses that make its results trustworthy.

## The pipeline

Each stage is an independent module with its own entry point, and each carries a correctness property — not as documentation, but enforced in code.

| Stage | Module | What it does | What it guarantees |
|-------|--------|--------------|--------------------|
| Data collection & update | `scripts/fetch_*.py` | 5-minute bars via Alpaca; S&P 500 membership from Wikipedia; incremental updates | **Point-in-time membership** (no survivorship); raw prices kept unadjusted and immutable |
| Validation | `scripts/validate_data.py` | Auto-runs after every fetch | Membership and prices checked against known facts; parquet scanned for corruption |
| Featurization | `features/` | ~194 indicators via a config-driven registry of pure functions | **Targets isolated from features** — forward-looking columns can't leak into inputs |
| Model selection — Stage 1 | `models/stage1_lasso.py` | Elastic Net / Lasso narrows the full feature set to a stable subset (`--model lasso\|elasticnet`) | **Walk-forward CV with an embargo gap**; sparsity-penalized selection |
| Model selection — Stage 2 | `models/stage2_xgboost.py` | Gradient boosting + SHAP on the survivors — *or any feature list you pass* | Runs independently of Stage 1; same walk-forward discipline |
| Evaluation | `research/evaluator.py` | Composite scoring and diagnostics | R² reported with **IC/ICIR, per-year, per-ticker, feature-stability** — one lucky fold can't pass as signal |
| Experiment harness | `research/` | Runs a queue of experiments end-to-end; an automated **skeptic** scores each one | Flags leakage / overfit / instability automatically; every run logged |
| Paper trading | `paper-trading/` | Places daily orders on an Alpaca paper account (paper only — no real money) | Strategy-agnostic via a `Strategy` interface; ships a labelled demo strategy, not a real signal |

**Model selection stages 1 and 2 are independent** — run Stage 1 alone for feature selection, run Stage 2 alone on any feature list, or chain them. The experiment harness is *automated but human-in-the-loop*: it executes and critiques a queue of experiments, and a proposer summarizes the results so you decide what to try next (it is not a closed-loop auto-tuner).

## Modular by design

Each stage can be replaced without touching the others:

- **Data** — swap the Alpaca timeframe to change granularity (1-min, 15-min). Bar-size assumptions live in two documented constants (`BARS_PER_SESSION`, window configs in bars), so a different interval is a small, contained change — not a rewrite.
- **Featurization** — add an indicator as a pure function plus one registry entry and a config toggle; nothing downstream changes.
- **Model selection** — Stage 1 and Stage 2 are separate CLIs; swap the linear model, or drop in a different Stage 2 estimator.
- **Evaluation** — scoring is a standalone module; add a metric without touching the models.
- **Paper trading** — implement the `Strategy` protocol (`generate_signals` + `universe`); the broker, scheduler, and dashboard are unchanged.

## Trustworthy by construction

The platform's reason to exist is that these defenses are enforced, not assumed:

- Point-in-time index membership, so backtests never see tomorrow's constituents
- Targets physically separated from features, so a forward return can't leak into an input
- Walk-forward validation only, with an embargo gap between train and test
- Metrics beyond R² — IC/ICIR, per-year, per-ticker, feature-selection stability — so a single window can't masquerade as edge
- A contiguous out-of-sample block reserved for final checks and never used during development (no feature choice, hyperparameter, or experiment is selected on it — so a good number there is real, not fit)
- 169 synthetic-data tests, including dedicated bias/leakage and walk-forward integrity checks

**These aren't theoretical — the platform has caught real traps:**

- **Lookahead leakage.** A momentum feature was broadcasting future bars into the past. The automated skeptic flagged it on its own — `HIGH_R2` fired on [EXP-030](docs/experiments/EXP-030.md) (test R²=0.056) and [EXP-031](docs/experiments/EXP-031.md) (0.080, plus an overfit flag) — *before* the bug was diagnosed. With the leak fixed, the inflated R² (0.056–0.080 on the affected runs, against a ~0.003 baseline) collapsed to ~0.
- **Validation illusion.** An 80/20 split read +0.005 R² and looked like signal; the same data under 5-fold walk-forward read −0.015 — the split had simply landed on one lucky late-2024 window.
- **Metric artifact.** A grouped information-coefficient scan surfaced |IC|≈0.44 on close-level features. It turned out to be rank-equivalence to the same-day close — an artifact of how the target was constructed, not predictive power.

Each decision is logged in [`docs/decisions.md`](docs/decisions.md); sample evaluation output (Stage 1/2 R², SHAP, fold timeline, skeptic flags) is in the per-experiment logs — see a clean run, [EXP-001](docs/experiments/EXP-001.md), and a flagged one, [EXP-030](docs/experiments/EXP-030.md) — with all 33 experiments indexed in [`docs/experiments/`](docs/experiments/).

## Reproduce

**Prerequisites:** Python 3.10+. The full pipeline on real data needs a free [Alpaca](https://alpaca.markets/) account (API key + secret) for market data. The test suite needs neither keys nor data.

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -v        # 169 tests, no keys or data
```

Full pipeline on real data:

```bash
# credentials in .env (gitignored) — from the Alpaca dashboard
echo "ALPACA_API_KEY=your_key"       >> .env
echo "ALPACA_SECRET_KEY=your_secret" >> .env

python scripts/fetch_sp500_constituents.py
python scripts/fetch_intraday_prices.py     # validation runs automatically
python scripts/build_features.py
python scripts/run_stage1.py
python scripts/run_stage2.py
python research/loop.py --tickers AAPL MSFT --start 2023-01-03 --end 2024-12-31   # experiment harness
```

Raw market data is excluded from git (large, re-fetchable); `data/raw/` is read-only outside the `fetch_*` scripts. The paper-trading harness has its own setup — see [`paper-trading/README.md`](paper-trading/README.md).

## Repo map

```
scripts/        Data collection, validation, CLI entry points
features/       Indicators + targets (pure functions, lookahead-isolated)
models/         Walk-forward CV, Stage 1 (Lasso/EN), Stage 2 (GBM + SHAP)
research/       Experiment harness, evaluation, barrier-strategy EDA/backtests
tests/          169 pytest tests (synthetic data)
docs/           Methodology, feature definitions, experiment logs, decision log
data/           raw/ (immutable, gitignored) · processed/ · cache/
paper-trading/  Strategy-agnostic live paper-trading harness
```

[`CLAUDE.md`](CLAUDE.md) holds the project rules and module layout, kept in-repo since the platform was built with AI coding tools.

## License

MIT — see [LICENSE](LICENSE). Permissive: anyone may use, modify, and redistribute (including commercially) provided they keep the copyright notice; no warranty.
