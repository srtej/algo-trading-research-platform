#!/usr/bin/env python3
"""
Autonomous research loop for algo trading experiments.

Agents
------
  Quant     — the mutation queue (mutations.py) proposes what to try next
  Evaluator — scores each result with a composite metric (evaluator.py)
  Skeptic   — flags bias, overfitting, and instability concerns (skeptic.py)
  Archivist — writes per-experiment markdown logs to docs/experiments/

Usage
-----
    # Run 3 experiments, then pause for review:
    python research/loop.py --tickers AAPL MSFT --start 2024-01-01 --end 2024-12-31

    # Smaller batch for a quick sanity check:
    python research/loop.py --tickers AAPL --start 2024-06-01 --end 2024-12-31 --batch-size 1

    # Skip the review prompt (overnight mode):
    python research/loop.py --tickers AAPL MSFT --start 2024-01-01 --end 2024-12-31 --auto

    # Resume from a specific experiment:
    python research/loop.py --tickers AAPL --start 2024-01-01 --end 2024-12-31 --from-exp EXP-004

    # Rerun a single experiment (ignores completed status):
    python research/loop.py --tickers AAPL --start 2024-01-01 --end 2024-12-31 --rerun EXP-003

Notes
-----
  - Experiment state is persisted in docs/experiments/index.json.
    Re-running the script skips already-completed experiments.
  - CLI-only mutations (EXP-001 to EXP-010) reuse the baseline feature parquets.
    Config mutations (EXP-011+) rebuild features from raw data.
  - SHAP interaction computation is skipped (--no-interactions) to keep
    experiments fast; re-enable manually if you want interaction analysis.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Make project root importable regardless of where the script is called from
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from features import build_features, load_feature_matrix
from models.stage1_lasso import run_stage1
from models.stage2_xgboost import run_stage2
from research.mutations import MUTATIONS
from research import evaluator, skeptic

EXPERIMENTS_DIR = _ROOT / "docs" / "experiments"
INDEX_FILE = EXPERIMENTS_DIR / "index.json"


# ── Index persistence ──────────────────────────────────────────────────────────

def load_index() -> dict[str, dict]:
    if not INDEX_FILE.exists():
        return {}
    return json.loads(INDEX_FILE.read_text())


def save_index(index: dict[str, dict]) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    INDEX_FILE.write_text(json.dumps(index, indent=2))


# ── Per-experiment markdown log ────────────────────────────────────────────────

def write_experiment_log(rec: dict, index: dict | None = None) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    s = rec["summary"]
    lines = [
        f"# {rec['id']}: {rec['description']}",
        "",
        f"**Status:** {rec['status']}  ",
        f"**Score:** {rec['score']:.6f}  ",
        f"**Timestamp:** {rec['timestamp']}  ",
        f"**Duration:** {rec['duration_s']:.0f}s  ",
        f"**Tickers:** {', '.join(rec['tickers'])}  ",
        f"**Period:** {rec['start']} → {rec['end']}  ",
        "",
        "## What Changed",
        "",
    ]
    if rec["config_delta"] or rec["stage1_args"] or rec["stage2_args"]:
        if rec["config_delta"]:
            lines.append(f"- Feature config override: `{json.dumps(rec['config_delta'])}`")
        for k, v in rec["stage1_args"].items():
            lines.append(f"- Stage 1 `{k}`: `{v}`")
        for k, v in rec["stage2_args"].items():
            lines.append(f"- Stage 2 `{k}`: `{v}`")
    else:
        lines.append("_(none — baseline)_")

    lines += [
        "",
        "## Stage 1 — Feature Selection",
        "",
        f"- **Features selected:** {s.get('n_features_selected', '?')} / {s.get('n_features_in', '?')}",
        f"- **Walk-forward R²:** {s.get('s1_r2', 0):.4f}",
        "",
        "## Stage 2 — Gradient Boosting",
        "",
        f"- **Test R²:** {s.get('s2_r2', 0):.6f} ± {s.get('s2_r2_std', 0):.6f}",
        f"- **Train R²:** {s.get('s2_train_r2', 0):.6f}",
        f"- **Overfitting gap:** {s.get('overfitting_gap', 0):.6f}",
        f"- **Test MAE:** {s.get('s2_mae', 0):.6f}",
        "",
        "## Top 5 Features (SHAP)",
        "",
        "| Feature | Importance | Direction |",
        "|---------|-----------|-----------|",
    ]
    for feat, imp, direction in s.get("top_features", []):
        sign = "+" if direction >= 0 else "−"
        lines.append(f"| `{feat}` | {imp:.6f} | {sign}{abs(direction):.2f} |")

    # Cost-adjusted trading metrics
    cost_bps = int(round(s.get("cost_threshold", 0.001) * 10000))
    hit_rate = s.get("hit_rate")
    hit_filt = s.get("hit_rate_filtered")
    trade_freq = s.get("trade_frequency")
    net_ret = s.get("net_return_per_bar")

    lines += ["", f"## Cost-Adjusted Metrics (threshold: {cost_bps} bps round-trip)", ""]
    if hit_rate is not None:
        lines += [
            f"- **Hit rate (all bars):** {hit_rate:.1%}",
            f"- **Hit rate (\\|pred\\| > {cost_bps} bps):** {hit_filt:.1%}",
            f"- **Trade frequency:** {trade_freq:.1%} of bars",
            f"- **Net return per bar:** {net_ret:+.6f}  "
            f"({'profitable' if net_ret > 0 else 'loss-making'} after costs)",
        ]
    else:
        lines.append("_(not available — experiment pre-dates cost instrumentation)_")

    # Per-fold timeline (chronological walk-forward folds = implicit time series)
    fold_scores = rec.get("stage2_json", {}).get("fold_scores", [])
    if fold_scores:
        _SPARK = " ▁▂▃▄▅▆▇█"
        r2_vals = [f.get("test_r2", 0.0) for f in fold_scores]
        r2_min, r2_max = min(r2_vals), max(r2_vals)
        r2_range = r2_max - r2_min if r2_max != r2_min else 1.0

        def _spark(v: float) -> str:
            idx = int((v - r2_min) / r2_range * (len(_SPARK) - 1))
            return _SPARK[max(0, min(idx, len(_SPARK) - 1))]

        spark = "".join(_spark(v) for v in r2_vals)
        lines += [
            "",
            "## Fold Timeline (chronological, earliest → latest)",
            "",
            f"  Trend: `{spark}`",
            "",
            f"  {'Fold':<6} {'Test R²':>9} {'Train R²':>9} {'Gap':>8} {'MAE':>8} {'Iters':>6}",
            f"  {'─'*6} {'─'*9} {'─'*9} {'─'*8} {'─'*8} {'─'*6}",
        ]
        for i, f in enumerate(fold_scores, 1):
            tr2 = f.get("test_r2", 0.0)
            rr2 = f.get("train_r2", 0.0)
            gap = rr2 - tr2
            mae = f.get("test_mae", 0.0)
            iters = f.get("n_iterations", "?")
            lines.append(
                f"  {i:<6} {tr2:>9.5f} {rr2:>9.5f} {gap:>8.5f} {mae:>8.5f} {str(iters):>6}"
            )

    # Baseline comparison
    baseline_id = rec.get("baseline_experiment")
    if baseline_id and index and baseline_id in index:
        bs = index[baseline_id].get("summary", {})
        lines += [
            "",
            f"## Baseline Comparison (vs {baseline_id}: {index[baseline_id].get('description', '')})",
            "",
            f"| Metric | This experiment | {baseline_id} | Delta |",
            "|--------|----------------|---------------|-------|",
        ]
        _cmp_metrics = [
            ("score",          "Composite score"),
            ("s2_r2",          "Test R²"),
            ("s2_r2_std",      "R² std"),
            ("overfitting_gap","Overfit gap"),
            ("mean_ic",        "Mean IC"),
            ("icir",           "ICIR"),
            ("hit_rate_filtered", "Hit rate (filtered)"),
            ("net_return_per_bar", "Net return/bar"),
        ]
        for key, label in _cmp_metrics:
            curr = s.get(key)
            base = bs.get(key)
            if curr is not None and base is not None:
                delta = curr - base
                arrow = "▲" if delta > 0 else ("▼" if delta < 0 else "—")
                lines.append(
                    f"| {label} | {curr:.6f} | {base:.6f} | {arrow} {delta:+.6f} |"
                )
        # Per-year R² side-by-side
        curr_yr = s.get("per_year_r2", {})
        base_yr = bs.get("per_year_r2", {})
        if curr_yr or base_yr:
            lines += ["", "**Per-year R²:**", ""]
            all_years = sorted(set(curr_yr) | set(base_yr))
            for yr in all_years:
                c = curr_yr.get(yr)
                b = base_yr.get(yr)
                if c is not None and b is not None:
                    lines.append(f"- {yr}: {c:.6f} (this) vs {b:.6f} (baseline) → {c-b:+.6f}")
                elif c is not None:
                    lines.append(f"- {yr}: {c:.6f} (this) vs — (no baseline)")
    elif baseline_id:
        lines += [
            "",
            f"## Baseline Comparison (vs {baseline_id})",
            "",
            f"_(baseline experiment not yet in index — run {baseline_id} first)_",
        ]

    lines += ["", "## Skeptic Flags", ""]
    if rec["skeptic_flags"]:
        for flag in rec["skeptic_flags"]:
            lines.append(f"- ⚠ {flag}")
    else:
        lines.append("_(none)_")

    (EXPERIMENTS_DIR / f"{rec['id']}.md").write_text("\n".join(lines) + "\n")


# ── Core experiment runner ─────────────────────────────────────────────────────

def run_experiment(
    mut: dict,
    tickers: list[str],
    start: str,
    end: str,
    force_rebuild: bool = False,
    sparsity_penalty: float = 0.02,
    index: dict | None = None,
) -> dict:
    exp_id = mut["id"]
    desc = mut["description"]
    config_delta: dict = mut["config_delta"]
    s1_overrides: dict = mut["stage1_args"]
    s2_overrides: dict = mut["stage2_args"]
    needs_rebuild: bool = mut["needs_rebuild"] or force_rebuild
    baseline_id: str | None = mut.get("baseline_experiment")

    print(f"\n{'=' * 70}")
    print(f"  {exp_id}: {desc}")
    print(f"{'=' * 70}")
    t0 = time.time()

    # ── Build / load features ──────────────────────────────────────────────────
    target_col = s1_overrides.get("target_col", "target_fwd_ret_6")
    target_name = target_col.replace("target_", "")

    if needs_rebuild:
        print(f"\n[Quant] Building features (config_delta={bool(config_delta)})...")
        df = build_features(
            tickers, start, end,
            config=config_delta if config_delta else None,
            save=True,
        )
        df = load_feature_matrix(tickers, start, end, target=target_name)
    else:
        print("\n[Quant] Loading pre-computed features...")
        df = load_feature_matrix(tickers, start, end, target=target_name)
        if df.empty:
            raise RuntimeError(
                "No pre-computed features found. Run EXP-001 first (or use --rebuild)."
            )

    print(f"  Loaded {len(df):,} rows, {len(df.columns)} columns")

    # ── Stage 1: feature selection ─────────────────────────────────────────────
    print(f"\n[Quant] Stage 1 — feature selection via "
          f"{s1_overrides.get('model_type', 'elasticnet').upper()}...")
    s1_kwargs = dict(
        target_col=target_col,
        model_type="elasticnet",
        l1_ratio=0.5,
        n_splits=5,
        test_days=20,
        min_train_days=60,
        embargo_days=1,
        n_alphas=50,
        sparsity_penalty=sparsity_penalty,
        save=True,
    )
    s1_kwargs.update(s1_overrides)
    s1 = run_stage1(df, **s1_kwargs)

    if s1.n_features_selected == 0:
        print("  [Skeptic] 0 features selected — skipping Stage 2")
        duration = time.time() - t0
        rec = {
            "id": exp_id, "description": desc,
            "timestamp": datetime.now().isoformat(), "duration_s": round(duration, 1),
            "tickers": tickers, "start": start, "end": end,
            "config_delta": config_delta, "stage1_args": s1_overrides, "stage2_args": s2_overrides,
            "baseline_experiment": baseline_id,
            "score": float("-inf"), "status": "FLAG",
            "skeptic_flags": ["NO_FEATURES: Stage 1 selected 0 features"],
            "summary": {"n_features_in": s1.n_features_in, "n_features_selected": 0},
            "stage1_json": dataclasses.asdict(s1), "stage2_json": {},
        }
        write_experiment_log(rec, index=index)
        return rec

    # ── Stage 2: gradient boosting + SHAP ─────────────────────────────────────
    print(f"\n[Quant] Stage 2 — gradient boosting on {s1.n_features_selected} features...")
    s2_target = s2_overrides.get("target_col", target_col)
    s2_gbm_params = s2_overrides.get("gbm_params", {"max_depth": 2, "learning_rate": 0.01, "max_iter": 300})
    s2 = run_stage2(
        df,
        features=s1.selected_features,
        target_col=s2_target,
        n_splits=5,
        test_days=20,
        min_train_days=60,
        embargo_days=1,
        gbm_params=s2_gbm_params,
        compute_interactions=False,
        save=True,
    )

    # ── Evaluate + Skeptic check ───────────────────────────────────────────────
    composite = evaluator.score(s1, s2)
    summary = evaluator.summarize(s1, s2)
    flags = skeptic.check(s1, s2)

    print(f"\n[Skeptic] {'CLEAN' if not flags else f'{len(flags)} flag(s)'}")
    for f in flags:
        print(f"  ⚠ {f}")

    duration = time.time() - t0
    rec = {
        "id": exp_id, "description": desc,
        "timestamp": datetime.now().isoformat(), "duration_s": round(duration, 1),
        "tickers": tickers, "start": start, "end": end,
        "config_delta": config_delta, "stage1_args": s1_overrides, "stage2_args": s2_overrides,
        "baseline_experiment": baseline_id,
        "score": round(composite, 6), "status": "FLAG" if flags else "PASS",
        "skeptic_flags": flags,
        "summary": summary,
        "stage1_json": dataclasses.asdict(s1),
        "stage2_json": dataclasses.asdict(s2),
    }
    write_experiment_log(rec, index=index)
    print(f"\n  Score: {composite:.6f}  |  Status: {rec['status']}  |  Duration: {duration:.0f}s")
    return rec


# ── Review table printer ───────────────────────────────────────────────────────

def print_review(
    batch_ids: set[str],
    index: dict[str, dict],
    proposed_ids: set[str] | None = None,
) -> None:
    proposed_ids = proposed_ids or set()
    all_recs = sorted(
        index.values(),
        key=lambda r: r["score"] if r["score"] != float("-inf") else -999,
        reverse=True,
    )

    print(f"\n{'╔' + '═' * 74 + '╗'}")
    print(f"{'║':1}{'EXPERIMENT REVIEW':^74}{'║':1}")
    print(f"{'╚' + '═' * 74 + '╝'}")
    print()
    print(f"  {'ID':<10} {'Description':<38} {'Score':>8} {'R²test':>8} {'Gap':>7} {'Sel':>4} {'Status'}")
    print(f"  {'─' * 10} {'─' * 38} {'─' * 8} {'─' * 8} {'─' * 7} {'─' * 4} {'─' * 8}")

    for rec in all_recs:
        s = rec["summary"]
        r2 = s.get("s2_r2", 0.0)
        gap = s.get("overfitting_gap", 0.0)
        n_sel = s.get("n_features_selected", "?")
        marker = " ◀" if rec["id"] in batch_ids else ""
        flag_marker = " ⚠" if rec["skeptic_flags"] else ""
        proposed_marker = " ★" if rec["id"] in proposed_ids else ""
        print(
            f"  {rec['id']:<10} {rec['description'][:38]:<38} "
            f"{rec['score']:>8.5f} {r2:>8.5f} {gap:>7.5f} {str(n_sel):>4} "
            f"{rec['status']:<8}{marker}{flag_marker}{proposed_marker}"
        )

    if batch_ids:
        batch_recs = [index[i] for i in batch_ids if i in index]
        if batch_recs:
            best = max(batch_recs, key=lambda r: r["score"])
            print(f"\n  Best this batch : {best['id']} — {best['description']}")
            print(f"  Score           : {best['score']:.6f}  |  "
                  f"R²(test)={best['summary'].get('s2_r2', 0):.5f}  |  "
                  f"Gap={best['summary'].get('overfitting_gap', 0):.5f}")

    flagged = [r for r in all_recs if r["id"] in batch_ids and r["skeptic_flags"]]
    if flagged:
        print(f"\n  Skeptic flags this batch:")
        for rec in flagged:
            for flag in rec["skeptic_flags"]:
                print(f"    [{rec['id']}] {flag}")

    print(f"\n  Logs: docs/experiments/")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous research loop — runs experiments and pauses for review",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--tickers", nargs="+", default=None,
                        help="Ticker symbols (e.g. AAPL MSFT GOOGL)")
    parser.add_argument("--start", default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--batch-size", type=int, default=3,
                        help="Experiments per review pause (default: 3)")
    parser.add_argument("--auto", action="store_true",
                        help="Skip review prompts — run all experiments unattended")
    parser.add_argument("--from-exp", metavar="ID",
                        help="Start queue from this experiment ID (e.g. EXP-004)")
    parser.add_argument("--rerun", metavar="ID",
                        help="Force-rerun a specific experiment (ignores completed status)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild features on the first experiment of this run")
    parser.add_argument("--sparsity-penalty", type=float, default=0.02,
                        help="Feature-count penalty in Stage 1 alpha selection "
                             "(default: 0.02). Higher = fewer features selected.")
    parser.add_argument("--list", action="store_true",
                        help="Print the mutation queue and exit")
    parser.add_argument(
        "--from-proposed", metavar="PATH", nargs="?",
        const="docs/experiments/proposed_mutations.json",
        help="Load proposed mutations from JSON (created by research/propose.py) "
             "and append them to the run queue. Assigns real EXP-NNN IDs "
             "continuing from the highest completed experiment. "
             "Default path: docs/experiments/proposed_mutations.json",
    )
    args = parser.parse_args()

    if args.list:
        print(f"\n{'ID':<10} {'needs_rebuild':<14} Description")
        print(f"{'─' * 10} {'─' * 14} {'─' * 50}")
        for m in MUTATIONS:
            rb = "rebuild" if m["needs_rebuild"] else "reuse cache"
            print(f"{m['id']:<10} {rb:<14} {m['description']}")
        return

    if not (args.tickers and args.start and args.end):
        parser.error("--tickers, --start, and --end are required unless using --list")

    index = load_index()

    if args.rerun:
        if args.rerun in index:
            del index[args.rerun]
            save_index(index)
            print(f"  Cleared {args.rerun} from completed experiments — will rerun.")
        else:
            print(f"  {args.rerun} not in completed experiments.")

    pending = [m for m in MUTATIONS if m["id"] not in index]
    if args.from_exp:
        start_ids = [m["id"] for m in MUTATIONS]
        if args.from_exp not in start_ids:
            print(f"ERROR: Unknown experiment ID '{args.from_exp}'. Use --list to see IDs.")
            sys.exit(1)
        idx = start_ids.index(args.from_exp)
        pending = [m for m in pending if MUTATIONS.index(m) >= idx]

    # Load LLM-proposed mutations if --from-proposed is set
    proposed_ids: set[str] = set()
    if args.from_proposed:
        proposed_path = Path(args.from_proposed)
        if not proposed_path.exists():
            print(f"ERROR: Proposed mutations file not found: {proposed_path}")
            print("  Run: python research/propose.py --n 5")
            sys.exit(1)
        raw_proposals: list[dict] = json.loads(proposed_path.read_text())
        # If proposals already have real EXP-NNN IDs (from a previous run),
        # reuse them. Otherwise assign new IDs continuing from the highest
        # completed experiment and write them back to the file so subsequent
        # runs don't re-assign and create duplicates.
        needs_id_write = any(p.get("id", "").startswith("PROP-") for p in raw_proposals)
        if needs_id_write:
            max_id = max(
                (int(k.split("-")[1]) for k in index if k.startswith("EXP-")),
                default=len(MUTATIONS),
            )
            for i, prop in enumerate(raw_proposals):
                prop["id"] = f"EXP-{max_id + i + 1:03d}"
            proposed_path.write_text(json.dumps(raw_proposals, indent=2))
        for prop in raw_proposals:
            proposed_ids.add(prop["id"])
            if prop["id"] not in index:
                pending.append(prop)
        print(f"  Loaded {len(raw_proposals)} proposal(s) from {proposed_path}")
        print(f"  Assigned IDs: {', '.join(sorted(proposed_ids))}")

    if not pending:
        print("\nAll experiments in the queue are already completed.")
        print("Use --rerun <ID> to rerun one, add new mutations to research/mutations.py,")
        print("or run: python research/propose.py --n 5  to generate LLM proposals.")
        print_review(set(), index, proposed_ids)
        return

    print(f"\nAlgo Trading Research Loop")
    print(f"  Tickers    : {', '.join(args.tickers)}")
    print(f"  Period     : {args.start}  →  {args.end}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Queue      : {len(pending)} experiment(s) pending")
    print(f"  Mode       : {'auto (no prompts)' if args.auto else 'interactive (pauses for review)'}")

    force_rebuild = args.rebuild

    while pending:
        batch = pending[: args.batch_size]
        pending = pending[args.batch_size :]
        batch_ids: set[str] = set()

        print(f"\n{'─' * 70}")
        print(f"  Batch: {[m['id'] for m in batch]}")
        print(f"{'─' * 70}")

        for mut in batch:
            try:
                rec = run_experiment(
                    mut, args.tickers, args.start, args.end,
                    force_rebuild=force_rebuild,
                    sparsity_penalty=args.sparsity_penalty,
                    index=index,
                )
            except Exception as exc:
                print(f"\n  ERROR in {mut['id']}: {exc}")
                import traceback
                traceback.print_exc()
                rec = {
                    "id": mut["id"], "description": mut["description"],
                    "timestamp": datetime.now().isoformat(), "duration_s": 0,
                    "tickers": args.tickers, "start": args.start, "end": args.end,
                    "config_delta": mut["config_delta"],
                    "stage1_args": mut["stage1_args"],
                    "stage2_args": mut["stage2_args"],
                    "score": float("-inf"), "status": "FAIL",
                    "skeptic_flags": [f"EXCEPTION: {exc}"],
                    "summary": {}, "stage1_json": {}, "stage2_json": {},
                }

            index[mut["id"]] = rec
            save_index(index)
            batch_ids.add(mut["id"])
            force_rebuild = False

        print_review(batch_ids, index, proposed_ids)

        if not pending:
            print("\n  All queued experiments complete.")
            print("  Run: python research/propose.py --n 5  to generate the next batch of proposals.")
            break

        if not args.auto:
            print(f"\n  {len(pending)} experiment(s) remaining.")
            ans = input("  Continue with next batch? [y/N] ").strip().lower()
            if ans not in ("y", "yes"):
                print("  Paused. Re-run the same command to continue from where you left off.")
                break
        else:
            print(f"\n  [auto] Next batch ({len(pending)} remaining)...")


if __name__ == "__main__":
    main()
