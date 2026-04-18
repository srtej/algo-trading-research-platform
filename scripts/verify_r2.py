"""
Double-check the 0.5% test R² claim with stricter protocol:
 1. Split by DATE not row index (no partial-day leakage at the boundary).
 2. 5-fold expanding walk-forward (not a single 80/20).
 3. Check R² per fold and per year to see if it's one lucky window.
 4. Sanity: shuffled-y baseline (should give R² ≈ 0).
 5. Sanity: constant-prediction R² (should be exactly 0 by definition of r2_score).
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from features.loader import load_feature_matrix

warnings.filterwarnings("ignore")

TICKERS = ["AAPL", "MSFT", "GOOGL", "JPM", "BAC", "GS", "JNJ", "UNH", "XOM", "CVX"]
START, END = "2023-01-03", "2024-12-31"
TARGET = "fwd_ret_6"
META = {"timestamp", "ticker", "open", "high", "low", "close",
        "volume", "vwap", "trade_count", "_date", "date"}


def main():
    print("Loading panel...", flush=True)
    panel = load_feature_matrix(TICKERS, START, END, target=TARGET)
    panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
    panel["date"] = panel["timestamp"].dt.date
    panel = panel.sort_values("timestamp").reset_index(drop=True)

    feat_cols = [c for c in panel.columns
                 if c not in META and not c.startswith("target_")]
    tgt = f"target_{TARGET}"
    print(f"  {len(panel):,} rows, {len(feat_cols)} features", flush=True)

    # === 1. Date-boundary 80/20 ===
    dates = np.array(sorted(panel["date"].unique()))
    cut = dates[int(len(dates) * 0.8)]
    train = panel[panel["date"] < cut]
    test = panel[panel["date"] >= cut]
    print(f"\n[1] Date-boundary split at {cut}", flush=True)
    print(f"    train dates {train['date'].min()}..{train['date'].max()}  "
          f"({len(train):,} rows)", flush=True)
    print(f"    test  dates {test['date'].min()}..{test['date'].max()}  "
          f"({len(test):,} rows)", flush=True)

    tr = train[feat_cols + [tgt]].dropna()
    te = test[feat_cols + [tgt]].dropna()
    Xtr, ytr = tr[feat_cols].values, tr[tgt].values
    Xte, yte = te[feat_cols].values, te[tgt].values
    m = Ridge(alpha=1.0).fit(Xtr, ytr)
    print(f"    train R² = {r2_score(ytr, m.predict(Xtr)):.5f}", flush=True)
    print(f"    test  R² = {r2_score(yte, m.predict(Xte)):+.5f}", flush=True)

    # === 2. 5-fold expanding walk-forward ===
    print("\n[2] 5-fold expanding walk-forward (by date)", flush=True)
    n_dates = len(dates)
    fold_size = n_dates // 6  # 5 test folds after initial train
    results = []
    for k in range(5):
        train_end = dates[fold_size * (k + 1)]
        test_start = train_end
        test_end = dates[min(fold_size * (k + 2), n_dates - 1)]
        tr_mask = panel["date"] < train_end
        te_mask = (panel["date"] >= test_start) & (panel["date"] < test_end)
        tr = panel.loc[tr_mask, feat_cols + [tgt]].dropna()
        te = panel.loc[te_mask, feat_cols + [tgt]].dropna()
        if len(tr) < 1000 or len(te) < 1000:
            continue
        m = Ridge(alpha=1.0).fit(tr[feat_cols].values, tr[tgt].values)
        r2_tr = r2_score(tr[tgt].values, m.predict(tr[feat_cols].values))
        r2_te = r2_score(te[tgt].values, m.predict(te[feat_cols].values))
        results.append(r2_te)
        print(f"    fold {k}: train {train_end}  test [{test_start}..{test_end})  "
              f"train R² {r2_tr:+.5f}  test R² {r2_te:+.5f}", flush=True)
    print(f"    mean test R²: {np.mean(results):+.5f}  "
          f"std: {np.std(results):.5f}", flush=True)

    # === 3. Per-year test R² on the 80/20 split ===
    print("\n[3] Per-year test R² (using 80/20 model above)", flush=True)
    m = Ridge(alpha=1.0).fit(Xtr, ytr)
    test_full = test[feat_cols + [tgt, "date"]].dropna()
    test_full["year"] = pd.to_datetime(test_full["date"]).dt.year
    for yr, sub in test_full.groupby("year"):
        yhat = m.predict(sub[feat_cols].values)
        print(f"    {yr}: n={len(sub):>6}  R² = "
              f"{r2_score(sub[tgt].values, yhat):+.5f}", flush=True)

    # === 4. Shuffled-y baseline ===
    print("\n[4] Shuffled-y baseline (3 trials, 80/20 split)", flush=True)
    rng = np.random.default_rng(0)
    for t in range(3):
        ytr_s = rng.permutation(ytr)
        m = Ridge(alpha=1.0).fit(Xtr, ytr_s)
        r2_te = r2_score(yte, m.predict(Xte))
        print(f"    trial {t}: shuffled test R² = {r2_te:+.5f}", flush=True)

    # === 5. Constant-mean prediction ===
    print("\n[5] Constant-prediction baselines on test", flush=True)
    ybar_tr = ytr.mean()
    print(f"    predict train-mean: R² = "
          f"{r2_score(yte, np.full_like(yte, ybar_tr)):+.5f}", flush=True)
    print(f"    predict zero:       R² = "
          f"{r2_score(yte, np.zeros_like(yte)):+.5f}", flush=True)


if __name__ == "__main__":
    main()
