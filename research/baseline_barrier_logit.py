"""Baseline: L1 logistic regression predicting barrier breach (+1.2% in 2h upper-only).

Walk-forward CV. Reports precision@top-decile overall and within each vol quartile,
so we can tell if the model adds info beyond the trivial vol-regime baseline.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, ".")
from models.walk_forward import WalkForwardCV

RAW_DIR = Path("data/raw/prices/intraday")
FEAT_DIR = Path("data/processed/features")
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "JPM", "BAC", "GS", "XOM", "CVX", "JNJ", "UNH"]
X_BARRIER = 0.008
H = 24
NON_FEATURE_COLS = {"timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count", "ticker"}


def build_labels(ticker: str) -> pd.DataFrame:
    files = sorted((RAW_DIR / ticker).glob("*.parquet"))
    px = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    px = px.sort_values("timestamp").set_index("timestamp")
    px = px.between_time("14:30", "21:00")
    date = pd.Series(px.index.date, index=px.index)
    fwd_high = px["high"].shift(-1).rolling(H, min_periods=H).max().shift(-(H - 1))
    same_day = date.values == np.roll(date.values, -H)
    same_day[-H:] = False
    lab = pd.DataFrame(index=px.index)
    lab["label"] = (fwd_high >= px["close"] * (1 + X_BARRIER)).astype(int)
    lab["vol20"] = px["close"].pct_change().rolling(20).std()
    lab = lab[same_day & fwd_high.notna()]
    return lab


def load_features(ticker: str) -> pd.DataFrame:
    files = sorted((FEAT_DIR / ticker).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df.sort_values("timestamp").set_index("timestamp")
    return df


def assemble(ticker: str) -> pd.DataFrame:
    feats = load_features(ticker)
    labs = build_labels(ticker)
    df = feats.join(labs, how="inner")
    df["ticker"] = ticker
    return df


def precision_at_topk(y_true: np.ndarray, scores: np.ndarray, k_frac: float) -> tuple[float, int]:
    n = len(scores)
    k = max(1, int(n * k_frac))
    top_idx = np.argsort(scores)[-k:]
    return y_true[top_idx].mean(), k


def main():
    print("Assembling features + labels...")
    parts = [assemble(t) for t in UNIVERSE]
    full = pd.concat(parts).sort_index()
    feat_cols = [c for c in full.columns if c not in NON_FEATURE_COLS and c not in {"label", "vol20"}]
    full = full.dropna(subset=feat_cols + ["label", "vol20"])
    print(f"Total rows: {len(full):,} | features: {len(feat_cols)} | base rate: {full['label'].mean()*100:.2f}%")

    # Vol quartiles (global, computed once — used only for reporting)
    full["vol_q"] = pd.qcut(full["vol20"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])

    X = full[feat_cols].values
    y = full["label"].values
    dates = np.array([ts.date() for ts in full.index])

    cv = WalkForwardCV(n_splits=5, test_days=60, min_train_days=180, embargo_days=1, expanding=True)

    all_test_rows = []
    for i, (tr, te) in enumerate(cv.split(X, dates=dates)):
        scaler = StandardScaler().fit(X[tr])
        Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
        # handle any remaining NaN/inf from scaling (features with zero variance)
        Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
        Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)
        model = LogisticRegression(penalty="l1", solver="saga", C=0.01, max_iter=500, n_jobs=-1)
        model.fit(Xtr, y[tr])
        proba = model.predict_proba(Xte)[:, 1]
        n_nonzero = int((model.coef_ != 0).sum())
        print(f"Fold {i+1}: train={len(tr):,}  test={len(te):,}  base={y[te].mean()*100:.2f}%  "
              f"nonzero_coefs={n_nonzero}")
        fold_df = full.iloc[te][["label", "vol_q"]].copy()
        fold_df["score"] = proba
        fold_df["fold"] = i + 1
        all_test_rows.append(fold_df)

    pooled = pd.concat(all_test_rows)
    print(f"\nPooled test set: {len(pooled):,} rows | base rate: {pooled['label'].mean()*100:.2f}%")

    print("\n=== Precision @ top decile (overall) ===")
    for frac in [0.10, 0.05, 0.01]:
        p, k = precision_at_topk(pooled["label"].values, pooled["score"].values, frac)
        print(f"top {frac*100:>4.1f}% (k={k:>6,}): precision = {p*100:.2f}%   "
              f"(lift over base: {p/pooled['label'].mean():.2f}x)")

    print("\n=== Precision @ top decile WITHIN each vol quartile ===")
    for q in ["Q1_low", "Q2", "Q3", "Q4_high"]:
        sub = pooled[pooled["vol_q"] == q]
        base = sub["label"].mean()
        p10, k10 = precision_at_topk(sub["label"].values, sub["score"].values, 0.10)
        p05, k05 = precision_at_topk(sub["label"].values, sub["score"].values, 0.05)
        print(f"{q}: n={len(sub):>7,}  base={base*100:5.2f}%  "
              f"top10%={p10*100:5.2f}% (lift {p10/base:.2f}x)  "
              f"top5%={p05*100:5.2f}% (lift {p05/base:.2f}x)")

    print("\n=== Precision @ top decile by year ===")
    pooled["year"] = pooled.index.year
    for y_ in sorted(pooled["year"].unique()):
        sub = pooled[pooled["year"] == y_]
        base = sub["label"].mean()
        p10, _ = precision_at_topk(sub["label"].values, sub["score"].values, 0.10)
        print(f"{y_}: n={len(sub):>7,}  base={base*100:5.2f}%  top10%={p10*100:5.2f}% (lift {p10/base:.2f}x)")


if __name__ == "__main__":
    main()
