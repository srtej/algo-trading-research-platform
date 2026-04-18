"""PnL simulation for the L1-logit barrier-breach strategy.

For each top-K% entry selected by the walk-forward model:
  - If the +X% barrier is breached within H bars: exit at barrier price.
  - Else: exit at the close of bar t+H (time-out).
Apply round-trip cost. Report per-trade PnL, total PnL, Sharpe.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

import sys
sys.path.insert(0, ".")
from models.walk_forward import WalkForwardCV

RAW_DIR = Path("data/raw/prices/intraday")
FEAT_DIR = Path("data/processed/features")
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "JPM", "BAC", "GS", "XOM", "CVX", "JNJ", "UNH"]
H = 24
COST_BPS = 5              # round-trip cost (5 bps total, i.e. 2.5 bps each side)
NON_FEATURE_COLS = {"timestamp", "open", "high", "low", "close", "volume", "vwap", "trade_count", "ticker"}


def build_labels_and_exits(ticker: str, x_barrier: float) -> pd.DataFrame:
    """Build label + actual exit return for each entry bar."""
    files = sorted((RAW_DIR / ticker).glob("*.parquet"))
    px = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    px = px.sort_values("timestamp").set_index("timestamp").between_time("14:30", "21:00")

    high = px["high"].values
    close = px["close"].values
    n = len(px)
    dates = np.array(pd.Series(px.index.date).values)

    label = np.zeros(n, dtype=np.int8)
    exit_ret = np.full(n, np.nan)      # realized return (gross, no costs) from close[t] to exit
    valid = np.zeros(n, dtype=bool)

    for t in range(n - H):
        if dates[t] != dates[t + H]:
            continue
        valid[t] = True
        entry = close[t]
        target = entry * (1 + x_barrier)
        window_high = high[t + 1: t + H + 1]
        hit_positions = np.where(window_high >= target)[0]
        if len(hit_positions) > 0:
            label[t] = 1
            # Exit at barrier. Assume fill at target price (conservative — real fill could be slightly above).
            exit_ret[t] = x_barrier
        else:
            # Time-out exit at close of bar t+H
            exit_ret[t] = close[t + H] / entry - 1.0

    out = pd.DataFrame({"label": label, "exit_ret": exit_ret}, index=px.index)
    out["vol20"] = px["close"].pct_change().rolling(20).std().values
    return out[valid]


def load_features(ticker: str) -> pd.DataFrame:
    files = sorted((FEAT_DIR / ticker).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values("timestamp").set_index("timestamp")


def run_for_x(x_barrier: float, top_k_frac: float = 0.05):
    print(f"\n{'='*70}")
    print(f"PnL simulation: X={x_barrier*100:.2f}%, top-{top_k_frac*100:.0f}% entries, "
          f"H={H} bars, round-trip cost={COST_BPS} bps")
    print('='*70)

    parts = []
    for t in UNIVERSE:
        f = load_features(t)
        lab = build_labels_and_exits(t, x_barrier)
        df = f.join(lab, how="inner")
        df["ticker"] = t
        parts.append(df)
    full = pd.concat(parts).sort_index()
    feat_cols = [c for c in full.columns if c not in NON_FEATURE_COLS and c not in {"label", "exit_ret", "vol20"}]
    full = full.dropna(subset=feat_cols + ["label", "exit_ret", "vol20"])
    full["vol_q"] = pd.qcut(full["vol20"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    print(f"Total rows: {len(full):,} | base rate: {full['label'].mean()*100:.2f}%")

    X = full[feat_cols].values
    y = full["label"].values
    dates = np.array([ts.date() for ts in full.index])

    cv = WalkForwardCV(n_splits=5, test_days=60, min_train_days=180, embargo_days=1, expanding=True)
    all_rows = []
    for i, (tr, te) in enumerate(cv.split(X, dates=dates)):
        sc = StandardScaler().fit(X[tr])
        Xtr = np.nan_to_num(sc.transform(X[tr]), nan=0.0, posinf=0.0, neginf=0.0)
        Xte = np.nan_to_num(sc.transform(X[te]), nan=0.0, posinf=0.0, neginf=0.0)
        m = LogisticRegression(penalty="l1", solver="saga", C=0.01, max_iter=500)
        m.fit(Xtr, y[tr])
        proba = m.predict_proba(Xte)[:, 1]
        d = full.iloc[te][["label", "exit_ret", "vol_q", "ticker"]].copy()
        d["score"] = proba
        d["fold"] = i + 1
        all_rows.append(d)
    pooled = pd.concat(all_rows)

    # Select top-K% by score overall
    k = max(1, int(len(pooled) * top_k_frac))
    threshold = pooled["score"].nlargest(k).iloc[-1]
    trades = pooled[pooled["score"] >= threshold].copy()

    # Apply round-trip cost
    cost = COST_BPS / 10000.0
    trades["pnl"] = trades["exit_ret"] - cost

    # Summary
    n = len(trades)
    hit_rate = trades["label"].mean()
    gross_avg = trades["exit_ret"].mean()
    net_avg = trades["pnl"].mean()
    total_pnl = trades["pnl"].sum()
    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]
    win_rate = len(wins) / n
    avg_win = wins["pnl"].mean() if len(wins) else 0.0
    avg_loss = losses["pnl"].mean() if len(losses) else 0.0
    # Sharpe on per-trade returns (annualized assuming ~252 trading days, trades spread over test window)
    test_days = (trades.index.max() - trades.index.min()).days
    trades_per_year = n / max(test_days, 1) * 365
    sharpe = (trades["pnl"].mean() / trades["pnl"].std()) * np.sqrt(trades_per_year) if trades["pnl"].std() > 0 else np.nan

    print(f"\n--- Overall (top-{top_k_frac*100:.0f}% by score, all vol regimes) ---")
    print(f"Trades:            {n:,} over {test_days} calendar days "
          f"({trades_per_year:.0f}/yr extrapolated)")
    print(f"Hit rate (barrier): {hit_rate*100:.2f}%")
    print(f"Avg gross / trade:  {gross_avg*10000:+.1f} bps")
    print(f"Avg NET / trade:    {net_avg*10000:+.1f} bps   (after {COST_BPS} bps cost)")
    print(f"Total NET PnL:      {total_pnl*100:+.2f}%  (cumulative, 1 unit per trade)")
    print(f"Win rate:           {win_rate*100:.2f}%")
    print(f"Avg win:            {avg_win*10000:+.1f} bps")
    print(f"Avg loss:           {avg_loss*10000:+.1f} bps")
    print(f"Sharpe (annualized, per-trade basis): {sharpe:.2f}")

    print(f"\n--- By vol quartile (top-{top_k_frac*100:.0f}% selected globally) ---")
    for q in ["Q1_low", "Q2", "Q3", "Q4_high"]:
        sub = trades[trades["vol_q"] == q]
        if len(sub) == 0:
            print(f"{q}: (no trades)")
            continue
        print(f"{q}: n={len(sub):>5,}  hit={sub['label'].mean()*100:5.2f}%  "
              f"avg_net={sub['pnl'].mean()*10000:+6.1f} bps  "
              f"total_net={sub['pnl'].sum()*100:+6.2f}%")

    print(f"\n--- By year (top-{top_k_frac*100:.0f}% globally) ---")
    trades["year"] = trades.index.year
    for y_ in sorted(trades["year"].unique()):
        sub = trades[trades["year"] == y_]
        print(f"{y_}: n={len(sub):>5,}  hit={sub['label'].mean()*100:5.2f}%  "
              f"avg_net={sub['pnl'].mean()*10000:+6.1f} bps  "
              f"total_net={sub['pnl'].sum()*100:+6.2f}%")

    # Q4-only variant (restrict entries to high-vol regime)
    q4 = pooled[pooled["vol_q"] == "Q4_high"].copy()
    k4 = max(1, int(len(q4) * top_k_frac))
    th4 = q4["score"].nlargest(k4).iloc[-1]
    q4_trades = q4[q4["score"] >= th4].copy()
    q4_trades["pnl"] = q4_trades["exit_ret"] - cost
    print(f"\n--- Q4-only variant (top-{top_k_frac*100:.0f}% within high-vol regime) ---")
    print(f"n={len(q4_trades):,}  hit={q4_trades['label'].mean()*100:.2f}%  "
          f"avg_net={q4_trades['pnl'].mean()*10000:+.1f} bps  "
          f"total_net={q4_trades['pnl'].sum()*100:+.2f}%")


if __name__ == "__main__":
    for x in [0.008, 0.012]:
        run_for_x(x, top_k_frac=0.05)
