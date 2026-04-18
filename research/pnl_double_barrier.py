"""Double-barrier strategy with two models.

Model A: P(high crosses +X% within H bars) — bullish touch
Model B: P(close at t+H < close at t)       — directional down

Combined score = A × (1 − B). Take top-K%. Execute with stop-loss at −X%:
  - if +X% hit first: exit at +X%
  - elif −X% hit first: exit at −X%
  - else: exit at close[t+H]
Apply round-trip cost.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import warnings, sys
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from models.walk_forward import WalkForwardCV

RAW_DIR = Path("data/raw/prices/intraday")
FEAT_DIR = Path("data/processed/features")
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "JPM", "BAC", "GS", "XOM", "CVX", "JNJ", "UNH"]
H = 24
COST_BPS = 5
NON_FEATURE_COLS = {"timestamp", "open", "high", "low", "close", "volume", "vwap",
                    "trade_count", "ticker"}


def build_targets(ticker: str, x: float) -> pd.DataFrame:
    files = sorted((RAW_DIR / ticker).glob("*.parquet"))
    px = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    px = px.sort_values("timestamp").set_index("timestamp").between_time("14:30", "21:00")
    high, low, close = px["high"].values, px["low"].values, px["close"].values
    dates = np.array(pd.Series(px.index.date).values)
    n = len(px)

    label_up = np.zeros(n, np.int8)       # upper barrier hit
    label_dn = np.zeros(n, np.int8)       # close at t+H below close at t (directional)
    exit_triple = np.full(n, np.nan)      # triple-barrier exit (+x, -x, or time-out)
    exit_hold   = np.full(n, np.nan)      # always-hold-to-t+H exit (no barriers)
    exit_upcap  = np.full(n, np.nan)      # upper-barrier exit only (no stop-loss)
    valid = np.zeros(n, bool)

    for t in range(n - H):
        if dates[t] != dates[t + H]:
            continue
        valid[t] = True
        entry = close[t]
        up = entry * (1 + x)
        dn = entry * (1 - x)
        window_high = high[t + 1: t + H + 1]
        window_low = low[t + 1: t + H + 1]
        timeout_ret = close[t + H] / entry - 1.0

        hit_up_pos = np.where(window_high >= up)[0]
        hit_dn_pos = np.where(window_low <= dn)[0]
        first_up = hit_up_pos[0] if len(hit_up_pos) else np.inf
        first_dn = hit_dn_pos[0] if len(hit_dn_pos) else np.inf

        # triple-barrier
        if first_up < first_dn:
            exit_triple[t] = x
            label_up[t] = 1
        elif first_dn < first_up:
            exit_triple[t] = -x
        else:
            exit_triple[t] = timeout_ret
            label_up[t] = int(window_high.max() >= up)

        # always hold to t+H
        exit_hold[t] = timeout_ret
        # upper-cap only (no stop): exit at +x if hit, else time-out
        exit_upcap[t] = x if first_up != np.inf else timeout_ret

        label_dn[t] = int(close[t + H] < entry)

    out = pd.DataFrame({"label_up": label_up, "label_dn": label_dn,
                        "exit_triple": exit_triple,
                        "exit_hold": exit_hold,
                        "exit_upcap": exit_upcap}, index=px.index)
    out["vol20"] = px["close"].pct_change().rolling(20).std().values
    return out[valid]


def load_features(ticker: str) -> pd.DataFrame:
    files = sorted((FEAT_DIR / ticker).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return df.sort_values("timestamp").set_index("timestamp")


def run(x: float, top_k_frac: float = 0.05):
    print(f"\n{'='*70}\nDouble-barrier PnL  X=±{x*100:.2f}%  top-{top_k_frac*100:.0f}%  "
          f"cost={COST_BPS}bps\n{'='*70}")
    parts = []
    for t in UNIVERSE:
        f = load_features(t)
        lab = build_targets(t, x)
        df = f.join(lab, how="inner")
        df["ticker"] = t
        parts.append(df)
    full = pd.concat(parts).sort_index()
    exit_cols = ["exit_triple", "exit_hold", "exit_upcap"]
    feat_cols = [c for c in full.columns if c not in NON_FEATURE_COLS
                 and c not in {"label_up", "label_dn", "vol20"} | set(exit_cols)]
    full = full.dropna(subset=feat_cols + ["label_up", "label_dn", "vol20"] + exit_cols)
    full["vol_q"] = pd.qcut(full["vol20"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    print(f"Rows: {len(full):,}  base up-touch: {full['label_up'].mean()*100:.2f}%  "
          f"base down-close: {full['label_dn'].mean()*100:.2f}%")

    X = full[feat_cols].values
    y_up = full["label_up"].values
    y_dn = full["label_dn"].values
    dates = np.array([ts.date() for ts in full.index])

    cv = WalkForwardCV(n_splits=5, test_days=60, min_train_days=180,
                       embargo_days=1, expanding=True)
    rows = []
    for i, (tr, te) in enumerate(cv.split(X, dates=dates)):
        sc = StandardScaler().fit(X[tr])
        Xtr = np.nan_to_num(sc.transform(X[tr]), nan=0.0, posinf=0.0, neginf=0.0)
        Xte = np.nan_to_num(sc.transform(X[te]), nan=0.0, posinf=0.0, neginf=0.0)
        m_up = LogisticRegression(penalty="l1", solver="saga", C=0.01, max_iter=500).fit(Xtr, y_up[tr])
        m_dn = LogisticRegression(penalty="l1", solver="saga", C=0.01, max_iter=500).fit(Xtr, y_dn[tr])
        p_up = m_up.predict_proba(Xte)[:, 1]
        p_dn = m_dn.predict_proba(Xte)[:, 1]
        d = full.iloc[te][["label_up", "label_dn", "exit_triple", "exit_hold", "exit_upcap",
                            "vol_q", "ticker"]].copy()
        d["p_up"], d["p_dn"] = p_up, p_dn
        d["score"] = p_up * (1 - p_dn)
        rows.append(d)
        print(f"Fold {i+1}: train={len(tr):,} test={len(te):,} "
              f"nz_up={(m_up.coef_!=0).sum()} nz_dn={(m_dn.coef_!=0).sum()}")
    pooled = pd.concat(rows)

    def report(name, trades):
        n = len(trades)
        if n == 0:
            print(f"{name}: no trades"); return
        print(f"\n--- {name}  (n={n:,}) ---")
        for mode in ["exit_triple", "exit_hold", "exit_upcap"]:
            gross = trades[mode]
            net = gross - COST_BPS / 10000
            win_rate = (net > 0).mean() * 100
            sharpe_pertrade = (net.mean() / net.std()) if net.std() > 0 else np.nan
            print(f"  {mode:12s}: gross={gross.mean()*10000:+6.1f} bps  "
                  f"net={net.mean()*10000:+6.1f} bps  total_net={net.sum()*100:+7.2f}%  "
                  f"win={win_rate:5.2f}%  trade_Sharpe={sharpe_pertrade:+.3f}")

    # Variant 1: baseline top-5% by p_up only (for comparison)
    k = max(1, int(len(pooled) * top_k_frac))
    thr = pooled["p_up"].nlargest(k).iloc[-1]
    report("p_up only (top-5%)", pooled[pooled["p_up"] >= thr])

    # Variant 2: combined score p_up * (1 - p_dn)
    thr = pooled["score"].nlargest(k).iloc[-1]
    combo = pooled[pooled["score"] >= thr]
    report("p_up × (1 − p_dn)  top-5%", combo)

    # Variant 3: intersection — top quintile of p_up AND bottom quintile of p_dn
    up_q = pooled["p_up"].quantile(0.80)
    dn_q = pooled["p_dn"].quantile(0.20)
    inter = pooled[(pooled["p_up"] >= up_q) & (pooled["p_dn"] <= dn_q)]
    report(f"p_up≥80th & p_dn≤20th (intersection)", inter)



if __name__ == "__main__":
    for x in [0.008, 0.012]:
        run(x, top_k_frac=0.05)
