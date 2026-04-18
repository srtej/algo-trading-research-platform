"""EDA: how often does an S&P 500 stock move +X% within H bars during RTH?

Upper-only barrier, time-out exit. No modeling, just base rates across regimes.
"""
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path("data/raw/prices/intraday")
UNIVERSE = ["AAPL", "MSFT", "GOOGL", "JPM", "BAC", "GS", "XOM", "CVX", "JNJ", "UNH"]
X_LEVELS = [0.008, 0.012, 0.015]  # 0.8%, 1.2%, 1.5% barriers
H = 24               # 24 bars = 2 hours of 5-min data
RTH_START = "14:30"  # UTC
RTH_END   = "21:00"  # UTC


def load_ticker(ticker: str) -> pd.DataFrame:
    files = sorted((RAW_DIR / ticker).glob("*.parquet"))
    if not files:
        return pd.DataFrame()
    dfs = [pd.read_parquet(f) for f in files]
    df = pd.concat(dfs, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    df = df.set_index("timestamp")
    # filter to RTH only
    df = df.between_time(RTH_START, RTH_END)
    return df


def compute_labels(df: pd.DataFrame, x_levels: list[float]) -> pd.DataFrame:
    """For each bar t and each X, label=1 if max(high[t+1..t+H]) >= close[t]*(1+X).
    Only emit labels where the full H-bar window stays within the same session (date).
    """
    df = df.copy()
    df["date"] = df.index.date
    fwd_high = df["high"].shift(-1).rolling(H, min_periods=H).max().shift(-(H - 1))
    same_day = df["date"].values == np.roll(df["date"].values, -H)
    same_day[-H:] = False
    df["fwd_high"] = fwd_high
    df = df[same_day].dropna(subset=["fwd_high"])
    for x in x_levels:
        df[f"label_{x}"] = (df["fwd_high"] >= df["close"] * (1 + x)).astype(int)
    return df


def summarize(all_labels: pd.DataFrame, x_levels: list[float]) -> None:
    for x in x_levels:
        col = f"label_{x}"
        print(f"\n==================== Barrier: +{x*100:.2f}% within {H} bars ({H*5} min), RTH ====================")
        print(f"Total entry bars: {len(all_labels):,}")
        print(f"Overall hit rate: {all_labels[col].mean()*100:.2f}%   | total hits: {all_labels[col].sum():,}")

        print("--- By year ---")
        by_year = all_labels.groupby(all_labels.index.year)[col].agg(["mean", "sum", "count"])
        by_year["mean"] = (by_year["mean"] * 100).round(2)
        print(by_year.rename(columns={"mean": "hit_rate_%"}))

        print("--- By ticker ---")
        by_tkr = all_labels.groupby("ticker")[col].agg(["mean", "sum", "count"])
        by_tkr["mean"] = (by_tkr["mean"] * 100).round(2)
        print(by_tkr.sort_values("mean", ascending=False).rename(columns={"mean": "hit_rate_%"}))

        print("--- By time-of-day bucket (UTC) ---")
        buckets = pd.cut(all_labels.index.hour + all_labels.index.minute / 60,
                         bins=[14.5, 16, 18, 20, 21], labels=["open_14:30-16", "mid_16-18", "late_18-20", "close_20-21"],
                         include_lowest=True)
        by_tod = all_labels.groupby(buckets, observed=True)[col].agg(["mean", "sum", "count"])
        by_tod["mean"] = (by_tod["mean"] * 100).round(2)
        print(by_tod.rename(columns={"mean": "hit_rate_%"}))

        print("--- By trailing realized-vol quartile (20-bar ret std at entry) ---")
        by_vol = all_labels.groupby("vol_q", observed=True)[col].agg(["mean", "sum", "count"])
        by_vol["mean"] = (by_vol["mean"] * 100).round(2)
        print(by_vol.rename(columns={"mean": "hit_rate_%"}))


def main():
    all_parts = []
    for t in UNIVERSE:
        df = load_ticker(t)
        if df.empty:
            print(f"skip {t} (no data)")
            continue
        ret = df["close"].pct_change()
        df["vol20"] = ret.rolling(20).std()
        lab = compute_labels(df, X_LEVELS)
        lab["ticker"] = t
        keep = ["ticker", "vol20"] + [f"label_{x}" for x in X_LEVELS]
        all_parts.append(lab[keep])
        rates = ", ".join(f"{x*100:.1f}%={lab[f'label_{x}'].mean()*100:.2f}%" for x in X_LEVELS)
        print(f"{t}: {len(lab):,} labels | hit rates: {rates}")

    out = pd.concat(all_parts)
    out["vol_q"] = pd.qcut(out["vol20"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    summarize(out, X_LEVELS)


if __name__ == "__main__":
    main()
