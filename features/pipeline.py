"""
Feature generation pipeline. Orchestrates loading, indicator computation, and saving.

Reads from data/raw/ (never writes). Writes features to data/processed/features/.
"""

import os
import warnings

import pandas as pd

from features.config import merge_config, validate_config
from features.loader import load_ticker_range, FEATURES_DIR, TARGETS_DIR
from features import indicators as ind
from features import targets as tgt

# All target specs computed and saved on every build — never rebuild just to
# change the prediction horizon.
ALL_TARGETS = ["fwd_ret_3", "fwd_ret_6", "fwd_ret_12", "fwd_ret_24", "fwd_dir_6", "fwd_dir_12"]


def _compute_indicators(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Compute all configured indicators and join them to the input DataFrame."""
    result = df.copy()
    cfg = config["indicators"]

    # SMA
    for w in cfg.get("sma", {}).get("windows", []):
        result[f"sma_{w}"] = ind.compute_sma(df["close"], w)

    # EMA
    for w in cfg.get("ema", {}).get("windows", []):
        result[f"ema_{w}"] = ind.compute_ema(df["close"], w)

    # MA deviation
    ma_dev = cfg.get("ma_deviation", {})
    for w in ma_dev.get("windows", []):
        for ma_type in ma_dev.get("types", []):
            if ma_type == "sma":
                result[f"ma_dev_sma_{w}"] = ind.compute_ma_deviation_sma(df["close"], w)
            elif ma_type == "ema":
                result[f"ma_dev_ema_{w}"] = ind.compute_ma_deviation_ema(df["close"], w)

    # MA crossovers
    for entry in cfg.get("ma_crossover", []):
        f, s = entry["fast"], entry["slow"]
        result[f"ma_cross_{f}_{s}"] = ind.compute_ma_crossover(df["close"], f, s)

    # RSI
    for w in cfg.get("rsi", {}).get("windows", []):
        result[f"rsi_{w}"] = ind.compute_rsi(df["close"], w)

    # Stochastic
    for entry in cfg.get("stochastic", []):
        stoch_df = ind.compute_stochastic(
            df["high"], df["low"], df["close"],
            entry["k_window"], entry["d_window"],
        )
        result = pd.concat([result, stoch_df], axis=1)

    # Williams %R
    for w in cfg.get("williams_r", {}).get("windows", []):
        result[f"williams_r_{w}"] = ind.compute_williams_r(
            df["high"], df["low"], df["close"], w,
        )

    # MACD
    for entry in cfg.get("macd", []):
        macd_df = ind.compute_macd(df["close"], entry["fast"], entry["slow"], entry["signal"])
        result = pd.concat([result, macd_df], axis=1)

    # Bollinger Bands
    for entry in cfg.get("bollinger", []):
        bb_df = ind.compute_bollinger(df["close"], entry["window"], entry["num_std"])
        result = pd.concat([result, bb_df], axis=1)

    # ATR
    for w in cfg.get("atr", {}).get("windows", []):
        result[f"atr_{w}"] = ind.compute_atr(df["high"], df["low"], df["close"], w)

    # ATR ratio
    for w in cfg.get("atr_ratio", {}).get("windows", []):
        result[f"atr_ratio_{w}"] = ind.compute_atr_ratio(df["high"], df["low"], df["close"], w)

    # VWAP deviation
    if cfg.get("vwap_deviation"):
        result["vwap_dev"] = ind.compute_vwap_deviation(df)

    # Volume ratio
    for w in cfg.get("volume_ratio", {}).get("windows", []):
        result[f"vol_ratio_{w}"] = ind.compute_volume_ratio(df["volume"], w)

    # Volume momentum
    for w in cfg.get("volume_momentum", {}).get("windows", []):
        result[f"vol_mom_{w}"] = ind.compute_volume_momentum(df["volume"], w)

    # Returns
    for w in cfg.get("returns", {}).get("windows", []):
        result[f"ret_{w}"] = ind.compute_returns(df["close"], w)

    # Rolling volatility
    for w in cfg.get("rolling_volatility", {}).get("windows", []):
        result[f"rvol_{w}"] = ind.compute_rolling_volatility(df["close"], w)

    # Rolling skew
    for w in cfg.get("rolling_skew", {}).get("windows", []):
        result[f"rskew_{w}"] = ind.compute_rolling_skew(df["close"], w)

    # Rolling kurtosis
    for w in cfg.get("rolling_kurtosis", {}).get("windows", []):
        result[f"rkurt_{w}"] = ind.compute_rolling_kurtosis(df["close"], w)

    # Price acceleration
    for w in cfg.get("price_acceleration", {}).get("windows", []):
        result[f"price_accel_{w}"] = ind.compute_price_acceleration(df["close"], w)

    # Bar metrics
    if cfg.get("bar_metrics"):
        bar_df = ind.compute_bar_metrics(df)
        result = pd.concat([result, bar_df], axis=1)

    # Channel
    for w in cfg.get("channel", {}).get("windows", []):
        ch_df = ind.compute_channel(df["high"], df["low"], df["close"], w)
        result = pd.concat([result, ch_df], axis=1)

    # OBV slope
    for w in cfg.get("obv_slope", {}).get("windows", []):
        result[f"obv_slope_{w}"] = ind.compute_obv_slope(df, w)

    # Gap
    if cfg.get("gap"):
        result["gap"] = ind.compute_gap(df)

    # Consecutive bars
    if cfg.get("consecutive_bars"):
        consec_df = ind.compute_consecutive_bars(df["close"])
        result = pd.concat([result, consec_df], axis=1)

    # Opening range (now supports list of configs)
    or_cfg = cfg.get("opening_range")
    if or_cfg:
        if isinstance(or_cfg, list):
            for entry in or_cfg:
                or_df = ind.compute_opening_range(df, entry["minutes"])
                result = pd.concat([result, or_df], axis=1)
        elif isinstance(or_cfg, dict):
            or_df = ind.compute_opening_range(df, or_cfg["minutes"])
            result = pd.concat([result, or_df], axis=1)

    # Intraday momentum (now supports list of bar counts)
    im_cfg = cfg.get("intraday_momentum")
    if im_cfg:
        bars_list = im_cfg.get("first_hour_bars", [])
        if isinstance(bars_list, int):
            bars_list = [bars_list]
        for n in bars_list:
            result[f"intraday_mom_{n}"] = ind.compute_intraday_momentum(df, n)

    # Time features
    if cfg.get("time_features"):
        time_df = ind.compute_time_features(df)
        result = pd.concat([result, time_df], axis=1)

    # Cumulative intraday return
    if cfg.get("cumulative_return"):
        result["cum_ret"] = ind.compute_cumulative_return(df)

    return result


def _compute_target(df: pd.DataFrame, target: str) -> pd.Series:
    """Parse a target spec string and compute it.

    Supported formats:
        'fwd_ret_N'  — forward return over N bars
        'fwd_dir_N'  — forward direction (binary) over N bars
    """
    parts = target.split("_")
    if len(parts) == 3 and parts[0] == "fwd" and parts[1] == "ret":
        bars = int(parts[2])
        return tgt.forward_return(df["close"], bars)
    elif len(parts) == 3 and parts[0] == "fwd" and parts[1] == "dir":
        bars = int(parts[2])
        return tgt.forward_direction(df["close"], bars)
    else:
        raise ValueError(
            f"Unknown target '{target}'. Use 'fwd_ret_N' or 'fwd_dir_N'."
        )


def _save_features(df: pd.DataFrame, ticker: str) -> int:
    """Save feature-only DataFrame (no target_* columns) per date. Returns file count."""
    df = df.copy()
    target_cols = [c for c in df.columns if c.startswith("target_")]
    df = df.drop(columns=target_cols)
    df["_date"] = df["timestamp"].dt.date
    count = 0
    for date, group in df.groupby("_date"):
        date_str = str(date)
        ticker_dir = os.path.join(FEATURES_DIR, ticker)
        os.makedirs(ticker_dir, exist_ok=True)
        path = os.path.join(ticker_dir, f"{date_str}.parquet")
        group.drop(columns=["_date"]).to_parquet(path, index=False)
        count += 1
    return count


def _save_targets(df: pd.DataFrame, ticker: str) -> int:
    """Save target columns separately to data/processed/targets/. Returns file count."""
    target_cols = [c for c in df.columns if c.startswith("target_")]
    if not target_cols:
        return 0
    df = df[["timestamp", "ticker"] + target_cols].copy()
    df["_date"] = df["timestamp"].dt.date
    count = 0
    for date, group in df.groupby("_date"):
        date_str = str(date)
        ticker_dir = os.path.join(TARGETS_DIR, ticker)
        os.makedirs(ticker_dir, exist_ok=True)
        path = os.path.join(ticker_dir, f"{date_str}.parquet")
        group.drop(columns=["_date"]).to_parquet(path, index=False)
        count += 1
    return count


def build_features(
    tickers: list[str],
    start: str,
    end: str,
    config: dict | None = None,
    target: str | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """Build feature matrix for a list of tickers over a date range.

    Args:
        tickers: List of ticker symbols. Caller is responsible for using
                 point-in-time S&P 500 membership to avoid survivorship bias.
        start: Start date (YYYY-MM-DD).
        end: End date (YYYY-MM-DD).
        config: Override default indicator config (merged with defaults).
        target: Optional target variable spec (e.g. 'fwd_ret_1', 'fwd_dir_6').
        save: If True, write per-ticker-per-date parquets to data/processed/features/.

    Returns:
        Combined DataFrame with all features (and optional target column).
    """
    cfg = merge_config(config)
    validate_config(cfg)

    all_frames = []

    for i, ticker in enumerate(tickers):
        print(f"  [{i + 1}/{len(tickers)}] Computing features for {ticker}...")

        raw = load_ticker_range(
            ticker, start, end,
            session_start=cfg["session_start"],
            session_end=cfg["session_end"],
        )

        if raw.empty:
            warnings.warn(f"No data for {ticker}, skipping")
            continue

        featured = _compute_indicators(raw, cfg)
        featured["ticker"] = ticker

        # Always compute all standard targets — stored separately so changing
        # prediction horizon never requires rebuilding feature parquets.
        for t in ALL_TARGETS:
            try:
                featured[f"target_{t}"] = _compute_target(featured, t)
            except ValueError:
                pass

        # Drop NaN rows from indicator warmup (don't fill — that's making up data)
        feature_cols = [c for c in featured.columns if c not in
                        ["timestamp", "ticker", "open", "high", "low", "close",
                         "volume", "vwap", "trade_count"]
                        and not c.startswith("target_")]
        pre_drop = len(featured)
        featured = featured.dropna(subset=feature_cols)
        dropped = pre_drop - len(featured)
        if dropped > 0:
            print(f"    Dropped {dropped} warmup rows ({dropped}/{pre_drop})")

        if save:
            n_files = _save_features(featured, ticker)
            _save_targets(featured, ticker)
            print(f"    Saved {n_files} daily feature files")

        all_frames.append(featured)

    if not all_frames:
        warnings.warn("No features generated for any ticker")
        return pd.DataFrame()

    result = pd.concat(all_frames, ignore_index=True)
    result = result.sort_values(["timestamp", "ticker"]).reset_index(drop=True)

    print(f"\nFeature matrix: {len(result)} rows × {len(result.columns)} columns")
    print(f"Tickers: {result['ticker'].nunique()}, "
          f"Date range: {result['timestamp'].dt.date.min()} to {result['timestamp'].dt.date.max()}")

    return result
