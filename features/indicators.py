"""
Technical indicator computations. Pure functions — no I/O, no side effects.

All functions take a DataFrame with standard OHLCV columns and return Series or
DataFrames of indicator values. Only past/current data is used (no lookahead).

Windows are in bars (1 bar = 5 minutes).
"""

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Moving averages
# ---------------------------------------------------------------------------

def compute_sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window).mean()


def compute_ema(close: pd.Series, window: int) -> pd.Series:
    return close.ewm(span=window, adjust=False).mean()


# ---------------------------------------------------------------------------
# MA deviation: how far price is from its moving average
# ---------------------------------------------------------------------------

def compute_ma_deviation_sma(close: pd.Series, window: int) -> pd.Series:
    sma = close.rolling(window).mean()
    return (close / sma - 1)


def compute_ma_deviation_ema(close: pd.Series, window: int) -> pd.Series:
    ema = close.ewm(span=window, adjust=False).mean()
    return (close / ema - 1)


# ---------------------------------------------------------------------------
# MA crossover: fast MA / slow MA - 1 (positive = fast above slow)
# ---------------------------------------------------------------------------

def compute_ma_crossover(close: pd.Series, fast: int, slow: int) -> pd.Series:
    fast_ema = close.ewm(span=fast, adjust=False).mean()
    slow_ema = close.ewm(span=slow, adjust=False).mean()
    return (fast_ema / slow_ema - 1)


# ---------------------------------------------------------------------------
# RSI (Wilder's smoothing)
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


# ---------------------------------------------------------------------------
# Stochastic oscillator
# ---------------------------------------------------------------------------

def compute_stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series,
    k_window: int, d_window: int,
) -> pd.DataFrame:
    lowest_low = low.rolling(k_window).min()
    highest_high = high.rolling(k_window).max()
    pct_k = 100 * (close - lowest_low) / (highest_high - lowest_low)
    pct_d = pct_k.rolling(d_window).mean()
    suffix = f"{k_window}_{d_window}"
    return pd.DataFrame({
        f"stoch_k_{suffix}": pct_k,
        f"stoch_d_{suffix}": pct_d,
    })


# ---------------------------------------------------------------------------
# Williams %R
# ---------------------------------------------------------------------------

def compute_williams_r(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int,
) -> pd.Series:
    highest_high = high.rolling(window).max()
    lowest_low = low.rolling(window).min()
    return -100 * (highest_high - close) / (highest_high - lowest_low)


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

def compute_macd(
    close: pd.Series, fast: int, slow: int, signal: int,
) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    suffix = f"{fast}_{slow}_{signal}"
    return pd.DataFrame({
        f"macd_{suffix}": macd_line,
        f"macd_signal_{suffix}": signal_line,
        f"macd_hist_{suffix}": histogram,
    })


# ---------------------------------------------------------------------------
# Bollinger Bands
# ---------------------------------------------------------------------------

def compute_bollinger(
    close: pd.Series, window: int, num_std: float,
) -> pd.DataFrame:
    sma = close.rolling(window).mean()
    std = close.rolling(window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    pct_b = (close - lower) / (upper - lower)
    suffix = f"{window}_{num_std}"
    return pd.DataFrame({
        f"bb_upper_{suffix}": upper,
        f"bb_lower_{suffix}": lower,
        f"bb_pctb_{suffix}": pct_b,
    })


# ---------------------------------------------------------------------------
# ATR (Average True Range)
# ---------------------------------------------------------------------------

def compute_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int,
) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def compute_atr_ratio(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int,
) -> pd.Series:
    """ATR normalized by price level (ATR / close)."""
    atr = compute_atr(high, low, close, window)
    return atr / close


# ---------------------------------------------------------------------------
# VWAP deviation (resets daily)
# ---------------------------------------------------------------------------

def compute_vwap_deviation(df: pd.DataFrame) -> pd.Series:
    """(close - cumulative VWAP) / cumulative VWAP, reset each trading day."""
    df = df.copy()
    df["_date"] = df["timestamp"].dt.date
    df["_cum_vol"] = df.groupby("_date")["volume"].cumsum()
    # Compute cumulative volume-weighted price per day without groupby.apply
    df["_vol_price"] = df["close"] * df["volume"]
    df["_cum_vol_price"] = df.groupby("_date")["_vol_price"].cumsum()
    cum_vwap = df["_cum_vol_price"] / df["_cum_vol"]
    return ((df["close"] - cum_vwap) / cum_vwap).rename("vwap_dev")


# ---------------------------------------------------------------------------
# Volume ratio and momentum
# ---------------------------------------------------------------------------

def compute_volume_ratio(volume: pd.Series, window: int) -> pd.Series:
    avg = volume.rolling(window).mean()
    return volume / avg


def compute_volume_momentum(volume: pd.Series, window: int) -> pd.Series:
    """Percentage change in volume over N bars."""
    return volume.pct_change(window)


# ---------------------------------------------------------------------------
# Returns over lookback
# ---------------------------------------------------------------------------

def compute_returns(close: pd.Series, window: int) -> pd.Series:
    return close.pct_change(window)


# ---------------------------------------------------------------------------
# Rolling volatility, skew, kurtosis of returns
# ---------------------------------------------------------------------------

def compute_rolling_volatility(close: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation of 1-bar returns."""
    returns = close.pct_change()
    return returns.rolling(window).std()


def compute_rolling_skew(close: pd.Series, window: int) -> pd.Series:
    returns = close.pct_change()
    return returns.rolling(window).skew()


def compute_rolling_kurtosis(close: pd.Series, window: int) -> pd.Series:
    returns = close.pct_change()
    return returns.rolling(window).kurt()


# ---------------------------------------------------------------------------
# Price acceleration (second derivative: change in returns)
# ---------------------------------------------------------------------------

def compute_price_acceleration(close: pd.Series, window: int) -> pd.Series:
    """Rate of change of returns (2nd derivative of price)."""
    ret = close.pct_change(window)
    return ret.diff()


# ---------------------------------------------------------------------------
# Bar-level metrics
# ---------------------------------------------------------------------------

def compute_bar_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Per-bar features: range and close position within the bar."""
    bar_range = (df["high"] - df["low"]) / df["close"]
    # Where in the bar's range did we close? 0 = at low, 1 = at high
    bar_position = (df["close"] - df["low"]) / (df["high"] - df["low"])
    return pd.DataFrame({
        "bar_range": bar_range,
        "bar_position": bar_position,
    })


# ---------------------------------------------------------------------------
# High/low channel position
# ---------------------------------------------------------------------------

def compute_channel(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int,
) -> pd.DataFrame:
    """Where is close relative to the rolling high/low channel?"""
    rolling_high = high.rolling(window).max()
    rolling_low = low.rolling(window).min()
    channel_pos = (close - rolling_low) / (rolling_high - rolling_low)
    channel_width = (rolling_high - rolling_low) / close
    return pd.DataFrame({
        f"channel_pos_{window}": channel_pos,
        f"channel_width_{window}": channel_width,
    })


# ---------------------------------------------------------------------------
# OBV (on-balance volume) slope
# ---------------------------------------------------------------------------

def compute_obv_slope(df: pd.DataFrame, window: int) -> pd.Series:
    """Slope of OBV over a rolling window (linear regression slope)."""
    direction = np.sign(df["close"].diff()).fillna(0)
    obv = (direction * df["volume"]).cumsum()
    # Rolling slope via: slope = (N*sum(x*y) - sum(x)*sum(y)) / (N*sum(x^2) - sum(x)^2)
    # Simplified: use rolling covariance with a linear index
    x = pd.Series(range(len(obv)), index=obv.index, dtype=float)

    def _rolling_slope(s, w):
        x_roll = x.rolling(w)
        s_roll = s.rolling(w)
        cov = s.rolling(w).cov(x)
        var = x.rolling(w).var()
        return cov / var

    return _rolling_slope(obv, window)


# ---------------------------------------------------------------------------
# Gap from previous session close
# ---------------------------------------------------------------------------

def compute_gap(df: pd.DataFrame) -> pd.Series:
    """Gap: (session open - previous session close) / previous session close."""
    df = df.copy()
    df["_date"] = df["timestamp"].dt.date
    result = pd.Series(np.nan, index=df.index)

    dates = df["_date"].unique()
    prev_close = None
    for date in sorted(dates):
        mask = df["_date"] == date
        day_data = df[mask]
        session_open = day_data.iloc[0]["open"]
        if prev_close is not None and prev_close != 0:
            result.loc[mask] = (session_open - prev_close) / prev_close
        prev_close = day_data.iloc[-1]["close"]

    return result


# ---------------------------------------------------------------------------
# Consecutive up/down bars
# ---------------------------------------------------------------------------

def compute_consecutive_bars(close: pd.Series) -> pd.DataFrame:
    """Count of consecutive up and down bars ending at current bar."""
    diff = close.diff()
    up = (diff > 0).astype(int)
    down = (diff < 0).astype(int)

    consec_up = pd.Series(0, index=close.index)
    consec_down = pd.Series(0, index=close.index)

    for i in range(1, len(close)):
        if up.iloc[i]:
            consec_up.iloc[i] = consec_up.iloc[i - 1] + 1
        if down.iloc[i]:
            consec_down.iloc[i] = consec_down.iloc[i - 1] + 1

    return pd.DataFrame({
        "consec_up": consec_up,
        "consec_down": consec_down,
    })


# ---------------------------------------------------------------------------
# Opening range breakout
# ---------------------------------------------------------------------------

def compute_opening_range(df: pd.DataFrame, minutes: int = 30) -> pd.DataFrame:
    """Opening range metrics. Computes per-day, then merges back."""
    bars = minutes // 5
    df = df.copy()
    df["_date"] = df["timestamp"].dt.date
    suffix = f"_{minutes}m"

    or_stats = []
    for date, group in df.groupby("_date"):
        first_bars = group.head(bars)
        or_high = first_bars["high"].max()
        or_low = first_bars["low"].min()
        or_stats.append({"_date": date, "_or_high": or_high, "_or_low": or_low})

    or_df = pd.DataFrame(or_stats)
    merged = df.merge(or_df, on="_date", how="left")

    or_width_pct = (merged["_or_high"] - merged["_or_low"]) / merged["_or_low"]
    breakout_up = (merged["close"] > merged["_or_high"]).astype(int)
    breakout_down = (merged["close"] < merged["_or_low"]).astype(int)
    or_position = (merged["close"] - merged["_or_low"]) / (merged["_or_high"] - merged["_or_low"])

    return pd.DataFrame({
        f"or_width_pct{suffix}": or_width_pct.values,
        f"or_breakout_up{suffix}": breakout_up.values,
        f"or_breakout_down{suffix}": breakout_down.values,
        f"or_position{suffix}": or_position.values,
    }, index=df.index)


# ---------------------------------------------------------------------------
# Intraday momentum (first-N-bars return as feature for rest-of-day)
# ---------------------------------------------------------------------------

def compute_intraday_momentum(df: pd.DataFrame, first_n_bars: int) -> pd.Series:
    """Return from session open to bar N, broadcast to all bars of the day."""
    df = df.copy()
    df["_date"] = df["timestamp"].dt.date

    momentum = []
    for date, group in df.groupby("_date"):
        idx = min(first_n_bars - 1, len(group) - 1)
        first_close = group.iloc[idx]["close"]
        session_open = group.iloc[0]["open"]
        ret = (first_close - session_open) / session_open if session_open != 0 else 0.0
        momentum.extend([ret] * len(group))

    return pd.Series(momentum, index=df.index)


# ---------------------------------------------------------------------------
# Time-of-day features
# ---------------------------------------------------------------------------

def compute_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bar number within session, session progress %, minutes since open."""
    df = df.copy()
    df["_date"] = df["timestamp"].dt.date

    bar_of_day = df.groupby("_date").cumcount()
    bars_in_day = df.groupby("_date")["_date"].transform("count")
    session_pct = bar_of_day / (bars_in_day - 1).clip(lower=1)

    # Minutes since session open
    session_open_time = df.groupby("_date")["timestamp"].transform("min")
    minutes_since_open = (df["timestamp"] - session_open_time).dt.total_seconds() / 60

    return pd.DataFrame({
        "bar_of_day": bar_of_day.values,
        "session_pct": session_pct.values,
        "minutes_since_open": minutes_since_open.values,
    }, index=df.index)


# ---------------------------------------------------------------------------
# Cumulative intraday return from session open
# ---------------------------------------------------------------------------

def compute_cumulative_return(df: pd.DataFrame) -> pd.Series:
    """Running return from session open price."""
    df = df.copy()
    df["_date"] = df["timestamp"].dt.date

    result = pd.Series(np.nan, index=df.index)
    for date, group in df.groupby("_date"):
        session_open = group.iloc[0]["open"]
        if session_open != 0:
            result.loc[group.index] = group["close"] / session_open - 1

    return result
