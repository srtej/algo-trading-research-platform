# Feature Definitions Reference

Precise mathematical definitions for every feature in the pipeline. All windows are in **bars** (1 bar = 5 minutes). Regular session = 78 bars (14:30-21:00 UTC).

**Source code**: `features/indicators.py` (indicator computations), `features/targets.py` (target variables), `features/config.py` (default windows/configs).

> **Rule**: This file must be updated whenever features are added, removed, or their computation changes. See CLAUDE.md.

---

## Notation

| Symbol | Meaning |
|--------|---------|
| C_t | Close price at bar t |
| O_t | Open price at bar t |
| H_t | High price at bar t |
| L_t | Low price at bar t |
| V_t | Volume at bar t |
| w | Window size (in bars) |
| N | Number of bars |

---

## 1. Trend / Moving Averages

### `sma_{w}` — Simple Moving Average
**Formula**: `SMA_w(t) = (1/w) * sum(C_{t-i}, i=0..w-1)`

Arithmetic mean of the last `w` close prices. Lags behind price; larger windows are smoother and slower to react.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40, 50, 60
**Code**: `close.rolling(w).mean()`

### `ema_{w}` — Exponential Moving Average
**Formula**: `EMA_w(t) = alpha * C_t + (1 - alpha) * EMA_w(t-1)`, where `alpha = 2 / (w + 1)`

Exponentially weighted average giving more weight to recent prices. Reacts faster than SMA to price changes.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40, 50, 60
**Code**: `close.ewm(span=w, adjust=False).mean()`

### `ma_dev_sma_{w}` — SMA Deviation
**Formula**: `ma_dev_sma_w(t) = C_t / SMA_w(t) - 1`

How far the current price deviates from its SMA, as a fraction. Positive = price above SMA, negative = below. Measures trend strength relative to the mean.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40, 50, 60

### `ma_dev_ema_{w}` — EMA Deviation
**Formula**: `ma_dev_ema_w(t) = C_t / EMA_w(t) - 1`

Same concept as SMA deviation but using the exponential moving average as the reference level.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40, 50, 60

### `ma_cross_{f}_{s}` — Moving Average Crossover
**Formula**: `ma_cross_f_s(t) = EMA_f(t) / EMA_s(t) - 1`

Ratio between fast EMA and slow EMA, minus 1. Positive = fast above slow (bullish), negative = bearish. Measures trend direction and divergence between short and long-term momentum.

**Default pairs (fast, slow)**: (3,8), (5,10), (5,20), (5,40), (8,20), (8,40), (10,30), (10,40)

---

## 2. Oscillators

### `rsi_{w}` — Relative Strength Index
**Formula**:
```
delta_t = C_t - C_{t-1}
gain_t = max(delta_t, 0)
loss_t = max(-delta_t, 0)
avg_gain = EWM(gain, alpha=1/w)
avg_loss = EWM(loss, alpha=1/w)
RS = avg_gain / avg_loss
RSI = 100 - 100 / (1 + RS)
```

Measures the speed and magnitude of recent price changes on a 0-100 scale. Uses Wilder's smoothing (exponentially weighted with `alpha = 1/w`). RSI > 70 traditionally considered overbought, < 30 oversold.

**Default windows**: 5, 6, 8, 10, 14, 20, 28
**Code**: `compute_rsi(close, w)`

### `stoch_k_{k}_{d}` — Stochastic %K
**Formula**: `%K = 100 * (C_t - LL_k) / (HH_k - LL_k)`

Where `LL_k` = lowest low over last `k` bars, `HH_k` = highest high over last `k` bars. Measures where the current close sits within the recent high-low range. 0 = at the low, 100 = at the high.

**Default configs (k_window, d_window)**: (5,3), (10,3), (14,3), (28,5)

### `stoch_d_{k}_{d}` — Stochastic %D
**Formula**: `%D = SMA_d(%K)`

Smoothed version of %K. The %K/%D crossover is a common signal.

### `williams_r_{w}` — Williams %R
**Formula**: `%R = -100 * (HH_w - C_t) / (HH_w - LL_w)`

Similar to Stochastic %K but inverted and on a -100 to 0 scale. -100 = at the low, 0 = at the high of the lookback range.

**Default windows**: 5, 7, 10, 14, 28

---

## 3. MACD (Moving Average Convergence Divergence)

### `macd_{f}_{s}_{sig}` — MACD Line
**Formula**: `MACD = EMA_f(close) - EMA_s(close)`

Difference between a fast and slow EMA. Measures the momentum of the trend. Positive = bullish momentum, negative = bearish.

### `macd_signal_{f}_{s}_{sig}` — Signal Line
**Formula**: `Signal = EMA_{sig}(MACD)`

Smoothed version of the MACD line. Crossovers of MACD over/under the signal line are common trading triggers.

### `macd_hist_{f}_{s}_{sig}` — Histogram
**Formula**: `Histogram = MACD - Signal`

Difference between MACD and its signal line. Measures the acceleration of the trend. Positive and growing = strengthening bullish momentum.

**Default configs (fast, slow, signal)**: (5,12,5), (8,17,9), (12,26,9)

---

## 4. Volatility

### `bb_upper_{w}_{std}` — Bollinger Upper Band
**Formula**: `Upper = SMA_w(close) + std_mult * StdDev_w(close)`

Upper envelope around the moving average. Price above the upper band suggests overextension.

### `bb_lower_{w}_{std}` — Bollinger Lower Band
**Formula**: `Lower = SMA_w(close) - std_mult * StdDev_w(close)`

Lower envelope. Price below the lower band suggests oversold conditions.

### `bb_pctb_{w}_{std}` — Bollinger %B
**Formula**: `%B = (C_t - Lower) / (Upper - Lower)`

Where the current close sits within the Bollinger bands. 0 = at lower band, 1 = at upper band. Values > 1 or < 0 indicate price outside the bands.

**Default configs (window, num_std)**: (10,1.0), (10,2.0), (20,1.0), (20,2.0), (40,2.0)

### `atr_{w}` — Average True Range
**Formula**:
```
TR_t = max(H_t - L_t, |H_t - C_{t-1}|, |L_t - C_{t-1}|)
ATR_w = SMA_w(TR)
```

Average of the True Range over `w` bars. True Range captures gaps from the previous close. Measures absolute volatility in price units.

**Default windows**: 5, 10, 14, 20, 28

### `atr_ratio_{w}` — Normalized ATR
**Formula**: `ATR_ratio = ATR_w / C_t`

ATR divided by current price. Normalizes volatility so it's comparable across different price levels. A $200 stock with ATR of $2 and a $50 stock with ATR of $0.50 both have atr_ratio = 0.01.

**Default windows**: 5, 10, 14, 20, 28

### `rvol_{w}` — Rolling Volatility
**Formula**: `rvol_w = StdDev_w(returns_1)`, where `returns_1 = C_t / C_{t-1} - 1`

Rolling standard deviation of 1-bar returns. Measures realized volatility at the bar level.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40

### `rskew_{w}` — Rolling Skewness
**Formula**: Rolling skewness of 1-bar returns over `w` bars.

Positive skew = more large up moves than down. Negative skew = more large down moves. Indicates asymmetry in the return distribution.

**Default windows**: 8, 10, 15, 20, 30, 40

### `rkurt_{w}` — Rolling Kurtosis
**Formula**: Rolling kurtosis of 1-bar returns over `w` bars.

High kurtosis = fat tails (extreme moves more frequent). Measures the "tailedness" of the return distribution. Excess kurtosis (above 3 for a normal distribution).

**Default windows**: 8, 10, 15, 20, 30, 40

---

## 5. Price Momentum

### `ret_{w}` — Price Return
**Formula**: `ret_w(t) = C_t / C_{t-w} - 1`

Percentage price change over the last `w` bars. Positive = price went up. The most direct measure of recent momentum.

**Default windows**: 1, 2, 3, 5, 8, 10, 15, 20, 30, 40

### `price_accel_{w}` — Price Acceleration
**Formula**: `accel_w(t) = ret_w(t) - ret_w(t-1)`

First difference of the `w`-bar return. Measures the *change* in momentum (second derivative of price). Positive = momentum increasing, negative = momentum fading.

**Default windows**: 2, 3, 5, 8, 10, 15, 20

### `channel_pos_{w}` — Channel Position
**Formula**: `channel_pos_w = (C_t - RL_w) / (RH_w - RL_w)`

Where `RH_w` = rolling max(high) over `w` bars, `RL_w` = rolling min(low) over `w` bars. Where the close sits in the recent high-low range. 0 = at the low, 1 = at the high of the lookback window.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40

### `channel_width_{w}` — Channel Width
**Formula**: `channel_width_w = (RH_w - RL_w) / C_t`

Width of the rolling high-low channel, normalized by price. Measures the range of recent price action relative to the current level. Wider channels = more volatile/trending.

**Default windows**: 3, 5, 8, 10, 15, 20, 30, 40

---

## 6. Volume

### `vwap_dev` — VWAP Deviation
**Formula**:
```
cumulative_VWAP_t = sum(C_i * V_i, i=first_bar..t) / sum(V_i, i=first_bar..t)
vwap_dev = (C_t - cumulative_VWAP_t) / cumulative_VWAP_t
```

How far the current price is from the session's cumulative VWAP, as a fraction. **Resets daily**. Positive = price above VWAP (institutional buying pressure), negative = below (selling pressure). This was one of the top 3 features in cross-sectional analysis.

**Code**: `compute_vwap_deviation(df)`

### `vol_ratio_{w}` — Volume Ratio
**Formula**: `vol_ratio_w = V_t / SMA_w(V)`

Current bar's volume divided by the rolling average volume. > 1 means above-average volume (unusual activity). Spikes often coincide with significant price moves.

**Default windows**: 5, 8, 10, 15, 20, 30, 40

### `vol_mom_{w}` — Volume Momentum
**Formula**: `vol_mom_w = V_t / V_{t-w} - 1`

Percentage change in volume over `w` bars. Measures whether volume is increasing or decreasing.

**Default windows**: 1, 3, 5, 10, 20

### `obv_slope_{w}` — On-Balance Volume Slope
**Formula**:
```
OBV_t = OBV_{t-1} + sign(C_t - C_{t-1}) * V_t
obv_slope_w = linear_regression_slope(OBV, over last w bars)
```

OBV accumulates volume in the direction of price. The slope measures whether OBV is trending up (accumulation) or down (distribution) over the window. Calculated as the rolling covariance of OBV with a linear index, divided by the variance of the index.

**Default windows**: 3, 5, 8, 10, 20, 30

---

## 7. Intraday Structure

### `or_width_pct_{N}m` — Opening Range Width
**Formula**: `or_width_pct = (OR_high - OR_low) / OR_low`

Width of the opening range (first N minutes) as a percentage of price. Wider opening ranges indicate more volatile/directional opens.

**Default configs**: 15m (3 bars), 30m (6 bars)

### `or_breakout_up_{N}m` — Opening Range Breakout Up
**Formula**: `1 if C_t > OR_high, else 0`

Binary: current close is above the opening range high. A classic breakout signal.

### `or_breakout_down_{N}m` — Opening Range Breakout Down
**Formula**: `1 if C_t < OR_low, else 0`

Binary: current close is below the opening range low. Signals a bearish breakdown.

### `or_position_{N}m` — Opening Range Position
**Formula**: `or_position = (C_t - OR_low) / (OR_high - OR_low)`

Where the current close sits within the opening range. 0 = at the low, 1 = at the high. Values outside 0-1 indicate a breakout.

### `intraday_mom_{N}` — Intraday Momentum
**Formula**: `intraday_mom_N = (C_N - O_1) / O_1`

Return from session open to bar N, **broadcast to all bars of the day** (same value for every bar). This captures the early-session direction as a feature for predicting the rest of the day. This was the **strongest single predictor** in cross-sectional analysis — appeared in all 4 horizons and all 20 top tickers.

**Default bar counts**: 6 (30 min), 12 (60 min), 18 (90 min)

### `cum_ret` — Cumulative Intraday Return
**Formula**: `cum_ret_t = C_t / O_session - 1`

Running return from session open price to the current bar. Measures how much the stock has moved today so far. Had a **negative coefficient** in modeling (mean-reversion signal): stocks that have moved a lot tend to reverse.

### `gap` — Overnight Gap
**Formula**: `gap = (O_today - C_yesterday) / C_yesterday`

Percentage gap between today's open and yesterday's close. **Broadcast to all bars of the day** (constant within a session). Captures overnight information flow.

### `consec_up` — Consecutive Up Bars
**Formula**: Count of consecutive bars where `C_t > C_{t-1}`, ending at the current bar. Resets to 0 on a down bar.

### `consec_down` — Consecutive Down Bars
**Formula**: Count of consecutive bars where `C_t < C_{t-1}`, ending at the current bar. Resets to 0 on an up bar.

### `bar_range` — Bar Range
**Formula**: `bar_range = (H_t - L_t) / C_t`

Height of the current bar's high-low range, normalized by close. Measures single-bar volatility.

### `bar_position` — Bar Position
**Formula**: `bar_position = (C_t - L_t) / (H_t - L_t)`

Where the close sits within the current bar's range. 0 = closed at the low (bearish bar), 1 = closed at the high (bullish bar).

---

## 8. Time Features

### `bar_of_day` — Bar Index
**Formula**: Integer index of the bar within the session: 0, 1, 2, ..., 77.

First bar of the session = 0. Allows the model to learn time-of-day effects directly.

### `session_pct` — Session Progress
**Formula**: `session_pct = bar_of_day / (total_bars_today - 1)`

Session progress as a fraction from 0.0 (open) to 1.0 (close). Normalized version of bar_of_day that's consistent even on shortened trading days.

### `minutes_since_open` — Minutes Since Open
**Formula**: `(timestamp - session_open_timestamp) / 60`

Minutes elapsed since the first bar of the session. Unlike bar_of_day, this captures actual clock time (relevant if there are gaps in the bar data).

---

## 9. Target Variables

Target variables are forward-looking and **strictly isolated** from features to prevent lookahead bias. They are computed in `features/targets.py` and always prefixed with `target_` so they can be excluded from the feature matrix.

### `target_fwd_ret_{N}` — Forward Return
**Formula**: `fwd_ret_N(t) = C_{t+N} / C_t - 1`

Percentage return over the **next** N bars (looking into the future). The last N bars of each session have NaN targets (no future data to compute). Used as the regression target for Lasso/Elastic Net.

**Primary horizons**: fwd_ret_6 (30 min), fwd_ret_12 (60 min)

### `target_fwd_dir_{N}` — Forward Direction
**Formula**: `fwd_dir_N(t) = 1 if C_{t+N} > C_t, else 0`

Binary version of forward return. 1 = price goes up, 0 = price goes down. Used for classification models.

---

## 10. Feature Counts by Category

| Category | Features | Default config |
|----------|----------|----------------|
| SMA | 10 | windows: 3,5,8,10,15,20,30,40,50,60 |
| EMA | 10 | windows: 3,5,8,10,15,20,30,40,50,60 |
| MA deviation (SMA) | 10 | windows: 3,5,8,10,15,20,30,40,50,60 |
| MA deviation (EMA) | 10 | windows: 3,5,8,10,15,20,30,40,50,60 |
| MA crossover | 8 | 8 fast/slow pairs |
| RSI | 7 | windows: 5,6,8,10,14,20,28 |
| Stochastic | 8 | 4 configs × 2 (%K, %D) |
| Williams %R | 5 | windows: 5,7,10,14,28 |
| MACD | 9 | 3 configs × 3 (line, signal, hist) |
| Bollinger | 15 | 5 configs × 3 (upper, lower, %B) |
| ATR | 5 | windows: 5,10,14,20,28 |
| ATR ratio | 5 | windows: 5,10,14,20,28 |
| VWAP deviation | 1 | — |
| Volume ratio | 7 | windows: 5,8,10,15,20,30,40 |
| Volume momentum | 5 | windows: 1,3,5,10,20 |
| Returns | 10 | windows: 1,2,3,5,8,10,15,20,30,40 |
| Rolling volatility | 8 | windows: 3,5,8,10,15,20,30,40 |
| Rolling skewness | 6 | windows: 8,10,15,20,30,40 |
| Rolling kurtosis | 6 | windows: 8,10,15,20,30,40 |
| Price acceleration | 7 | windows: 2,3,5,8,10,15,20 |
| Bar metrics | 2 | bar_range, bar_position |
| Channel | 16 | 8 windows × 2 (pos, width) |
| OBV slope | 6 | windows: 3,5,8,10,20,30 |
| Gap | 1 | — |
| Consecutive bars | 2 | consec_up, consec_down |
| Opening range | 8 | 2 configs × 4 columns |
| Intraday momentum | 3 | first_hour_bars: 6,12,18 |
| Time features | 3 | bar_of_day, session_pct, minutes_since_open |
| Cumulative return | 1 | — |
| **Total** | **~194** | |

---

## 11. NaN Behavior

- **Indicator warmup**: Features using rolling windows produce NaN for the first `w` bars of each day. These rows are **dropped, not filled** — forward-filling would fabricate data.
- **Gap**: First day in the dataset has NaN (no previous session close). Dropped.
- **Targets**: Last N bars of each day have NaN targets (no future bars). Dropped during modeling only.
- **Division by zero**: Channel width, Bollinger %B, bar_position, etc. produce NaN when denominator is zero (e.g., high == low). These are rare and dropped with the warmup rows.
