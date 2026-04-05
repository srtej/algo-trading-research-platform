"""
Default feature generation configuration.

All windows are in bars (1 bar = 5 minutes). Regular session has 78 bars.
Override by passing a partial dict to build_features() — it merges with defaults.

Default config generates ~200 features.
"""

DEFAULT_CONFIG = {
    "session_start": "14:30",  # UTC
    "session_end": "21:00",    # UTC
    "indicators": {
        # --- Moving averages (10 + 10 = 20) ---
        "sma": {"windows": [3, 5, 8, 10, 15, 20, 30, 40, 50, 60]},
        "ema": {"windows": [3, 5, 8, 10, 15, 20, 30, 40, 50, 60]},

        # --- MA deviation: (close / MA - 1) for each MA (10 + 10 = 20) ---
        "ma_deviation": {
            "windows": [3, 5, 8, 10, 15, 20, 30, 40, 50, 60],
            "types": ["sma", "ema"],
        },

        # --- MA crossovers (8) ---
        "ma_crossover": [
            {"fast": 3, "slow": 8},
            {"fast": 5, "slow": 10},
            {"fast": 5, "slow": 20},
            {"fast": 5, "slow": 40},
            {"fast": 8, "slow": 20},
            {"fast": 8, "slow": 40},
            {"fast": 10, "slow": 30},
            {"fast": 10, "slow": 40},
        ],

        # --- RSI (7) ---
        "rsi": {"windows": [5, 6, 8, 10, 14, 20, 28]},

        # --- Stochastic oscillator (4 configs × 2 = 8) ---
        "stochastic": [
            {"k_window": 5, "d_window": 3},
            {"k_window": 10, "d_window": 3},
            {"k_window": 14, "d_window": 3},
            {"k_window": 28, "d_window": 5},
        ],

        # --- Williams %R (5) ---
        "williams_r": {"windows": [5, 7, 10, 14, 28]},

        # --- MACD (3 configs × 3 cols = 9) ---
        "macd": [
            {"fast": 5, "slow": 12, "signal": 5},
            {"fast": 8, "slow": 17, "signal": 9},
            {"fast": 12, "slow": 26, "signal": 9},
        ],

        # --- Bollinger Bands (5 configs × 3 cols = 15) ---
        "bollinger": [
            {"window": 10, "num_std": 1.0},
            {"window": 10, "num_std": 2.0},
            {"window": 20, "num_std": 1.0},
            {"window": 20, "num_std": 2.0},
            {"window": 40, "num_std": 2.0},
        ],

        # --- ATR (5) ---
        "atr": {"windows": [5, 10, 14, 20, 28]},

        # --- ATR ratio: ATR / close (5) ---
        "atr_ratio": {"windows": [5, 10, 14, 20, 28]},

        # --- VWAP deviation (1) ---
        "vwap_deviation": True,

        # --- Volume ratio: vol / rolling avg vol (7) ---
        "volume_ratio": {"windows": [5, 8, 10, 15, 20, 30, 40]},

        # --- Volume momentum: vol pct change (5) ---
        "volume_momentum": {"windows": [1, 3, 5, 10, 20]},

        # --- Price returns over lookback (10) ---
        "returns": {"windows": [1, 2, 3, 5, 8, 10, 15, 20, 30, 40]},

        # --- Rolling volatility of returns (8) ---
        "rolling_volatility": {"windows": [3, 5, 8, 10, 15, 20, 30, 40]},

        # --- Rolling skew of returns (6) ---
        "rolling_skew": {"windows": [8, 10, 15, 20, 30, 40]},

        # --- Rolling kurtosis of returns (6) ---
        "rolling_kurtosis": {"windows": [8, 10, 15, 20, 30, 40]},

        # --- Price acceleration: 2nd derivative of price (7) ---
        "price_acceleration": {"windows": [2, 3, 5, 8, 10, 15, 20]},

        # --- Bar-level metrics: range, close position within bar (2) ---
        "bar_metrics": True,

        # --- High/low channel position (8 windows × 2 cols = 16) ---
        "channel": {"windows": [3, 5, 8, 10, 15, 20, 30, 40]},

        # --- OBV (on-balance volume) slope (6) ---
        "obv_slope": {"windows": [3, 5, 8, 10, 20, 30]},

        # --- Gap from previous session close (1) ---
        "gap": True,

        # --- Consecutive up/down bars (2) ---
        "consecutive_bars": True,

        # --- Opening range (2 configs × 4 cols = 8) ---
        "opening_range": [
            {"minutes": 15},
            {"minutes": 30},
        ],

        # --- Intraday momentum: first-N-bars return (3) ---
        "intraday_momentum": {"first_hour_bars": [6, 12, 18]},

        # --- Time-of-day features (3) ---
        "time_features": True,

        # --- Cumulative intraday return from session open (1) ---
        "cumulative_return": True,
    },
}

# Total: ~194 features with default config

BARS_PER_SESSION = 78  # regular session: 14:30-21:00 UTC at 5-min intervals


def merge_config(overrides: dict | None) -> dict:
    """Merge user overrides into DEFAULT_CONFIG. Shallow merge on top-level keys,
    deep merge on indicators dict."""
    if not overrides:
        return DEFAULT_CONFIG.copy()

    merged = DEFAULT_CONFIG.copy()
    for key, value in overrides.items():
        if key == "indicators" and isinstance(value, dict):
            merged_indicators = DEFAULT_CONFIG["indicators"].copy()
            merged_indicators.update(value)
            merged["indicators"] = merged_indicators
        else:
            merged[key] = value
    return merged


def validate_config(config: dict) -> None:
    """Raise ValueError if config has obviously wrong values."""
    indicators = config.get("indicators", {})

    for key in ("sma", "ema", "rsi", "atr", "atr_ratio", "volume_ratio",
                "volume_momentum", "returns", "rolling_volatility",
                "rolling_skew", "rolling_kurtosis", "price_acceleration",
                "channel", "obv_slope"):
        if key in indicators and isinstance(indicators[key], dict):
            windows = indicators[key].get("windows", [])
            for w in windows:
                if w < 1:
                    raise ValueError(f"{key} window must be >= 1, got {w}")
                if w > BARS_PER_SESSION:
                    raise ValueError(
                        f"{key} window {w} exceeds bars per session ({BARS_PER_SESSION})"
                    )

    if "ma_deviation" in indicators:
        for w in indicators["ma_deviation"].get("windows", []):
            if w < 1 or w > BARS_PER_SESSION:
                raise ValueError(f"ma_deviation window out of range: {w}")

    for entry in indicators.get("macd", []):
        if entry["fast"] >= entry["slow"]:
            raise ValueError(
                f"MACD fast ({entry['fast']}) must be < slow ({entry['slow']})"
            )

    for entry in indicators.get("bollinger", []):
        if entry["num_std"] <= 0:
            raise ValueError(f"Bollinger num_std must be > 0, got {entry['num_std']}")
