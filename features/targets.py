"""
Target variable computations. These use FUTURE data (shift(-N)) and must be
clearly separated from features to prevent lookahead bias.

All target columns are prefixed with 'target_' so modeling code can easily
identify and exclude them from the feature matrix.
"""

import pandas as pd


def forward_return(close: pd.Series, bars: int = 1) -> pd.Series:
    """Percentage return over the next N bars."""
    return (close.shift(-bars) / close - 1).rename(f"target_fwd_ret_{bars}")


def forward_direction(close: pd.Series, bars: int = 1) -> pd.Series:
    """Binary: 1 if price goes up over next N bars, 0 otherwise."""
    ret = close.shift(-bars) / close - 1
    return (ret > 0).astype(int).rename(f"target_fwd_dir_{bars}")
