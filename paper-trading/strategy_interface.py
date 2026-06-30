"""
strategy_interface.py — the contract between a signal and the paper-trading harness.

This module deliberately contains **no alpha**. The harness (broker client,
executor, scheduler, dashboard) is strategy-agnostic: it will drive any object
that satisfies the ``Strategy`` protocol below. To trade a real signal, drop in
an implementation whose logic has passed a proper walk-forward / bias review
(see the methodology in the repository root README) — do not trust the
placeholder here.

The contract
------------
A strategy exposes:
  * ``universe`` — an index name the data layer can resolve to tickers
    ("sp500", "sp400", "sp600").
  * ``generate_signals(prices) -> DataFrame`` — given a wide price frame
    (index = dates, columns = tickers, values = close), return a same-shaped
    frame of {0, 1} membership flags where 1 means "hold this name". The
    executor reads only the **last row** as today's target portfolio and
    rebalances to an equal weight across the 1s.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd


@runtime_checkable
class Strategy(Protocol):
    """Any signal that can drive the paper-trading harness."""

    universe: str

    def generate_signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Return a {0,1} membership frame aligned to ``prices``."""
        ...


class ExampleStrategy:
    """
    PLACEHOLDER — NOT a validated alpha. Do not trade real capital on this.

    Selects the ``n_holdings`` names with the highest trailing-``lookback``
    return on each date and holds them equal-weight. It exists only to make the
    harness runnable end-to-end and to document the ``Strategy`` contract with a
    concrete example. It has not been through any bias or out-of-sample review,
    and a naive cross-sectional momentum rule like this is exactly the kind of
    thing that looks plausible and fails under scrutiny — replace it with a
    signal you have actually validated.
    """

    def __init__(
        self,
        n_holdings: int = 5,
        lookback: int = 20,
        universe: str = "sp500",
    ) -> None:
        self.n_holdings = n_holdings
        self.lookback = lookback
        self.universe = universe

    @property
    def label(self) -> str:
        return f"ExampleMomentum · N{self.n_holdings} · L{self.lookback} · {self.universe}"

    def generate_signals(self, prices: pd.DataFrame) -> pd.DataFrame:
        """
        For each date, flag the top-``n_holdings`` tickers by trailing return.

        Returns a DataFrame of 0/1 with the same index and columns as ``prices``.
        """
        if prices.empty:
            return prices.copy()

        trailing_return = prices.pct_change(self.lookback)
        # Rank descending within each row; rank 1..N are the holdings.
        ranks = trailing_return.rank(axis=1, ascending=False, method="first")
        signals = (ranks <= self.n_holdings).astype(int)
        # Rows without enough history to compute the lookback hold nothing.
        signals[trailing_return.isna().all(axis=1)] = 0
        return signals
