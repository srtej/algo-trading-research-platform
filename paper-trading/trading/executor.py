"""
Daily signal check and rebalance executor.

Strategy-agnostic. The executor knows how to take *any* signal that satisfies
the ``Strategy`` protocol (see ``strategy_interface.py``) and reconcile a live
Alpaca paper account to it. It contains no alpha of its own.

Workflow (runs once per day at ~4:05 PM ET):
  1. Fetch latest prices from yfinance for the strategy's universe
  2. Apply an 80% coverage filter
  3. strategy.generate_signals(prices) → today's target N tickers (last row)
  4. Diff against current Alpaca positions
  5. SELL exits first (free up capital), then BUY entries
  6. Log the decision to SQLite

The strategy and the Alpaca account are both injected:
  * ``strategy`` — object with ``.universe`` and ``.generate_signals(prices)``
  * ``env_prefix`` — Alpaca credential suffix ("" = account 1, "_2" = account 2)
"""

import sqlite3
import warnings
from datetime import datetime

import pandas as pd

from data.fetcher import fetch_tickers_bulk, get_prices
from data.index_tickers import get_index_tickers

MIN_COVERAGE = 0.80


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------

def _init_execution_log(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS execution_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_at TEXT,
            target_tickers TEXT,
            held_tickers TEXT,
            sells TEXT,
            buys TEXT,
            decision TEXT,
            notes TEXT
        )
        """
    )
    conn.commit()


def _log_decision(
    conn: sqlite3.Connection,
    target: list[str],
    held: list[str],
    sells: list[str],
    buys: list[str],
    decision: str,
    notes: str = "",
) -> None:
    _init_execution_log(conn)
    conn.execute(
        """
        INSERT INTO execution_log
            (logged_at, target_tickers, held_tickers, sells, buys, decision, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.utcnow().isoformat(),
            ",".join(target),
            ",".join(held),
            ",".join(sells),
            ",".join(buys),
            decision,
            notes,
        ),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Order computation (pure, no side effects)
# ---------------------------------------------------------------------------

def compute_orders(
    target_tickers: list[str],
    held_tickers: list[str],
    portfolio_value: float,
    current_prices: dict[str, float],
) -> dict:
    """
    Compute sells and buys needed to reach an equal-weight target allocation.

    Parameters
    ----------
    target_tickers : list[str]  Desired holdings
    held_tickers : list[str]    Currently held tickers
    portfolio_value : float     Total account value
    current_prices : dict       ticker -> latest price

    Returns
    -------
    dict with keys:
        sells: list[str]        tickers to exit
        buys: list[str]         tickers to enter
        buy_orders: list[dict]  {ticker, qty, target_value}
    """
    target_set = set(target_tickers)
    held_set = set(held_tickers)

    sells = sorted(held_set - target_set)
    buys = sorted(target_set - held_set)

    n_target = len(target_tickers) if target_tickers else 1
    target_value_each = portfolio_value / n_target

    buy_orders = []
    for ticker in buys:
        price = current_prices.get(ticker)
        if price and price > 0:
            qty = int(target_value_each / price)
            if qty > 0:
                buy_orders.append({"ticker": ticker, "qty": qty, "target_value": target_value_each})

    return {"sells": sells, "buys": buys, "buy_orders": buy_orders}


def _error_result(notes: str) -> dict:
    return {
        "target_tickers": [],
        "held_tickers": [],
        "sells": [],
        "buys": [],
        "decision": "ERROR",
        "orders_submitted": [],
        "logged_at": datetime.utcnow().isoformat(),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Main executor
# ---------------------------------------------------------------------------

def run_signal_check(
    strategy,
    db_path: str = "market_data.db",
    trading_db_path: str = "trading_data.db",
    dry_run: bool = False,
    env_prefix: str = "",
) -> dict:
    """
    Fetch latest prices, generate signals, and execute rebalance orders.

    Parameters
    ----------
    strategy : Strategy
        Any object satisfying the ``Strategy`` protocol — must expose
        ``.universe`` and ``.generate_signals(prices)``.
    db_path : str         Market data SQLite path
    trading_db_path : str Trading/orders SQLite path
    dry_run : bool        If True, compute but do not submit orders
    env_prefix : str      Alpaca credential suffix. "" = account 1, "_2" = account 2.

    Returns
    -------
    dict with keys:
        target_tickers, held_tickers, sells, buys, decision,
        orders_submitted, logged_at, notes
    """
    universe = getattr(strategy, "universe", "sp500")
    notes_list: list[str] = []

    # -----------------------------------------------------------------------
    # 1. Refresh price data
    # -----------------------------------------------------------------------
    try:
        tickers = get_index_tickers(universe, db_path)
    except Exception as exc:
        warnings.warn(f"Could not fetch ticker list: {exc}")
        tickers = []

    if tickers:
        try:
            fetch_tickers_bulk(tickers, db_path, "1d", batch_size=50, delay_seconds=1.0)
        except Exception as exc:
            warnings.warn(f"Bulk download warning: {exc}")

    # -----------------------------------------------------------------------
    # 2. Load prices and apply coverage filter
    # -----------------------------------------------------------------------
    all_tickers = list(set(tickers))
    prices = get_prices(all_tickers, "1d", db_path, cache_only=True)

    if prices.empty:
        msg = "No price data available."
        with sqlite3.connect(trading_db_path) as conn:
            _log_decision(conn, [], [], [], [], "ERROR", msg)
        return _error_result(msg)

    keep = prices.columns[prices.notna().mean() >= MIN_COVERAGE]
    prices = prices[keep]
    notes_list.append(f"{len(keep)} tickers after coverage filter")

    # -----------------------------------------------------------------------
    # 3. Generate signals and extract target tickers
    # -----------------------------------------------------------------------
    try:
        signals = strategy.generate_signals(prices)
        last_signal = signals.iloc[-1]
        target_tickers = sorted(last_signal[last_signal == 1].index.tolist())
    except Exception as exc:
        msg = f"Signal generation failed: {exc}"
        with sqlite3.connect(trading_db_path) as conn:
            _log_decision(conn, [], [], [], [], "ERROR", msg)
        return _error_result(msg)

    notes_list.append(f"Target tickers: {target_tickers}")

    # -----------------------------------------------------------------------
    # 4. Get current Alpaca positions
    # -----------------------------------------------------------------------
    held_tickers: list[str] = []
    portfolio_value: float = 100_000.0
    current_prices: dict[str, float] = {}
    positions: list[dict] = []

    try:
        from trading.alpaca_client import get_positions, get_account
        positions = get_positions(trading_db_path, env_prefix=env_prefix)
        held_tickers = [p["ticker"] for p in positions]
        current_prices = {p["ticker"]: p["current_price"] for p in positions}
        account = get_account(trading_db_path, env_prefix=env_prefix)
        portfolio_value = account["portfolio_value"]
    except Exception as exc:
        notes_list.append(f"Alpaca positions unavailable (dry run mode): {exc}")
        dry_run = True

    # -----------------------------------------------------------------------
    # 5. Compute orders
    # -----------------------------------------------------------------------
    # Fill in current prices for buy targets from the latest price data.
    for ticker in target_tickers:
        if ticker not in current_prices and ticker in prices.columns:
            last_valid = prices[ticker].dropna()
            if not last_valid.empty:
                current_prices[ticker] = float(last_valid.iloc[-1])

    orders = compute_orders(target_tickers, held_tickers, portfolio_value, current_prices)
    sells = orders["sells"]
    buys = orders["buys"]
    buy_orders = orders["buy_orders"]

    # -----------------------------------------------------------------------
    # 6. Execute orders
    # -----------------------------------------------------------------------
    orders_submitted: list[dict] = []

    if not dry_run:
        try:
            from trading.alpaca_client import submit_order

            # Sells first (free up capital)
            for ticker in sells:
                try:
                    qty_held = next(
                        (p["qty"] for p in positions if p["ticker"] == ticker), 0
                    )
                    if qty_held > 0:
                        result = submit_order(ticker, qty_held, "sell", trading_db_path, env_prefix=env_prefix)
                        orders_submitted.append(result)
                        print(f"  SELL {qty_held:.0f} {ticker}")
                except Exception as exc:
                    notes_list.append(f"SELL {ticker} failed: {exc}")

            # Buys
            for bo in buy_orders:
                try:
                    result = submit_order(bo["ticker"], bo["qty"], "buy", trading_db_path, env_prefix=env_prefix)
                    orders_submitted.append(result)
                    print(f"  BUY  {bo['qty']} {bo['ticker']}")
                except Exception as exc:
                    notes_list.append(f"BUY {bo['ticker']} failed: {exc}")

        except Exception as exc:
            notes_list.append(f"Order execution error: {exc}")

    # -----------------------------------------------------------------------
    # 7. Determine decision label and log
    # -----------------------------------------------------------------------
    if not target_tickers:
        decision = "NO_SIGNAL"
    elif not sells and not buys:
        decision = "HOLD"
    elif dry_run:
        decision = "DRY_RUN"
    else:
        parts = []
        if sells:
            parts.append(f"SELL {len(sells)}")
        if buys:
            parts.append(f"BUY {len(buys)}")
        decision = " | ".join(parts)

    notes = "; ".join(notes_list)
    logged_at = datetime.utcnow().isoformat()

    with sqlite3.connect(trading_db_path) as conn:
        _log_decision(conn, target_tickers, held_tickers, sells, buys, decision, notes)

    print(f"[{logged_at}] Decision: {decision}")
    print(f"  Target:  {target_tickers}")
    print(f"  Held:    {held_tickers}")
    print(f"  Sells:   {sells}")
    print(f"  Buys:    {buys}")

    return {
        "target_tickers": target_tickers,
        "held_tickers": held_tickers,
        "sells": sells,
        "buys": buys,
        "decision": decision,
        "orders_submitted": orders_submitted,
        "logged_at": logged_at,
        "notes": notes,
    }
