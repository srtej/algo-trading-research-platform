"""
Alpaca paper trading API wrapper.

Credentials loaded from .env:
  ALPACA_API_KEY=...        # Account 1
  ALPACA_SECRET_KEY=...

  ALPACA_API_KEY_2=...      # Account 2
  ALPACA_SECRET_KEY_2=...

All public functions accept an optional ``env_prefix`` parameter (default "").
Pass "_2" to target the second paper trading account.

Uses alpaca-py (NOT the deprecated alpaca-trade-api).
"""

import os
import sqlite3
import warnings
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

# Lazy imports — alpaca-py may not be installed in CI/test environments
_alpaca_available = False
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    _alpaca_available = True
except ImportError:
    warnings.warn(
        "alpaca-py not installed. Install with: pip install alpaca-py. "
        "Paper trading will be unavailable."
    )

PAPER_BASE_URL = "https://paper-api.alpaca.markets"


class AlpacaClientError(Exception):
    """Raised when an Alpaca API call fails."""


def _get_credentials(env_prefix: str = "") -> tuple[str, str]:
    """
    Load credentials from environment.

    Parameters
    ----------
    env_prefix : str
        Suffix appended to the env-var names.
        ""   → ALPACA_API_KEY  / ALPACA_SECRET_KEY   (account 1)
        "_2" → ALPACA_API_KEY_2 / ALPACA_SECRET_KEY_2 (account 2)
    """
    key    = os.environ.get(f"ALPACA_API_KEY{env_prefix}", "")
    secret = os.environ.get(f"ALPACA_SECRET_KEY{env_prefix}", "")
    if not key or not secret:
        suffix = env_prefix or ""
        raise AlpacaClientError(
            f"ALPACA_API_KEY{suffix} and ALPACA_SECRET_KEY{suffix} must be set in .env"
        )
    return key, secret


def _get_client(env_prefix: str = "") -> "TradingClient":
    if not _alpaca_available:
        raise AlpacaClientError("alpaca-py is not installed. Run: pip install alpaca-py")
    key, secret = _get_credentials(env_prefix)
    return TradingClient(api_key=key, secret_key=secret, paper=True)


# ---------------------------------------------------------------------------
# SQLite schema for orders / account snapshots
# ---------------------------------------------------------------------------

def _init_orders_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS orders (
            id TEXT PRIMARY KEY,
            submitted_at TEXT,
            ticker TEXT,
            qty REAL,
            side TEXT,
            status TEXT,
            filled_avg_price REAL,
            logged_at TEXT
        )
        """
    )
    conn.commit()


def _log_order(conn: sqlite3.Connection, order_data: dict) -> None:
    _init_orders_table(conn)
    conn.execute(
        """
        INSERT OR REPLACE INTO orders
            (id, submitted_at, ticker, qty, side, status, filled_avg_price, logged_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            order_data.get("id", ""),
            order_data.get("submitted_at", ""),
            order_data.get("ticker", ""),
            order_data.get("qty", 0),
            order_data.get("side", ""),
            order_data.get("status", ""),
            order_data.get("filled_avg_price"),
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_account(db_path: str = "trading_data.db", env_prefix: str = "") -> dict:
    """
    Return account summary.

    Parameters
    ----------
    env_prefix : str  "" = account 1, "_2" = account 2

    Returns
    -------
    dict with keys: cash, portfolio_value, buying_power, equity, status
    """
    client = _get_client(env_prefix)
    try:
        account = client.get_account()
        return {
            "cash": float(account.cash),
            "portfolio_value": float(account.portfolio_value),
            "buying_power": float(account.buying_power),
            "equity": float(account.equity),
            "status": str(account.status),
        }
    except Exception as exc:
        raise AlpacaClientError(f"get_account failed: {exc}") from exc


def get_positions(db_path: str = "trading_data.db", env_prefix: str = "") -> list[dict]:
    """
    Return list of current positions.

    Parameters
    ----------
    env_prefix : str  "" = account 1, "_2" = account 2

    Each dict: ticker, qty, avg_entry_price, market_value, unrealized_pl, current_price
    """
    client = _get_client(env_prefix)
    try:
        positions = client.get_all_positions()
        result = []
        for pos in positions:
            result.append({
                "ticker": str(pos.symbol),
                "qty": float(pos.qty),
                "avg_entry_price": float(pos.avg_entry_price),
                "market_value": float(pos.market_value),
                "unrealized_pl": float(pos.unrealized_pl),
                "current_price": float(pos.current_price),
            })
        return result
    except Exception as exc:
        raise AlpacaClientError(f"get_positions failed: {exc}") from exc


def submit_order(
    ticker: str,
    qty: float,
    side: str,
    db_path: str = "trading_data.db",
    env_prefix: str = "",
) -> dict:
    """
    Submit a market order.

    Parameters
    ----------
    ticker : str      Stock symbol (e.g. "AAPL")
    qty : float       Number of shares (will be cast to int)
    side : str        "buy" or "sell"
    db_path : str     Path to SQLite db for order logging
    env_prefix : str  "" = account 1, "_2" = account 2

    Returns
    -------
    dict with order details
    """
    if not _alpaca_available:
        raise AlpacaClientError("alpaca-py is not installed.")

    qty_int = max(1, int(qty))
    side_enum = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL

    client = _get_client(env_prefix)
    try:
        req = MarketOrderRequest(
            symbol=ticker,
            qty=qty_int,
            side=side_enum,
            time_in_force=TimeInForce.DAY,
        )
        order = client.submit_order(req)

        order_data = {
            "id": str(order.id),
            "submitted_at": str(order.submitted_at),
            "ticker": ticker,
            "qty": qty_int,
            "side": side,
            "status": str(order.status),
            "filled_avg_price": float(order.filled_avg_price) if order.filled_avg_price else None,
        }

        # Log to SQLite
        with sqlite3.connect(db_path) as conn:
            _log_order(conn, order_data)

        return order_data

    except AlpacaClientError:
        raise
    except Exception as exc:
        raise AlpacaClientError(f"submit_order({ticker}, {qty}, {side}) failed: {exc}") from exc


def get_recent_orders(limit: int = 50, db_path: str = "trading_data.db") -> list[dict]:
    """Return recent orders from SQLite log (not live Alpaca — avoids extra API call)."""
    try:
        import pandas as pd
        with sqlite3.connect(db_path) as conn:
            try:
                df = pd.read_sql(
                    f"SELECT * FROM orders ORDER BY logged_at DESC LIMIT {limit}", conn
                )
                return df.to_dict("records")
            except Exception:
                return []
    except Exception:
        return []


def verify_alpaca_connection(env_prefix: str = "") -> bool:
    """
    Utility: verify Alpaca credentials and print account info.

    Parameters
    ----------
    env_prefix : str  "" = account 1, "_2" = account 2

    Returns True on success, False on failure.
    """
    try:
        info = get_account(env_prefix=env_prefix)
        acct_label = f"Account{env_prefix or '1'}"
        print(f"Alpaca connection OK ({acct_label}):")
        print(f"  Status:          {info['status']}")
        print(f"  Portfolio value: ${info['portfolio_value']:,.2f}")
        print(f"  Cash:            ${info['cash']:,.2f}")
        print(f"  Buying power:    ${info['buying_power']:,.2f}")
        return True
    except AlpacaClientError as exc:
        print(f"Alpaca connection FAILED: {exc}")
        return False


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--account", choices=["1", "2"], default="1")
    a = p.parse_args()
    verify_alpaca_connection(env_prefix="" if a.account == "1" else "_2")
