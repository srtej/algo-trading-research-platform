"""
Index constituent ticker list scraper.
Fetches from Wikipedia, caches in SQLite for 7 days.

Supported indices:
    "sp500"  — S&P 500  (large cap,  ~500 stocks)
    "sp400"  — S&P 400  (mid cap,    ~400 stocks)
    "sp600"  — S&P 600  (small cap,  ~600 stocks)
"""

import io
import sqlite3
import warnings
from datetime import datetime, timedelta

import pandas as pd
import requests

CACHE_TTL_DAYS = 7
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# Wikipedia page URLs per index
_WIKIPEDIA_URLS: dict[str, str] = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}

# Possible ticker column names across different Wikipedia tables
_TICKER_COLUMNS = ("Symbol", "Ticker", "Ticker symbol")

SUPPORTED_INDICES = frozenset(_WIKIPEDIA_URLS.keys())


def _table_name(index_name: str) -> str:
    return f"index_tickers_{index_name}"


def _init_db(conn: sqlite3.Connection, index_name: str) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_table_name(index_name)} (
            ticker TEXT NOT NULL,
            fetched_at TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _load_from_cache(conn: sqlite3.Connection, index_name: str) -> list[str] | None:
    """Return cached tickers if fresh (< 7 days old), else None."""
    table = _table_name(index_name)
    try:
        df = pd.read_sql(f"SELECT ticker, fetched_at FROM {table}", conn)
    except Exception:
        return None

    if df.empty:
        return None

    try:
        latest = pd.to_datetime(df["fetched_at"]).max()
        age = datetime.utcnow() - latest
        if age > timedelta(days=CACHE_TTL_DAYS):
            return None
    except Exception:
        return None

    return df["ticker"].tolist()


def _save_to_cache(conn: sqlite3.Connection, index_name: str, tickers: list[str]) -> None:
    table = _table_name(index_name)
    conn.execute(f"DELETE FROM {table}")
    now = datetime.utcnow().isoformat()
    rows = [(t, now) for t in tickers]
    conn.executemany(
        f"INSERT INTO {table} (ticker, fetched_at) VALUES (?, ?)", rows
    )
    conn.commit()


def _scrape_wikipedia(index_name: str) -> list[str]:
    """Scrape constituent tickers for the given index from Wikipedia."""
    url = _WIKIPEDIA_URLS[index_name]
    headers = {"User-Agent": USER_AGENT}

    resp = None
    for verify in (True, False):
        try:
            resp = requests.get(url, headers=headers, timeout=30, verify=verify)
            resp.raise_for_status()
            break
        except requests.exceptions.SSLError:
            if not verify:
                raise
            warnings.warn("SSL verification failed, retrying without SSL check.")
        except Exception:
            raise

    tables = pd.read_html(io.StringIO(resp.text))

    # Try the first table; fall back to later tables if ticker column not found
    ticker_series = None
    for table in tables[:3]:
        for col in _TICKER_COLUMNS:
            if col in table.columns:
                ticker_series = table[col]
                break
        if ticker_series is not None:
            break

    if ticker_series is None:
        raise RuntimeError(
            f"Could not find a ticker column in {url}. "
            f"Expected one of: {_TICKER_COLUMNS}"
        )

    tickers = (
        ticker_series
        .dropna()
        .astype(str)
        .str.strip()
        .str.replace(".", "-", regex=False)
        .sort_values()
        .tolist()
    )
    return tickers


def get_index_tickers(
    index_name: str = "sp500",
    db_path: str = "market_data.db",
) -> list[str]:
    """
    Return constituent ticker list for the given index.
    Uses SQLite cache with a 7-day TTL.

    Parameters
    ----------
    index_name : str
        One of "sp500" (large cap), "sp400" (mid cap), "sp600" (small cap).
    db_path : str
        Path to SQLite database file.

    Returns
    -------
    list[str]
        Ticker symbols in yfinance format (e.g., BRK-B not BRK.B).
    """
    if index_name not in SUPPORTED_INDICES:
        raise ValueError(
            f"Unsupported index: {index_name!r}. "
            f"Choose from: {sorted(SUPPORTED_INDICES)}"
        )

    with sqlite3.connect(db_path) as conn:
        _init_db(conn, index_name)
        cached = _load_from_cache(conn, index_name)

        if cached is not None:
            return cached

        # Cache miss — scrape Wikipedia
        try:
            tickers = _scrape_wikipedia(index_name)
            _save_to_cache(conn, index_name, tickers)
            return tickers
        except Exception as exc:
            warnings.warn(
                f"Failed to fetch {index_name} tickers ({exc}). Trying stale cache."
            )
            try:
                table = _table_name(index_name)
                df = pd.read_sql(f"SELECT ticker FROM {table}", conn)
                if not df.empty:
                    return df["ticker"].tolist()
            except Exception:
                pass
            raise RuntimeError(
                f"Could not fetch {index_name} tickers and no cache available."
            ) from exc
