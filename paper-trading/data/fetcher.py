"""
yfinance OHLCV downloader with SQLite caching.

Tables: ohlcv_{ticker_lower}_{interval}  (e.g. ohlcv_aapl_1d)
"""

import sqlite3
import time
import warnings
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

STALE_DAYS = 1          # re-download if newest bar is older than this
HISTORY_START = "2000-01-01"   # earliest date we want in the cache
# If the oldest cached bar is later than this threshold we treat the cache as
# stale so a fresh download (which requests data from HISTORY_START) will fill
# in the missing early history.
_HISTORY_THRESHOLD = pd.Timestamp("2004-01-01")


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------

def _table_name(ticker: str, interval: str) -> str:
    safe = ticker.lower().replace("-", "_").replace(".", "_")
    return f"ohlcv_{safe}_{interval}"


def _create_table(conn: sqlite3.Connection, table: str) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS "{table}" (
            "Datetime" TIMESTAMP,
            "Open" REAL,
            "High" REAL,
            "Low" REAL,
            "Close" REAL,
            "Volume" INTEGER,
            "Ticker" TEXT,
            "Interval" TEXT
        )
        """
    )
    conn.commit()


def _is_stale(conn: sqlite3.Connection, table: str) -> bool:
    """
    Return True if data needs to be refreshed.

    Stale when any of:
    * No data at all.
    * Newest bar is older than STALE_DAYS.
    * Oldest bar is newer than _HISTORY_THRESHOLD — the cache was downloaded
      with a shorter window and is missing early history.
    """
    try:
        result = conn.execute(
            f'SELECT MAX("Datetime"), MIN("Datetime") FROM "{table}"'
        ).fetchone()
        if not result or result[0] is None:
            return True
        latest = pd.to_datetime(result[0])
        earliest = pd.to_datetime(result[1])
        for ts in (latest, earliest):
            if hasattr(ts, "tzinfo") and ts.tzinfo is not None:
                ts = ts.tz_localize(None)
        if latest.tzinfo is not None:
            latest = latest.tz_localize(None)
        if earliest.tzinfo is not None:
            earliest = earliest.tz_localize(None)
        # Missing early history → force re-download
        if earliest > _HISTORY_THRESHOLD:
            return True
        return (datetime.utcnow() - latest) > timedelta(days=STALE_DAYS)
    except Exception:
        return True


def _load_from_db(conn: sqlite3.Connection, table: str) -> pd.DataFrame | None:
    try:
        df = pd.read_sql(f'SELECT * FROM "{table}"', conn, parse_dates=["Datetime"])
        if df.empty:
            return None
        df = df.set_index("Datetime")
        # Ensure tz-naive
        if df.index.tzinfo is not None:
            df.index = df.index.tz_localize(None)
        return df.sort_index()
    except Exception:
        return None


def _save_to_db(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    _create_table(conn, table)
    df_copy = df.copy()
    df_copy.index.name = "Datetime"
    df_copy.to_sql(table, conn, if_exists="replace", index=True)
    conn.commit()


# ---------------------------------------------------------------------------
# yfinance download helpers
# ---------------------------------------------------------------------------

def _detect_multiindex_layout(raw: pd.DataFrame) -> str:
    """
    Detect yfinance MultiIndex layout.
    Newer yfinance (>=0.2.40): columns are (ticker, price_type).
    Older: (price_type, ticker).
    Returns "new" or "old".
    """
    if not isinstance(raw.columns, pd.MultiIndex):
        return "single"
    level0_vals = raw.columns.get_level_values(0).unique().tolist()
    price_types = {"Open", "High", "Low", "Close", "Volume", "Adj Close"}
    # If level 0 values look like price types, it's old layout
    if any(v in price_types for v in level0_vals):
        return "old"
    return "new"


def _extract_ticker_df(raw: pd.DataFrame, ticker: str, interval: str) -> pd.DataFrame | None:
    """Extract single-ticker OHLCV from a (possibly MultiIndex) download."""
    layout = _detect_multiindex_layout(raw)

    if layout == "single":
        # Single ticker download — columns are already price types
        df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
    elif layout == "new":
        # (ticker, price_type) — level 0 is ticker
        if ticker not in raw.columns.get_level_values(0):
            return None
        df = raw[ticker][["Open", "High", "Low", "Close", "Volume"]].copy()
    else:
        # (price_type, ticker) — level 0 is price type
        cols = ["Open", "High", "Low", "Close", "Volume"]
        available = raw.columns.get_level_values(1).unique().tolist()
        if ticker not in available:
            return None
        df = raw.xs(ticker, axis=1, level=1)[cols].copy()

    if df is None or df.empty:
        return None

    # Normalize index to tz-naive
    idx = df.index
    if hasattr(idx, "tzinfo") and idx.tzinfo is not None:
        df.index = idx.tz_localize(None)
    else:
        try:
            df.index = pd.to_datetime(idx, utc=True).tz_localize(None)
        except Exception:
            df.index = pd.to_datetime(idx)

    df = df.dropna(subset=["Close"])
    df["Ticker"] = ticker
    df["Interval"] = interval
    return df.sort_index()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def fetch_data(
    tickers: list[str],
    interval: str = "1d",
    db_path: str = "market_data.db",
    cache_only: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data for the given tickers. Uses SQLite cache; downloads from
    yfinance only when data is stale.

    Parameters
    ----------
    tickers : list[str]
    interval : str  e.g. "1d"
    db_path : str
    cache_only : bool  If True, never call yfinance (use cache only).

    Returns
    -------
    dict[str, pd.DataFrame]  ticker -> DataFrame with OHLCV columns
    """
    result: dict[str, pd.DataFrame] = {}

    with sqlite3.connect(db_path) as conn:
        for ticker in tickers:
            table = _table_name(ticker, interval)
            _create_table(conn, table)

            if cache_only or not _is_stale(conn, table):
                df = _load_from_db(conn, table)
                if df is not None:
                    result[ticker] = df
                continue

            # Download from yfinance
            try:
                raw = yf.download(
                    tickers=ticker,
                    start=HISTORY_START,
                    interval=interval,
                    auto_adjust=True,
                    progress=False,
                )
                df = _extract_ticker_df(raw, ticker, interval)
                if df is not None and not df.empty:
                    _save_to_db(conn, table, df)
                    result[ticker] = df
            except Exception as exc:
                warnings.warn(f"Failed to download {ticker}: {exc}")
                df = _load_from_db(conn, table)
                if df is not None:
                    result[ticker] = df

    return result


def fetch_tickers_bulk(
    tickers: list[str],
    db_path: str,
    interval: str = "1d",
    batch_size: int = 50,
    delay_seconds: float = 2.0,
) -> dict:
    """
    Batch-download OHLCV data for all tickers. Uses SQLite cache; skips
    tickers whose cache is fresh.

    Returns summary dict with keys: success, failed, skipped.
    """
    success, failed, skipped = 0, 0, 0

    # Split into batches of stale tickers only
    stale_tickers = []
    with sqlite3.connect(db_path) as conn:
        for ticker in tickers:
            table = _table_name(ticker, interval)
            _create_table(conn, table)
            if _is_stale(conn, table):
                stale_tickers.append(ticker)
            else:
                skipped += 1

    if not stale_tickers:
        print(f"All {skipped} tickers are fresh in cache.")
        return {"success": 0, "failed": 0, "skipped": skipped}

    print(f"Downloading {len(stale_tickers)} tickers in batches of {batch_size}...")

    for batch_start in range(0, len(stale_tickers), batch_size):
        batch = stale_tickers[batch_start: batch_start + batch_size]
        batch_num = batch_start // batch_size + 1
        total_batches = (len(stale_tickers) + batch_size - 1) // batch_size
        print(f"  Batch {batch_num}/{total_batches}: {batch[0]} … {batch[-1]}")

        try:
            raw = yf.download(
                tickers=batch,
                start=HISTORY_START,
                interval=interval,
                auto_adjust=True,
                progress=False,
                group_by="ticker",
            )

            if raw.empty:
                failed += len(batch)
                continue

            with sqlite3.connect(db_path) as conn:
                for ticker in batch:
                    try:
                        if len(batch) == 1:
                            df = _extract_ticker_df(raw, ticker, interval)
                        else:
                            df = _extract_ticker_df(raw, ticker, interval)

                        if df is not None and not df.empty:
                            table = _table_name(ticker, interval)
                            _save_to_db(conn, table, df)
                            success += 1
                        else:
                            failed += 1
                    except Exception as exc:
                        warnings.warn(f"  Failed to process {ticker}: {exc}")
                        failed += 1

        except Exception as exc:
            warnings.warn(f"  Batch download failed: {exc}")
            failed += len(batch)

        if batch_start + batch_size < len(stale_tickers):
            time.sleep(delay_seconds)

    print(
        f"Done. Success: {success}, Failed: {failed}, Skipped (cached): {skipped}"
    )
    return {"success": success, "failed": failed, "skipped": skipped}


def get_prices(
    tickers: list[str],
    interval: str = "1d",
    db_path: str = "market_data.db",
    cache_only: bool = False,
) -> pd.DataFrame:
    """
    Return a wide DataFrame of daily Close prices.

    Columns = tickers, Index = DatetimeIndex (tz-naive).
    """
    data = fetch_data(tickers, interval=interval, db_path=db_path, cache_only=cache_only)
    if not data:
        return pd.DataFrame()

    close_dict = {}
    for ticker, df in data.items():
        if "Close" in df.columns and not df["Close"].isna().all():
            close_dict[ticker] = df["Close"]

    if not close_dict:
        return pd.DataFrame()

    prices = pd.DataFrame(close_dict)
    prices.index = pd.to_datetime(prices.index)
    if prices.index.tzinfo is not None:
        prices.index = prices.index.tz_localize(None)
    return prices.sort_index()
