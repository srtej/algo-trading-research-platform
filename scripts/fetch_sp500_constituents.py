"""
Fetch current and historical S&P 500 constituent data from Wikipedia.

Outputs:
  data/raw/sp500_constituents/current_constituents.csv
  data/raw/sp500_constituents/constituent_changes.csv
"""

import io
import os

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "data", "raw", "sp500_constituents")

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _fetch_html() -> str:
    """Fetch the Wikipedia page HTML using requests (avoids macOS SSL issues)."""
    resp = requests.get(WIKI_URL, headers={"User-Agent": "AlgoTradingBot/1.0"})
    resp.raise_for_status()
    return resp.text


def fetch_current_constituents() -> pd.DataFrame:
    """Fetch the current S&P 500 constituent list (first table on the page)."""
    html = _fetch_html()
    tables = pd.read_html(io.StringIO(html), header=0)
    df = tables[0]

    # Standardize column names
    df = df.rename(columns={
        "Symbol": "ticker",
        "Security": "company",
        "GICS Sector": "sector",
        "GICS Sub-Industry": "sub_industry",
        "Headquarters Location": "headquarters",
        "Date added": "date_added",
        "CIK": "cik",
        "Founded": "founded",
    })

    # Clean ticker symbols (some have dots like BRK.B, convert to BRK-B for API compatibility)
    df["ticker"] = df["ticker"].str.strip()
    df["ticker_api"] = df["ticker"].str.replace(".", "-", regex=False)

    return df


def fetch_constituent_changes(html: str | None = None) -> pd.DataFrame:
    """Fetch the historical S&P 500 changes table (second table on the page).

    The table has a multi-level header structure:
      Date | Added: Ticker, Security | Removed: Ticker, Security | Reason
    """
    if html is None:
        html = _fetch_html()

    soup = BeautifulSoup(html, "lxml")
    # The changes table is the second wikitable on the page
    wiki_tables = soup.find_all("table", class_="wikitable")

    if len(wiki_tables) < 2:
        raise RuntimeError("Could not find the historical changes table on Wikipedia")

    changes_table = wiki_tables[1]

    rows = []
    for tr in changes_table.find_all("tr")[2:]:  # skip header rows
        cells = tr.find_all(["td", "th"])
        if len(cells) < 5:
            continue

        text = [c.get_text(strip=True) for c in cells]
        rows.append({
            "date": text[0],
            "added_ticker": text[1] if len(text) > 1 else "",
            "added_company": text[2] if len(text) > 2 else "",
            "removed_ticker": text[3] if len(text) > 3 else "",
            "removed_company": text[4] if len(text) > 4 else "",
            "reason": text[5] if len(text) > 5 else "",
        })

    df = pd.DataFrame(rows)

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    # Clean tickers
    for col in ["added_ticker", "removed_ticker"]:
        df[col] = df[col].str.strip()

    return df


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Fetching S&P 500 data from Wikipedia...")
    html = _fetch_html()

    print("Parsing current constituents...")
    current = fetch_current_constituents()
    current_path = os.path.join(OUTPUT_DIR, "current_constituents.csv")
    current.to_csv(current_path, index=False)
    print(f"  Saved {len(current)} companies to {current_path}")

    print("Parsing historical changes...")
    changes = fetch_constituent_changes(html)
    changes_path = os.path.join(OUTPUT_DIR, "constituent_changes.csv")
    changes.to_csv(changes_path, index=False)
    print(f"  Saved {len(changes)} changes to {changes_path}")

    # Summary stats
    date_range = f"{changes['date'].min().date()} to {changes['date'].max().date()}"
    print(f"  Change history spans: {date_range}")
    print(f"  Total additions: {(changes['added_ticker'] != '').sum()}")
    print(f"  Total removals: {(changes['removed_ticker'] != '').sum()}")

    # Auto-validate
    print("\nRunning validation...")
    from validate_data import main as validate
    validate()


if __name__ == "__main__":
    main()
