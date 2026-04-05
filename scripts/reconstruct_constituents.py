"""
Reconstruct the S&P 500 constituent list for any historical date.

This avoids survivorship bias by replaying additions/removals backwards
from the current list.

Usage:
    python scripts/reconstruct_constituents.py 2023-01-15
    python scripts/reconstruct_constituents.py 2020-12-21  # Tesla was just added

As a library:
    from scripts.reconstruct_constituents import get_sp500_members
    members = get_sp500_members("2023-01-15")
"""

import os
import sys
from datetime import datetime

import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONSTITUENTS_DIR = os.path.join(BASE_DIR, "data", "raw", "sp500_constituents")


def load_current_constituents() -> set[str]:
    """Load the current S&P 500 ticker list."""
    path = os.path.join(CONSTITUENTS_DIR, "current_constituents.csv")
    df = pd.read_csv(path)
    return set(df["ticker"].str.strip())


def load_changes() -> pd.DataFrame:
    """Load the historical changes, sorted newest-first."""
    path = os.path.join(CONSTITUENTS_DIR, "constituent_changes.csv")
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values("date", ascending=False).reset_index(drop=True)


def get_sp500_members(target_date: str | datetime) -> set[str]:
    """Reconstruct the S&P 500 member list as of a given date.

    Works by starting from the current list and reversing all changes
    that happened AFTER the target date:
      - If a ticker was ADDED after target_date → remove it (it wasn't in yet)
      - If a ticker was REMOVED after target_date → add it back (it was still in)

    Args:
        target_date: Date string (YYYY-MM-DD) or datetime object.

    Returns:
        Set of ticker symbols that were in the S&P 500 on that date.
    """
    if isinstance(target_date, str):
        target_date = pd.Timestamp(target_date)
    else:
        target_date = pd.Timestamp(target_date)

    current_members = load_current_constituents()
    changes = load_changes()

    # Replay changes in reverse: undo everything that happened after target_date
    future_changes = changes[changes["date"] > target_date]

    members = set(current_members)

    for _, row in future_changes.iterrows():
        added = str(row["added_ticker"]).strip()
        removed = str(row["removed_ticker"]).strip()

        # Undo addition: if it was added after our target date, it shouldn't be in our set
        if added and added != "nan":
            members.discard(added)

        # Undo removal: if it was removed after our target date, it should still be in our set
        if removed and removed != "nan":
            members.add(removed)

    return members


def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/reconstruct_constituents.py <YYYY-MM-DD>")
        sys.exit(1)

    target_date = sys.argv[1]
    members = get_sp500_members(target_date)

    print(f"S&P 500 members as of {target_date}: {len(members)} companies")
    print(f"Sample tickers: {sorted(members)[:20]}")


if __name__ == "__main__":
    main()
