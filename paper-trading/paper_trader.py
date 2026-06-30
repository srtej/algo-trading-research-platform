#!/usr/bin/env python3
"""
paper_trader.py — Scheduled daily rebalancer for paper trading.

A strategy-agnostic harness that fires once per weekday at 4:05 PM ET, asks a
pluggable strategy for today's target portfolio, and reconciles a live Alpaca
paper account to it. The strategy shipped here (``ExampleStrategy``) is a
labelled placeholder, not a validated alpha — see ``strategy_interface.py``.

Supports multiple independent paper accounts, each pairing a strategy with its
own Alpaca credentials and SQLite database.

  Account 1 (default): credentials ALPACA_API_KEY   / ALPACA_SECRET_KEY
  Account 2:           credentials ALPACA_API_KEY_2 / ALPACA_SECRET_KEY_2

Usage
-----
    # Run the account 1 scheduler (fires at 4:05 PM ET Mon-Fri):
    python3 paper_trader.py

    # Run account 2:
    python3 paper_trader.py --account 2

    # Run once immediately (useful for testing / cron):
    python3 paper_trader.py --once
    python3 paper_trader.py --once --dry-run
"""

import argparse
import sys
import warnings

warnings.filterwarnings("ignore")

from strategy_interface import ExampleStrategy

# ---------------------------------------------------------------------------
# Account registry — pair a strategy with an Alpaca account + database.
# Swap ExampleStrategy for a validated signal to trade for real.
# ---------------------------------------------------------------------------

ACCOUNTS = {
    "1": {
        "strategy":   ExampleStrategy(n_holdings=5, lookback=20, universe="sp500"),
        "env_prefix": "",          # ALPACA_API_KEY / ALPACA_SECRET_KEY
        "db_path":    "market_data.db",
        "trading_db": "trading_data.db",
    },
    "2": {
        "strategy":   ExampleStrategy(n_holdings=5, lookback=60, universe="sp500"),
        "env_prefix": "_2",        # ALPACA_API_KEY_2 / ALPACA_SECRET_KEY_2
        "db_path":    "market_data.db",
        "trading_db": "trading_data_2.db",
    },
}


def _label(account: dict) -> str:
    strat = account["strategy"]
    return getattr(strat, "label", strat.__class__.__name__)


# ---------------------------------------------------------------------------
# Core runner
# ---------------------------------------------------------------------------

def run_once(account: dict, dry_run: bool = False) -> dict:
    from trading.executor import run_signal_check
    return run_signal_check(
        strategy=account["strategy"],
        db_path=account["db_path"],
        trading_db_path=account["trading_db"],
        dry_run=dry_run,
        env_prefix=account["env_prefix"],
    )


def run_scheduler(account: dict) -> None:
    try:
        from apscheduler.schedulers.blocking import BlockingScheduler
    except ImportError:
        print("apscheduler not installed. Install with: pip install apscheduler")
        sys.exit(1)

    scheduler = BlockingScheduler()

    @scheduler.scheduled_job(
        "cron",
        day_of_week="mon-fri",
        hour=16,
        minute=5,
        timezone="US/Eastern",
    )
    def daily_rebalance() -> None:
        print("\n" + "=" * 60)
        print(f"Running daily rebalance — {_label(account)}")
        result = run_once(account, dry_run=False)
        print(f"Decision: {result['decision']}")
        print(f"Orders submitted: {len(result['orders_submitted'])}")

    print(f"Paper trader started — {_label(account)}")
    print("Will fire at 4:05 PM ET on weekdays (Mon-Fri).")
    print("Press Ctrl+C to stop.\n")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        print("\nPaper trader stopped.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Strategy-agnostic paper trader.")
    parser.add_argument(
        "--account",
        choices=["1", "2"],
        default="1",
        help="Which account/strategy to run (default: 1).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run signal check once and exit (instead of starting the scheduler).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute signals but do not submit orders.",
    )
    args = parser.parse_args()

    account = ACCOUNTS[args.account]
    print(f"Account {args.account}: {_label(account)}")

    if args.once:
        result = run_once(account, dry_run=args.dry_run)
        print(f"\nFinal decision: {result['decision']}")
        print(f"Target tickers: {result['target_tickers']}")
        sys.exit(0)
    else:
        run_scheduler(account)
