"""
Streamlit dashboard — Live Paper Trading monitor.

A strategy-agnostic monitoring UI for the paper-trading harness. Shows, per
Alpaca paper account: the account summary, current positions, recent logged
orders, and a button to run the daily signal check on demand (with a dry-run
toggle). It imports the broker client and executor only — no strategy/alpha
code lives here.

Run locally:
    streamlit run dashboard/app.py
"""

import sys
import warnings
from pathlib import Path

from dotenv import load_dotenv
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

# Load .env so ALPACA_API_KEY / ALPACA_SECRET_KEY are visible, and make the
# package importable when launched from the project root.
ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env")
sys.path.insert(0, str(ROOT))

from strategy_interface import ExampleStrategy
from trading.alpaca_client import get_account, get_positions, get_recent_orders
from trading.executor import run_signal_check

st.set_page_config(page_title="Paper Trading Monitor", page_icon="📈", layout="wide")

DB_PATH = str(ROOT / "market_data.db")

# Account registry — mirrors paper_trader.py. Swap ExampleStrategy for a
# validated signal to monitor a real strategy.
PAPER_ACCOUNTS = [
    {
        "id": "1",
        "label": "Account 1",
        "env_prefix": "",
        "trading_db": str(ROOT / "trading_data.db"),
        "strategy": ExampleStrategy(n_holdings=5, lookback=20, universe="sp500"),
    },
    {
        "id": "2",
        "label": "Account 2",
        "env_prefix": "_2",
        "trading_db": str(ROOT / "trading_data_2.db"),
        "strategy": ExampleStrategy(n_holdings=5, lookback=60, universe="sp500"),
    },
]


def render_account(acct: dict) -> None:
    strat = acct["strategy"]
    st.caption(f"Strategy: {getattr(strat, 'label', strat.__class__.__name__)}")

    # --- Account summary ---
    try:
        info = get_account(acct["trading_db"], env_prefix=acct["env_prefix"])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Portfolio value", f"${info['portfolio_value']:,.2f}")
        c2.metric("Cash", f"${info['cash']:,.2f}")
        c3.metric("Buying power", f"${info['buying_power']:,.2f}")
        c4.metric("Status", info["status"])
    except Exception as exc:
        st.warning(f"Could not load account (check Alpaca credentials in .env): {exc}")
        return

    # --- Positions ---
    st.subheader("Positions")
    try:
        positions = get_positions(acct["trading_db"], env_prefix=acct["env_prefix"])
        if positions:
            df = pd.DataFrame(positions)
            df["unrealized_pl"] = df["unrealized_pl"].map(lambda v: f"${v:,.2f}")
            df["market_value"] = df["market_value"].map(lambda v: f"${v:,.2f}")
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No open positions.")
    except Exception as exc:
        st.warning(f"Could not load positions: {exc}")

    # --- Recent orders (from the local SQLite log) ---
    st.subheader("Recent orders")
    orders = get_recent_orders(limit=25, db_path=acct["trading_db"])
    if orders:
        st.dataframe(pd.DataFrame(orders), use_container_width=True, hide_index=True)
    else:
        st.info("No orders logged yet.")

    # --- Run signal check on demand ---
    st.subheader("Run signal check")
    dry = st.checkbox("Dry run (compute signals, do not submit orders)", value=True, key=f"dry-{acct['id']}")
    if st.button("Run now", key=f"run-{acct['id']}"):
        with st.spinner("Running signal check…"):
            result = run_signal_check(
                strategy=strat,
                db_path=DB_PATH,
                trading_db_path=acct["trading_db"],
                dry_run=dry,
                env_prefix=acct["env_prefix"],
            )
        st.success(f"Decision: {result['decision']}")
        st.json({k: result[k] for k in ("target_tickers", "held_tickers", "sells", "buys")})


st.title("📈 Paper Trading Monitor")
st.caption(
    "Strategy-agnostic execution harness on Alpaca paper accounts. "
    "The bundled strategy is a labelled placeholder — plug in a validated signal to trade for real."
)

tabs = st.tabs([a["label"] for a in PAPER_ACCOUNTS])
for tab, acct in zip(tabs, PAPER_ACCOUNTS):
    with tab:
        render_account(acct)
