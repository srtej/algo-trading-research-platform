"""
Tests for the paper-trading harness: compute_orders, alpaca_client, executor,
and the example strategy. All Alpaca API calls are mocked — no real API calls,
no credentials, and no network required.
"""

import sqlite3
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from strategy_interface import ExampleStrategy, Strategy
from trading.executor import (
    compute_orders,
    run_signal_check,
    _log_decision,
    _init_execution_log,
)


# ---------------------------------------------------------------------------
# compute_orders tests
# ---------------------------------------------------------------------------

class TestComputeOrders:
    def test_new_buys_generated(self):
        result = compute_orders(
            target_tickers=["AAPL", "MSFT", "GOOG", "AMZN", "META"],
            held_tickers=[],
            portfolio_value=100_000,
            current_prices={"AAPL": 150, "MSFT": 300, "GOOG": 100, "AMZN": 200, "META": 250},
        )
        assert set(result["buys"]) == {"AAPL", "MSFT", "GOOG", "AMZN", "META"}
        assert result["sells"] == []

    def test_sells_generated(self):
        result = compute_orders(
            target_tickers=["AAPL", "MSFT", "GOOG", "AMZN", "META"],
            held_tickers=["AAPL", "MSFT", "GOOG", "AMZN", "TSLA"],
            portfolio_value=100_000,
            current_prices={"AAPL": 150, "MSFT": 300, "GOOG": 100, "AMZN": 200, "META": 250},
        )
        assert "TSLA" in result["sells"]
        assert "META" in result["buys"]
        assert "AAPL" not in result["sells"]

    def test_no_change_no_orders(self):
        tickers = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
        result = compute_orders(
            target_tickers=tickers,
            held_tickers=tickers,
            portfolio_value=100_000,
            current_prices={t: 100.0 for t in tickers},
        )
        assert result["sells"] == []
        assert result["buys"] == []

    def test_equal_weight_allocation(self):
        portfolio_value, price = 100_000, 200.0
        target = ["AAPL", "MSFT", "GOOG", "AMZN", "META"]
        result = compute_orders(
            target_tickers=target,
            held_tickers=[],
            portfolio_value=portfolio_value,
            current_prices={t: price for t in target},
        )
        expected_qty = int((portfolio_value / len(target)) / price)
        for order in result["buy_orders"]:
            assert order["qty"] == expected_qty

    def test_zero_price_skipped(self):
        result = compute_orders(
            target_tickers=["ZERO"],
            held_tickers=[],
            portfolio_value=100_000,
            current_prices={"ZERO": 0.0},
        )
        assert result["buy_orders"] == []


# ---------------------------------------------------------------------------
# ExampleStrategy tests
# ---------------------------------------------------------------------------

class TestExampleStrategy:
    def test_satisfies_protocol(self):
        assert isinstance(ExampleStrategy(), Strategy)

    def test_signal_shape_and_holding_count(self, sample_prices):
        strat = ExampleStrategy(n_holdings=5, lookback=20)
        signals = strat.generate_signals(sample_prices)
        assert signals.shape == sample_prices.shape
        # Last row should flag exactly n_holdings names once history exists.
        assert signals.iloc[-1].sum() == 5
        # Signals are strictly 0/1.
        assert set(pd.unique(signals.values.ravel())) <= {0, 1}

    def test_empty_prices_returns_empty(self):
        strat = ExampleStrategy()
        out = strat.generate_signals(pd.DataFrame())
        assert out.empty


# ---------------------------------------------------------------------------
# Alpaca client mock tests
# ---------------------------------------------------------------------------

class TestAlpacaClientMock:
    def test_submit_order_calls_alpaca(self, temp_db):
        mock_order = MagicMock()
        mock_order.id = "order-123"
        mock_order.submitted_at = "2024-01-01T16:05:00Z"
        mock_order.status = "accepted"
        mock_order.filled_avg_price = None

        mock_client = MagicMock()
        mock_client.submit_order.return_value = mock_order

        with patch("trading.alpaca_client._alpaca_available", True), \
             patch("trading.alpaca_client.TradingClient", return_value=mock_client), \
             patch("trading.alpaca_client._get_credentials", return_value=("key", "secret")):
            from trading.alpaca_client import submit_order
            result = submit_order("AAPL", 10, "buy", temp_db)

        assert mock_client.submit_order.called
        assert result["ticker"] == "AAPL"
        assert result["side"] == "buy"

    def test_get_account_returns_dict(self):
        mock_account = MagicMock()
        mock_account.cash = "50000.00"
        mock_account.portfolio_value = "100000.00"
        mock_account.buying_power = "50000.00"
        mock_account.equity = "100000.00"
        mock_account.status = "ACTIVE"

        mock_client = MagicMock()
        mock_client.get_account.return_value = mock_account

        with patch("trading.alpaca_client._alpaca_available", True), \
             patch("trading.alpaca_client.TradingClient", return_value=mock_client), \
             patch("trading.alpaca_client._get_credentials", return_value=("key", "secret")):
            from trading.alpaca_client import get_account
            info = get_account()

        assert "cash" in info
        assert "portfolio_value" in info
        assert "status" in info


# ---------------------------------------------------------------------------
# Execution log tests
# ---------------------------------------------------------------------------

class TestExecutionLog:
    def test_log_written_to_db(self, temp_db):
        with sqlite3.connect(temp_db) as conn:
            _init_execution_log(conn)
            _log_decision(
                conn,
                target=["AAPL", "MSFT"],
                held=["TSLA"],
                sells=["TSLA"],
                buys=["AAPL", "MSFT"],
                decision="SELL 1 | BUY 2",
                notes="test entry",
            )

        with sqlite3.connect(temp_db) as conn:
            df = pd.read_sql("SELECT * FROM execution_log", conn)

        assert len(df) == 1
        assert "AAPL" in df.iloc[0]["target_tickers"]
        assert df.iloc[0]["decision"] == "SELL 1 | BUY 2"

    def test_multiple_logs_accumulate(self, temp_db):
        with sqlite3.connect(temp_db) as conn:
            _init_execution_log(conn)
            for i in range(3):
                _log_decision(conn, [f"T{i}"], [], [], [f"T{i}"], f"BUY {i}", "")

        with sqlite3.connect(temp_db) as conn:
            df = pd.read_sql("SELECT * FROM execution_log", conn)

        assert len(df) == 3


# ---------------------------------------------------------------------------
# run_signal_check integration (mocked data + injected strategy)
# ---------------------------------------------------------------------------

class TestRunSignalCheck:
    def test_dry_run_returns_target_tickers(self, temp_db, sample_prices):
        """
        Dry-run should generate targets from the injected strategy and return
        without calling Alpaca.
        """
        tickers = list(sample_prices.columns)

        with patch("trading.executor.get_index_tickers", return_value=tickers), \
             patch("trading.executor.fetch_tickers_bulk", return_value={"success": len(tickers)}), \
             patch("trading.executor.get_prices", return_value=sample_prices):

            result = run_signal_check(
                strategy=ExampleStrategy(n_holdings=5, lookback=20),
                db_path=temp_db,
                trading_db_path=temp_db,
                dry_run=True,
            )

        assert isinstance(result["target_tickers"], list)
        assert len(result["target_tickers"]) == 5
        assert result["decision"] != "ERROR"

    def test_no_price_data_returns_error(self, temp_db):
        with patch("trading.executor.get_index_tickers", return_value=["AAPL"]), \
             patch("trading.executor.fetch_tickers_bulk", return_value={}), \
             patch("trading.executor.get_prices", return_value=pd.DataFrame()):

            result = run_signal_check(
                strategy=ExampleStrategy(),
                db_path=temp_db,
                trading_db_path=temp_db,
                dry_run=True,
            )

        assert result["decision"] == "ERROR"
