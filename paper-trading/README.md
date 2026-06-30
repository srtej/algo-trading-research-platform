# Paper-Trading Harness

The platform's execution module. A strategy-agnostic harness that runs a daily equity signal against an [Alpaca](https://alpaca.markets/) **paper** account: it refreshes data, asks a strategy for today's target portfolio, reconciles the account to it with real orders, logs every decision, and runs unattended on a free cloud VM with a monitoring dashboard. Paper only — no real-money execution.

It depends on a single interface, so the signal and its execution stay separate concerns:

```python
class Strategy(Protocol):
    universe: str                                          # "sp500" | "sp400" | "sp600"
    def generate_signals(self, prices) -> pd.DataFrame:    # wide 0/1 membership frame
        ...
```

Anything satisfying that contract runs without touching the harness. The bundled strategy ([`strategy_interface.py`](strategy_interface.py)) is a labelled placeholder, not a real signal — to trade a validated one, implement `generate_signals` and register it. The bias-review methodology a signal is expected to clear first lives in the [repository root](../README.md).

## What's inside

| File | Responsibility |
|------|----------------|
| [`strategy_interface.py`](strategy_interface.py) | The `Strategy` protocol + `ExampleStrategy` placeholder (a labelled, non-validated demo). |
| [`trading/alpaca_client.py`](trading/alpaca_client.py) | Broker wrapper: account, positions, market orders, SQLite order logging, multi-account credentials. |
| [`trading/executor.py`](trading/executor.py) | The rebalance engine: data refresh → signals → diff vs. current positions → sell-then-buy → log. Pure `compute_orders()` is unit-tested. |
| [`data/`](data/) | yfinance OHLCV cache + Wikipedia index-constituent scraper (both SQLite-cached). |
| [`paper_trader.py`](paper_trader.py) | APScheduler loop that fires the rebalance at 4:05 PM ET on weekdays; account registry. |
| [`dashboard/app.py`](dashboard/app.py) | Streamlit monitor: account summary, positions, recent orders, on-demand signal check. |
| [`deploy/`](deploy/) + [`DEPLOY.md`](DEPLOY.md) | Free-tier GCP e2-micro deploy: VM setup, cron, and a systemd-managed dashboard service. |
| [`tests/`](tests/) | Mocked broker tests — no API keys or network needed. |

## Design notes

- **Equal-weight, diff-based rebalancing.** `compute_orders()` is a pure function: target vs. held → sells and buys, equal-weight sizing. Sells execute before buys to free up buying power.
- **Multi-account.** Every broker call takes an `env_prefix` (`""` / `"_2"`), so two strategies can run side-by-side against separate paper accounts and databases.
- **Degrades safely.** `alpaca-py` is a lazy import; if it's missing or credentials are absent, the executor falls back to dry-run instead of crashing. Errors are logged as decisions, not swallowed.
- **Cron over a long-lived scheduler in production.** APScheduler is convenient locally; the VM deploy uses a native cron job (`--once`) — lighter and more robust on a tiny always-on VM.

## Run it locally

```bash
pip install -r requirements.txt
python3 -m pytest tests/ -q                 # mocked broker tests, no keys needed

cp .env.example .env                        # then add your Alpaca PAPER keys
python3 paper_trader.py --once --dry-run    # compute signals, submit nothing
python3 paper_trader.py --once              # place paper orders
streamlit run dashboard/app.py              # monitoring UI
```

## Deploy it (free)

See [`DEPLOY.md`](DEPLOY.md) for end-to-end setup on Google Cloud's always-free e2-micro tier: a cron-driven daily rebalance plus an auto-restarting Streamlit dashboard, at $0/month.
