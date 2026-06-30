#!/bin/bash
# =============================================================================
# setup_vm.sh — One-time setup for a fresh Google Cloud e2-micro (free tier) VM.
#
# Run ONCE after SSHing into the VM, from inside the paper-trading directory:
#   bash deploy/setup_vm.sh
# =============================================================================

set -e  # Exit immediately if any command fails

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"

echo "=============================================="
echo " Paper Trader — VM Setup"
echo " Project dir: $PROJECT_DIR"
echo "=============================================="

# --- 1. System packages ---
echo ""
echo "[1/5] Installing system packages..."
sudo apt-get update -q
sudo apt-get install -y -q \
    python3 \
    python3-pip \
    python3-venv \
    git \
    screen \
    sqlite3 \
    curl

echo "  Python version: $(python3 --version)"

cd "$PROJECT_DIR"

# --- 2. Python virtual environment + dependencies ---
echo ""
echo "[2/5] Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

echo "  Installing Python packages from requirements.txt..."
pip install --upgrade pip -q
pip install -r requirements.txt -q
echo "  Packages installed."

# --- 3. .env file ---
echo ""
echo "[3/5] Checking for .env file..."
if [ -f ".env" ]; then
    echo "  .env file already exists — skipping."
else
    echo "  Creating .env from template..."
    cp .env.example .env
    echo ""
    echo "  *** ACTION REQUIRED ***"
    echo "  Edit .env and fill in your Alpaca PAPER trading credentials:"
    echo "    nano $PROJECT_DIR/.env"
    echo "  Get your keys from: https://app.alpaca.markets/paper/dashboard/overview"
fi

# --- 4. Download market data ---
echo ""
echo "[4/5] Downloading S&P 500 market data (this takes ~10-15 minutes)..."
source venv/bin/activate
python3 -c "
from data.index_tickers import get_index_tickers
from data.fetcher import fetch_tickers_bulk
print('Fetching S&P 500 ticker list...')
tickers = get_index_tickers('sp500')
print(f'Found {len(tickers)} tickers. Downloading daily prices...')
fetch_tickers_bulk(tickers, 'market_data.db', '1d')
print('Market data download complete.')
" 2>&1 | tee /tmp/data_download.log
echo "  Market data ready."

# --- 5. Verify setup ---
echo ""
echo "[5/5] Verifying setup..."
python3 paper_trader.py --once --dry-run
echo ""
echo "=============================================="
echo " Setup complete!"
echo ""
echo " Next steps:"
echo "   1. Set up the daily cron job:      bash deploy/setup_cron.sh"
echo "   2. Install the dashboard service:  bash deploy/install_dashboard_service.sh"
echo "=============================================="
