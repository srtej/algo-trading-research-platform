#!/bin/bash
# =============================================================================
# setup_cron.sh — Install the daily paper-trading cron job.
#
# Replaces APScheduler with a native Linux cron job (lighter on a tiny VM).
# Run once from the VM after setup_vm.sh completes, from the paper-trading dir:
#   bash deploy/setup_cron.sh
# =============================================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
VENV_PYTHON="$PROJECT_DIR/venv/bin/python3"
LOG_FILE="/var/log/paper_trader.log"

# Ensure the log file is writable by the current user
sudo touch "$LOG_FILE"
sudo chown "$USER":"$USER" "$LOG_FILE"

echo "=============================================="
echo " Installing paper trader cron job"
echo "=============================================="

# TZ=America/New_York → Eastern Time so DST is handled automatically
# 5 16 * * 1-5         → 4:05 PM ET, Monday-Friday
# --once               → run once and exit (no APScheduler needed)
CRON_LINE="TZ=America/New_York"
CRON_CMD="5 16 * * 1-5 cd $PROJECT_DIR && $VENV_PYTHON paper_trader.py --once >> $LOG_FILE 2>&1"

if crontab -l 2>/dev/null | grep -q "paper_trader.py"; then
    echo ""
    echo "  Cron job already installed. Current crontab:"
    crontab -l | grep paper_trader
    echo "  To modify, run: crontab -e"
else
    (crontab -l 2>/dev/null; echo "$CRON_LINE"; echo "$CRON_CMD") | crontab -
    echo ""
    echo "  Cron job installed:"
    echo "    $CRON_CMD"
fi

echo ""
echo "  Log file: $LOG_FILE   (view with: tail -f $LOG_FILE)"
echo "  Verify:   crontab -l"
echo "  Test now: cd $PROJECT_DIR && $VENV_PYTHON paper_trader.py --once --dry-run"

# Verify cron daemon is running
if systemctl is-active --quiet cron 2>/dev/null || systemctl is-active --quiet crond 2>/dev/null; then
    echo "  Cron daemon is running."
else
    echo "  Starting cron daemon..."
    sudo systemctl enable cron || sudo systemctl enable crond
    sudo systemctl start cron || sudo systemctl start crond
    echo "  Cron daemon started."
fi

echo ""
echo "  Paper trader will fire at 4:05 PM ET on weekdays."
echo "=============================================="
