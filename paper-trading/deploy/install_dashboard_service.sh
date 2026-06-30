#!/bin/bash
# =============================================================================
# install_dashboard_service.sh — Install the Streamlit dashboard as a systemd
# service so it runs permanently and auto-starts on VM reboot.
#
# Run once from the VM after setup_vm.sh completes, from the paper-trading dir:
#   bash deploy/install_dashboard_service.sh
# =============================================================================

set -e

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SERVICE_NAME="paper-trader-dashboard"
SERVICE_FILE="/etc/systemd/system/${SERVICE_NAME}.service"
USERNAME="$USER"

echo "=============================================="
echo " Installing Streamlit dashboard as a system service"
echo "  User: $USERNAME"
echo "  Project dir: $PROJECT_DIR"
echo "=============================================="

# Substitute the username and project dir into the service template.
sed -e "s|YOUR_USERNAME|$USERNAME|g" \
    -e "s|PROJECT_DIR|$PROJECT_DIR|g" \
    "$PROJECT_DIR/deploy/dashboard.service" \
    | sudo tee "$SERVICE_FILE" > /dev/null

echo "  Service file written to: $SERVICE_FILE"

sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME"
sudo systemctl start "$SERVICE_NAME"

echo ""
echo "  Service status:"
sudo systemctl status "$SERVICE_NAME" --no-pager || true

echo ""
echo "=============================================="
echo " Dashboard is running!"
echo "  View in browser:  http://$(curl -s ifconfig.me):8501"
echo "  View logs:        journalctl -u $SERVICE_NAME -f"
echo "  Restart service:  sudo systemctl restart $SERVICE_NAME"
echo "=============================================="
