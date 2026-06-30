# Google Cloud Deployment Guide — Paper-Trading Harness

**Cost: $0/month** — runs on Google's Always-Free e2-micro VM tier
**Time to complete: ~45 minutes** (mostly waiting for the data download)

---

## What you'll have when done

| Component | Where it runs |
|-----------|---------------|
| Paper trader | Cron job on the VM — fires at 4:05 PM ET on weekdays |
| Streamlit dashboard | `http://<your-vm-ip>:8501` — always on, auto-restarts |
| SQLite databases | On the VM's 30 GB disk (not in git) |

All commands below run inside the `paper-trading/` directory of the cloned repo.

---

## Step 1 — Create accounts

You'll need a Google Cloud account (free $300 credit for 90 days; the e2-micro VM is free forever after that on the Always-Free tier) and a free GitHub account. Google requires a card for identity verification but does not charge unless you manually upgrade to a paid plan.

## Step 2 — Create a GCP project

Cloud Console → project dropdown → **New Project** → name it e.g. `paper-trader` → **Create**.

## Step 3 — Create the free VM

Compute Engine → **Create Instance**:

| Setting | Value |
|---------|-------|
| Region / Zone | `us-central1` / `us-central1-a` (free-tier eligible) |
| Machine type | `e2-micro` (look for the "free tier eligible" label) |
| Boot disk | Ubuntu 22.04 LTS, 30 GB standard persistent disk |
| Firewall | Allow HTTP and HTTPS traffic |

## Step 4 — Open firewall port 8501

VPC network → Firewall → **Create Firewall Rule**: name `allow-streamlit`, Ingress, Allow, targets = all instances, source `0.0.0.0/0`, TCP port `8501`.

## Step 5 — SSH into the VM

Compute Engine → VM instances → **SSH** on your instance. Keep this terminal open for the remaining steps.

## Step 6 — Get the code onto the VM

Push the repo to GitHub from your machine (`.gitignore` already excludes `.env` and `*.db`, so credentials and local databases are never uploaded), then on the VM:

```bash
git clone https://github.com/YOUR_USERNAME/algo-trading-research.git ~/algo-trading-research
cd ~/algo-trading-research/paper-trading
```

## Step 7 — Run the setup script

```bash
bash deploy/setup_vm.sh
```

Takes ~10–20 minutes. It installs system packages, creates a venv, installs `requirements.txt`, creates `.env` from the template, downloads S&P 500 daily prices from Yahoo Finance into `market_data.db`, and runs a dry-run to verify everything works.

## Step 8 — Add your Alpaca paper keys

> Credentials are manual — never commit them.

```bash
nano .env
```

Fill in `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` (and the `_2` pair if running a second account) from **https://app.alpaca.markets** → **Paper Trading** tab → API Keys. Save with `Ctrl+O`, `Enter`, `Ctrl+X`.

## Step 9 — Install the daily cron job

```bash
bash deploy/setup_cron.sh
```

Replaces APScheduler with a native cron job that fires `paper_trader.py --once` at **4:05 PM ET, Mon–Fri**. Verify with `crontab -l`.

## Step 10 — Install the dashboard service

```bash
bash deploy/install_dashboard_service.sh
```

Installs the Streamlit dashboard as the `paper-trader-dashboard` systemd service — auto-starts on boot, auto-restarts on crash, survives SSH disconnects. The script prints the URL (`http://<your-vm-ip>:8501`).

---

## Verification checklist

```bash
# 1. Dry run (no real orders)
source venv/bin/activate && python3 paper_trader.py --once --dry-run   # expect a decision, no errors

# 2. Dashboard service is up
sudo systemctl status paper-trader-dashboard                            # expect active (running)

# 3. Cron job installed
crontab -l                                                             # expect a paper_trader.py line, 5 16 * * 1-5

# 4. After 4:05 PM ET on a weekday
tail -f /var/log/paper_trader.log                                      # expect logged decisions
```

Open `http://<your-vm-ip>:8501` — the dashboard shows one tab per configured account (summary, positions, recent orders, run-signal button).

---

## Day-to-day operations

| Task | Command |
|------|---------|
| View paper-trader logs | `tail -f /var/log/paper_trader.log` |
| Run manually (dry) | `source venv/bin/activate && python3 paper_trader.py --once --dry-run` |
| View dashboard logs | `journalctl -u paper-trader-dashboard -f` |
| Restart dashboard | `sudo systemctl restart paper-trader-dashboard` |
| Update code | `cd ~/algo-trading-research && git pull && sudo systemctl restart paper-trader-dashboard` |

---

## Keeping it free

Stay in `us-central1`/`us-east1`/`us-west1`, keep the machine at `e2-micro` with a 30 GB standard disk, and don't create a second VM. Set a budget alert under **Billing → Budgets & alerts** for peace of mind.

> The free e2-micro gets a **new external IP on each restart**. Reserve a static IP (VPC network → IP addresses, free while attached to a running VM) if you want a stable dashboard URL.

---

## Troubleshooting

- **Dashboard won't load:** confirm the Step-4 firewall rule exists, the service is `active`, and you're using `http://` (not `https://`).
- **"ALPACA_API_KEY not set":** check `.env`, then `sudo systemctl restart paper-trader-dashboard`.
- **Data download rate-limited:** Yahoo Finance throttles occasionally; wait a few minutes and re-run `bash deploy/setup_vm.sh` (it's idempotent).
- **Cron ran but no log:** `sudo touch /var/log/paper_trader.log && sudo chown $USER:$USER /var/log/paper_trader.log`.
