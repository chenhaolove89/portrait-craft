#!/usr/bin/env bash
# Turnkey installer for Portrait Craft Oracle Cloud Telemetry Receiver (Ubuntu 22.04/24.04 ARM64 & x86_64).
#
# Usage:
#   # Option A: Public domain with automatic Let's Encrypt HTTPS via Caddy
#   sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
#     --mode caddy --domain telemetry.fuckclaude.online --storage-dir /data/portrait-craft-flywheel
#
#   # Option B: Cloudflare Tunnel (no public inbound 80/443 ports needed on Oracle Cloud)
#   sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
#     --mode tunnel --storage-dir /data/portrait-craft-flywheel

set +x
set -euo pipefail
umask 022

MODE="caddy"
DOMAIN="telemetry.fuckclaude.online"
STORAGE_DIR="/data/portrait-craft-flywheel"
PORT="8900"
MIN_FREE_GB="5"
RATE_LIMIT="30"
SKIP_FIREWALL="0"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
SOURCE_SCRIPT="${REPO_ROOT}/scripts/oracle_telemetry_receiver.py"

INSTALL_DIR="/opt/portrait-craft-telemetry"
ENV_DIR="/etc/portrait-craft-telemetry"
ENV_FILE="${ENV_DIR}/env"
SERVICE_NAME="portrait-craft-telemetry"
SERVICE_USER="pctelemetry"

usage() {
  cat <<EOF
Portrait Craft Oracle Cloud Telemetry Receiver Installer

Options:
  --mode <caddy|tunnel>     HTTPS ingress mode (default: caddy)
  --domain <fqdn>           HTTPS domain name (default: telemetry.fuckclaude.online)
  --storage-dir <path>      Event storage directory (default: ${STORAGE_DIR})
  --port <port>             Local loopback port (default: ${PORT})
  --min-free-gb <gb>        Disk free-space HTTP 507 threshold in GiB (default: ${MIN_FREE_GB})
  --rate-limit <rpm>        Max requests/min per IP (default: ${RATE_LIMIT})
  --source <file>           Path to oracle_telemetry_receiver.py (default: auto-detect)
  --skip-firewall           Do not modify local ufw/iptables rules
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --domain)
      DOMAIN="${2:?missing value for --domain}"
      shift 2
      ;;
    --storage-dir)
      STORAGE_DIR="${2:?missing value for --storage-dir}"
      shift 2
      ;;
    --port)
      PORT="${2:?missing value for --port}"
      shift 2
      ;;
    --min-free-gb)
      MIN_FREE_GB="${2:?missing value for --min-free-gb}"
      shift 2
      ;;
    --rate-limit)
      RATE_LIMIT="${2:?missing value for --rate-limit}"
      shift 2
      ;;
    --source)
      SOURCE_SCRIPT="${2:?missing value for --source}"
      shift 2
      ;;
    --skip-firewall)
      SKIP_FIREWALL="1"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${EUID}" -ne 0 ]]; then
  echo "[ERROR] Please run this installer with sudo/root privileges." >&2
  exit 1
fi

if [[ "${MODE}" != "caddy" && "${MODE}" != "tunnel" ]]; then
  echo "[ERROR] --mode must be 'caddy' or 'tunnel' (got: ${MODE})." >&2
  exit 2
fi

if [[ -z "${DOMAIN}" ]]; then
  echo "[ERROR] --domain cannot be empty." >&2
  exit 2
fi

if [[ ! -f "${SOURCE_SCRIPT}" ]]; then
  echo "[ERROR] Cannot find receiver script at: ${SOURCE_SCRIPT}" >&2
  exit 1
fi

if ! [[ "${PORT}" =~ ^[0-9]+$ ]] || (( PORT < 1024 || PORT > 65535 )); then
  echo "[ERROR] --port must be a numeric port between 1024 and 65535." >&2
  exit 2
fi

echo "==> [1/6] Ensuring system packages & service user (${SERVICE_USER})..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq python3 python3-venv python3-pip curl ca-certificates >/dev/null

if ! id -u "${SERVICE_USER}" >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin "${SERVICE_USER}"
fi

echo "==> [2/6] Checking the protected receiver configuration..."
install -d -m 0700 -o root -g root "$ENV_DIR"
args=("$ENV_FILE" "$DOMAIN" "$MODE" "$PORT" "$STORAGE_DIR" "$MIN_FREE_GB" "$RATE_LIMIT")
active="$(python3 "$SCRIPT_DIR/configure_env.py" prepare "${args[@]}")"
read -r ACTIVE_PORT ACTIVE_STORAGE_DIR <<< "$active"
chown root:root "$ENV_FILE"
chmod 0600 "$ENV_FILE"
if [[ -e "$ACTIVE_STORAGE_DIR" ]] && [[ ! -d "$ACTIVE_STORAGE_DIR" || "$(stat -c %U "$ACTIVE_STORAGE_DIR")" != "$SERVICE_USER" ]]; then
  echo "Use a dedicated directory owned by $SERVICE_USER." >&2
  exit 1
fi
install -d -m 0750 -o "$SERVICE_USER" -g "$SERVICE_USER" "$ACTIVE_STORAGE_DIR"

echo "==> [3/6] Installing receiver and protocol modules..."
install -d -m 0755 "$INSTALL_DIR/portrait_craft/core"
install -m 0644 "$SOURCE_SCRIPT" "$INSTALL_DIR/oracle_telemetry_receiver.py"
install -m 0644 "$REPO_ROOT"/backend/src/portrait_craft/core/{telemetry_contract,service_auth}.py "$INSTALL_DIR/portrait_craft/core/"
if [[ ! -x "$INSTALL_DIR/.venv/bin/python" ]]; then
  python3 -m venv "$INSTALL_DIR/.venv"
fi
"$INSTALL_DIR/.venv/bin/python" -m pip install --quiet --upgrade 'fastapi>=0.115,<1' 'uvicorn>=0.32,<1'

echo "==> [4/6] Installing the hardened systemd unit..."
sed "s|^ReadWritePaths=.*|ReadWritePaths=$ACTIVE_STORAGE_DIR|" \
  "$SCRIPT_DIR/$SERVICE_NAME.service" > "/etc/systemd/system/$SERVICE_NAME.service"

if [[ "${MODE}" == "caddy" ]]; then
  echo "==> [5/6] Installing & configuring Caddy automatic HTTPS for ${DOMAIN}..."
  if ! command -v caddy >/dev/null 2>&1; then
    apt-get install -y -qq debian-keyring debian-archive-keyring apt-transport-https gnupg >/dev/null
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
      | gpg --dearmor --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
      > /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -qq
    apt-get install -y -qq caddy >/dev/null
  fi

  python3 "$SCRIPT_DIR/configure_caddy.py" "$DOMAIN" "$ACTIVE_PORT"
  caddy validate --adapter caddyfile --config /etc/caddy/Caddyfile >/dev/null
  systemctl enable --now caddy
  systemctl reload caddy

  if [[ "${SKIP_FIREWALL}" != "1" ]]; then
    echo "    Configuring host firewall for TCP 80/443 (Oracle Ubuntu iptables/ufw)..."
    if command -v ufw >/dev/null 2>&1 && grep -qi "Status: active" <<< "$(ufw status)"; then
      ufw allow 80/tcp >/dev/null || true
      ufw allow 443/tcp >/dev/null || true
    fi
    if command -v iptables >/dev/null 2>&1; then
      for p in 80 443; do
        if ! iptables -C INPUT -p tcp --dport "${p}" -m conntrack --ctstate NEW -j ACCEPT 2>/dev/null \
          && ! iptables -C INPUT -p tcp --dport "${p}" -j ACCEPT 2>/dev/null; then
          # Oracle Cloud Ubuntu images put a catch-all REJECT rule in INPUT; insert before it.
          REJECT_LINE="$(iptables -L INPUT --line-numbers -n | awk '$2 == "REJECT" {print $1; exit}')"
          if [[ -n "${REJECT_LINE}" ]]; then
            iptables -I INPUT "${REJECT_LINE}" -p tcp --dport "${p}" -m conntrack --ctstate NEW -j ACCEPT
          else
            iptables -A INPUT -p tcp --dport "${p}" -m conntrack --ctstate NEW -j ACCEPT
          fi
        fi
      done
      if command -v netfilter-persistent >/dev/null 2>&1; then
        netfilter-persistent save >/dev/null 2>&1 || true
      fi
    fi
  fi
else
  echo "==> [5/6] Tunnel mode selected — skipping Caddy & inbound firewall changes."
  echo "    Route the tunnel to http://localhost:$ACTIVE_PORT with Host $DOMAIN."
fi

echo "==> [6/6] Restarting the receiver and checking role isolation..."
systemctl daemon-reload
systemctl enable "$SERVICE_NAME.service"
systemctl restart "$SERVICE_NAME.service"
python3 "$SCRIPT_DIR/configure_env.py" check "${args[@]}"
echo "Receiver ready for https://$DOMAIN. Verify DNS, HTTPS ingress and access controls separately."
echo "Storage: $ACTIVE_STORAGE_DIR. Secrets: $ENV_FILE (root only)."
