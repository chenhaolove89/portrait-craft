#!/usr/bin/env bash
# Turnkey installer for Portrait Craft Oracle Cloud Telemetry Receiver (Ubuntu 22.04/24.04 ARM64 & x86_64).
#
# Usage:
#   # Option A: Public domain with automatic Let's Encrypt HTTPS via Caddy
#   sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
#     --mode caddy --domain telemetry.yourdomain.com --storage-dir /data/portrait-craft-flywheel
#
#   # Option B: Cloudflare Tunnel (no public inbound 80/443 ports needed on Oracle Cloud)
#   sudo bash deploy/oracle-telemetry/install_oracle_telemetry.sh \
#     --mode tunnel --storage-dir /data/portrait-craft-flywheel

set -euo pipefail

MODE="caddy"
DOMAIN=""
STORAGE_DIR="/data/portrait-craft-flywheel"
PORT="8900"
MIN_FREE_GB="5"
MAX_BUNDLE_MB="35"
RATE_LIMIT="60"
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
  --domain <fqdn>           HTTPS domain name (required when --mode caddy)
  --storage-dir <path>      Dataset storage directory (default: ${STORAGE_DIR})
  --port <port>             Local loopback port (default: ${PORT})
  --min-free-gb <gb>        Disk free-space HTTP 507 threshold in GiB (default: ${MIN_FREE_GB})
  --max-bundle-mb <mb>      Max single upload bundle size in MiB (default: ${MAX_BUNDLE_MB})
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
    --max-bundle-mb)
      MAX_BUNDLE_MB="${2:?missing value for --max-bundle-mb}"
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

if [[ "${MODE}" == "caddy" && -z "${DOMAIN}" ]]; then
  echo "[ERROR] --domain is required when --mode caddy is selected." >&2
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

echo "==> [2/6] Installing receiver code & isolated Python virtualenv in ${INSTALL_DIR}..."
install -d -m 0755 "${INSTALL_DIR}"
install -m 0644 "${SOURCE_SCRIPT}" "${INSTALL_DIR}/oracle_telemetry_receiver.py"
install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_USER}" "${STORAGE_DIR}"

if command -v uv >/dev/null 2>&1; then
  uv venv --allow-existing "${INSTALL_DIR}/.venv" >/dev/null
  uv pip install --python "${INSTALL_DIR}/.venv/bin/python" --upgrade fastapi uvicorn python-multipart >/dev/null
else
  if [[ ! -x "${INSTALL_DIR}/.venv/bin/python" ]]; then
    python3 -m venv "${INSTALL_DIR}/.venv"
  fi
  "${INSTALL_DIR}/.venv/bin/pip" install --quiet --upgrade pip fastapi uvicorn python-multipart
fi
chown -R root:"${SERVICE_USER}" "${INSTALL_DIR}"

echo "==> [3/6] Configuring environment & split Bearer tokens in ${ENV_FILE}..."
install -d -m 0750 -o root -g "${SERVICE_USER}" "${ENV_DIR}"
if [[ -f "${ENV_FILE}" ]]; then
  echo "    Existing ${ENV_FILE} detected — preserving existing tokens."
else
  INGEST_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(36))')"
  ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(36))')"
  cat > "${ENV_FILE}" <<EOF
# Managed by install_oracle_telemetry.sh
ORACLE_TELEMETRY_HOST=127.0.0.1
ORACLE_TELEMETRY_PORT=${PORT}
ORACLE_TELEMETRY_STORAGE_DIR=${STORAGE_DIR}
ORACLE_TELEMETRY_INGEST_TOKEN=${INGEST_TOKEN}
ORACLE_TELEMETRY_ADMIN_TOKEN=${ADMIN_TOKEN}
ORACLE_TELEMETRY_MIN_FREE_GB=${MIN_FREE_GB}
ORACLE_TELEMETRY_MAX_BUNDLE_MB=${MAX_BUNDLE_MB}
ORACLE_TELEMETRY_RATE_LIMIT_PER_MIN=${RATE_LIMIT}
EOF
  chown root:"${SERVICE_USER}" "${ENV_FILE}"
  chmod 0640 "${ENV_FILE}"
  echo "    Generated fresh split INGEST & ADMIN tokens in ${ENV_FILE} (mode 0640)."
fi

# Read active storage dir & port from ENV_FILE so upgrades remain consistent
# shellcheck disable=SC1090
source "${ENV_FILE}"
ACTIVE_STORAGE_DIR="${ORACLE_TELEMETRY_STORAGE_DIR:-${STORAGE_DIR}}"
ACTIVE_PORT="${ORACLE_TELEMETRY_PORT:-${PORT}}"
install -d -m 0750 -o "${SERVICE_USER}" -g "${SERVICE_USER}" "${ACTIVE_STORAGE_DIR}"

echo "==> [4/6] Installing hardened systemd unit (${SERVICE_NAME}.service)..."
cat > "/etc/systemd/system/${SERVICE_NAME}.service" <<EOF
[Unit]
Description=Portrait Craft Oracle Telemetry & Dataset Flywheel Receiver
Documentation=https://github.com/chenhaolove89/portrait-craft
After=network-online.target local-fs.target
Wants=network-online.target

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_USER}
WorkingDirectory=${INSTALL_DIR}
EnvironmentFile=${ENV_FILE}
ExecStart=${INSTALL_DIR}/.venv/bin/python ${INSTALL_DIR}/oracle_telemetry_receiver.py
Restart=on-failure
RestartSec=3s
TimeoutStopSec=15s

NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ProtectKernelTunables=true
ProtectKernelModules=true
ProtectControlGroups=true
RestrictSUIDSGID=true
LockPersonality=true
ReadWritePaths=${ACTIVE_STORAGE_DIR}

MemoryMax=512M
TasksMax=64
LimitNOFILE=4096

StandardOutput=journal
StandardError=journal
SyslogIdentifier=${SERVICE_NAME}

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now "${SERVICE_NAME}.service"
systemctl restart "${SERVICE_NAME}.service"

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

  install -d -m 0755 -o caddy -g caddy /var/log/caddy
  install -d -m 0755 /etc/caddy/conf.d

  # Ensure main /etc/caddy/Caddyfile imports /etc/caddy/conf.d/*.caddy
  if [[ ! -f /etc/caddy/Caddyfile ]] || ! grep -q 'import /etc/caddy/conf.d/\*.caddy' /etc/caddy/Caddyfile; then
    if [[ -f /etc/caddy/Caddyfile ]] && [[ ! -f /etc/caddy/Caddyfile.pre-portrait-craft.bak ]]; then
      cp /etc/caddy/Caddyfile /etc/caddy/Caddyfile.pre-portrait-craft.bak
    fi
    cat > /etc/caddy/Caddyfile <<'EOF'
# Portrait Craft managed Caddyfile entrypoint
import /etc/caddy/conf.d/*.caddy
EOF
  fi

  cat > /etc/caddy/conf.d/portrait-craft-telemetry.caddy <<EOF
${DOMAIN} {
	encode zstd gzip

	request_body {
		max_size 40MB
	}

	header {
		-Server
		X-Content-Type-Options "nosniff"
		X-Frame-Options "DENY"
		Referrer-Policy "no-referrer"
		Strict-Transport-Security "max-age=31536000; includeSubDomains"
	}

	@telemetry_api path /v1/telemetry/health /v1/telemetry/ingest /v1/telemetry/stats
	handle @telemetry_api {
		reverse_proxy 127.0.0.1:${ACTIVE_PORT} {
			header_up X-Real-IP {remote_host}
			transport http {
				dial_timeout 5s
				response_header_timeout 45s
			}
		}
	}

	handle {
		respond "Not Found" 404
	}

	log {
		output file /var/log/caddy/portrait-craft-telemetry.access.log {
			roll_size 50mb
			roll_keep 5
			roll_keep_for 336h
		}
		format json
	}
}
EOF

  caddy validate --config /etc/caddy/Caddyfile >/dev/null
  systemctl enable --now caddy
  systemctl reload caddy

  if [[ "${SKIP_FIREWALL}" != "1" ]]; then
    echo "    Configuring host firewall for TCP 80/443 (Oracle Ubuntu iptables/ufw)..."
    if command -v ufw >/dev/null 2>&1 && ufw status | grep -qi "Status: active"; then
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
  echo "    Point your Cloudflare Tunnel hostname to: http://127.0.0.1:${ACTIVE_PORT}"
fi

echo "==> [6/6] Running loopback self-checks (auth isolation & liveness)..."
READY="0"
for _ in $(seq 1 20); do
  if curl -sS -o /dev/null "http://127.0.0.1:${ACTIVE_PORT}/v1/telemetry/health"; then
    READY="1"
    break
  fi
  sleep 0.5
done

if [[ "${READY}" != "1" ]]; then
  echo "[ERROR] Receiver failed to respond on 127.0.0.1:${ACTIVE_PORT}. Check logs:" >&2
  journalctl -u "${SERVICE_NAME}" -n 40 --no-pager >&2
  exit 1
fi

NOAUTH_CODE="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:${ACTIVE_PORT}/v1/telemetry/health")"
INGEST_HEALTH_CODE="$(curl -s -o /dev/null -w '%{http_code}' \
  -H "Authorization: Bearer ${ORACLE_TELEMETRY_INGEST_TOKEN:-${ORACLE_TELEMETRY_TOKEN:-}}" \
  "http://127.0.0.1:${ACTIVE_PORT}/v1/telemetry/health")"
INGEST_STATS_CODE="$(curl -s -o /dev/null -w '%{http_code}' \
  -H "Authorization: Bearer ${ORACLE_TELEMETRY_INGEST_TOKEN:-${ORACLE_TELEMETRY_TOKEN:-}}" \
  "http://127.0.0.1:${ACTIVE_PORT}/v1/telemetry/stats")"
ADMIN_STATS_CODE="$(curl -s -o /dev/null -w '%{http_code}' \
  -H "Authorization: Bearer ${ORACLE_TELEMETRY_ADMIN_TOKEN:-${ORACLE_TELEMETRY_TOKEN:-}}" \
  "http://127.0.0.1:${ACTIVE_PORT}/v1/telemetry/stats")"

echo "    Self-check results:"
echo "      - Unauthenticated /health -> HTTP ${NOAUTH_CODE} (expected 401)"
echo "      - INGEST token    /health -> HTTP ${INGEST_HEALTH_CODE} (expected 200)"
echo "      - INGEST token    /stats  -> HTTP ${INGEST_STATS_CODE} (expected 403)"
echo "      - ADMIN token     /stats  -> HTTP ${ADMIN_STATS_CODE} (expected 200)"

if [[ "${NOAUTH_CODE}" != "401" || "${INGEST_HEALTH_CODE}" != "200" || "${ADMIN_STATS_CODE}" != "200" ]]; then
  echo "[ERROR] Unexpected auth check status. Please inspect ${ENV_FILE} and journalctl -u ${SERVICE_NAME}." >&2
  exit 1
fi

echo ""
echo "========================================================================"
echo " Portrait Craft Oracle Telemetry Receiver is LIVE!"
echo "========================================================================"
if [[ "${MODE}" == "caddy" ]]; then
  echo " Public HTTPS Endpoint : https://${DOMAIN}"
  echo " OCI VCN Reminder      : Ensure TCP 80 & 443 Ingress Rules are open in OCI Console."
else
  echo " Local Origin          : http://127.0.0.1:${ACTIVE_PORT}"
  echo " Next Step             : Route your Cloudflare Tunnel public hostname to the origin above."
fi
echo " Storage Directory     : ${ACTIVE_STORAGE_DIR}"
echo " Secrets File          : ${ENV_FILE} (root:${SERVICE_USER}, chmod 0640)"
echo ""
echo " View generated tokens safely:"
echo "   sudo grep -E '^ORACLE_TELEMETRY_(INGEST|ADMIN)_TOKEN=' ${ENV_FILE}"
echo ""
echo " Check live dataset stats (admin):"
echo "   sudo bash -c 'source ${ENV_FILE} && curl -sS -H \"Authorization: Bearer \$ORACLE_TELEMETRY_ADMIN_TOKEN\" http://127.0.0.1:${ACTIVE_PORT}/v1/telemetry/stats | python3 -m json.tool'"
echo "========================================================================"
