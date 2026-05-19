#!/usr/bin/env bash
# Issue (or renew) a Let's Encrypt certificate for the anomaly detector, then
# template it into the nginx conf and set up a renewal cron.
#
# Required environment variables:
#   ANOMALY_DOMAIN   The fully-qualified domain pointing at this host.
#   ANOMALY_EMAIL    Email passed to certbot for renewal notices.
#
# Usage:
#   ANOMALY_DOMAIN=anomaly.example.com ANOMALY_EMAIL=ops@example.com \
#     ./scripts/issue_ssl.sh [--dry-run]

set -euo pipefail

DRY_RUN=""
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN="--dry-run" ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

: "${ANOMALY_DOMAIN:?ANOMALY_DOMAIN must be set (e.g. anomaly.example.com)}"
: "${ANOMALY_EMAIL:?ANOMALY_EMAIL must be set (e.g. ops@example.com)}"

if ! command -v certbot >/dev/null 2>&1; then
    cat >&2 <<EOF
certbot is not installed. Install it first:
    Debian/Ubuntu:  sudo apt-get install -y certbot
    macOS (brew):   brew install certbot
EOF
    exit 1
fi

echo "→ Requesting certificate for ${ANOMALY_DOMAIN} ..."
certbot certonly \
    --standalone \
    --non-interactive \
    --agree-tos \
    --email "${ANOMALY_EMAIL}" \
    -d "${ANOMALY_DOMAIN}" \
    ${DRY_RUN}

if [[ -z "${DRY_RUN}" ]]; then
    LIVE_DIR="/etc/letsencrypt/live/${ANOMALY_DOMAIN}"
    [[ -f "${LIVE_DIR}/fullchain.pem" ]] || {
        echo "expected ${LIVE_DIR}/fullchain.pem to exist after certbot" >&2
        exit 1
    }

    echo "→ Templating ANOMALY_DOMAIN into nginx config ..."
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    NGINX_CONF="${SCRIPT_DIR}/../nginx/conf.d/anomaly.conf"
    if [[ -f "${NGINX_CONF}" ]]; then
        sed -i.bak "s/ANOMALY_DOMAIN/${ANOMALY_DOMAIN}/g" "${NGINX_CONF}"
        rm -f "${NGINX_CONF}.bak"
    fi

    echo "→ Installing monthly renewal cron ..."
    CRON_LINE="0 3 1 * * certbot renew --quiet --post-hook 'docker compose -f $(pwd)/docker-compose.yml exec nginx nginx -s reload || true'"
    if ! crontab -l 2>/dev/null | grep -F "certbot renew" >/dev/null; then
        ( crontab -l 2>/dev/null; echo "${CRON_LINE}" ) | crontab -
        echo "  cron installed"
    else
        echo "  cron already present, skipping"
    fi
fi

echo "✓ SSL setup complete for ${ANOMALY_DOMAIN}"
