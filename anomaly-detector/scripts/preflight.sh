#!/usr/bin/env bash
# Pre-deployment checklist runner for anomaly-detector.
#
# Verifies every external prerequisite is in place BEFORE running
# `docker compose up -d`. Each check prints a PASS/FAIL line; the
# script exits 0 only when every check passed.
#
# Usage:
#     bash anomaly-detector/scripts/preflight.sh
#
# Expects to run from the monorepo root OR from anomaly-detector/.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DETECTOR_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${DETECTOR_DIR}/.." && pwd)"

# ── Reporting helpers ───────────────────────────────────────────────────
FAILURES=0
PASS_COUNT=0
SKIP_COUNT=0
RED=$'\e[31m'
GREEN=$'\e[32m'
YELLOW=$'\e[33m'
BOLD=$'\e[1m'
RESET=$'\e[0m'

pass() {
    printf '%s[PASS]%s %s\n' "$GREEN" "$RESET" "$1"
    PASS_COUNT=$((PASS_COUNT + 1))
}

fail() {
    printf '%s[FAIL]%s %s\n' "$RED" "$RESET" "$1"
    FAILURES=$((FAILURES + 1))
}

skip() {
    printf '%s[SKIP]%s %s\n' "$YELLOW" "$RESET" "$1"
    SKIP_COUNT=$((SKIP_COUNT + 1))
}

section() {
    printf '\n%s── %s ──%s\n' "$BOLD" "$1" "$RESET"
}

# ── 1. .env file ────────────────────────────────────────────────────────
section ".env file"

ENV_FILE=""
for candidate in "$REPO_ROOT/.env" "$DETECTOR_DIR/.env"; do
    if [[ -f "$candidate" ]]; then
        ENV_FILE="$candidate"
        break
    fi
done

if [[ -z "$ENV_FILE" ]]; then
    fail ".env not found at $REPO_ROOT/.env or $DETECTOR_DIR/.env"
else
    pass ".env present at $ENV_FILE"
    # shellcheck disable=SC1090
    set -o allexport
    if ! source "$ENV_FILE" >/dev/null 2>&1; then
        fail ".env failed to parse with bash source"
    else
        pass ".env parses without error"
    fi
    set +o allexport
fi

REQUIRED_VARS=(
    API_KEY
    JWT_SECRET
    ADMIN_USER
    ADMIN_PASSWORD_HASH
    EMAIL_HOST
    EMAIL_USER
    EMAIL_PASSWORD
    EMAIL_TO
)
for var in "${REQUIRED_VARS[@]}"; do
    if [[ -z "${!var:-}" ]]; then
        fail "env var $var is missing or empty"
    else
        pass "env var $var is set"
    fi
done

# ── 2. Data directory writable ──────────────────────────────────────────
section "data directory"

DATA_DIR="${DATA_DIR:-$DETECTOR_DIR/data}"
if [[ ! -d "$DATA_DIR" ]]; then
    if mkdir -p "$DATA_DIR" 2>/dev/null; then
        pass "data dir created at $DATA_DIR"
    else
        fail "data dir missing and cannot be created at $DATA_DIR"
    fi
else
    pass "data dir exists at $DATA_DIR"
fi

PROBE="$DATA_DIR/.preflight_probe"
if : >"$PROBE" 2>/dev/null; then
    rm -f "$PROBE"
    pass "data dir is writable"
else
    fail "data dir is NOT writable: $DATA_DIR"
fi

# ── 3. SSL cert files ──────────────────────────────────────────────────
section "SSL certificates"

SSL_LIVE_ROOT="${SSL_LIVE_ROOT:-$REPO_ROOT/letsencrypt/live}"
if [[ ! -d "$SSL_LIVE_ROOT" ]]; then
    skip "no SSL_LIVE_ROOT at $SSL_LIVE_ROOT (run scripts/issue_ssl.sh first)"
else
    found_cert=0
    while IFS= read -r dir; do
        domain=$(basename "$dir")
        if [[ -f "$dir/fullchain.pem" && -f "$dir/privkey.pem" ]]; then
            pass "cert + key present for $domain"
            found_cert=1
        else
            fail "missing fullchain.pem or privkey.pem for $domain"
        fi
    done < <(find "$SSL_LIVE_ROOT" -mindepth 1 -maxdepth 1 -type d)
    if [[ $found_cert -eq 0 ]]; then
        fail "no cert directories under $SSL_LIVE_ROOT"
    fi
fi

# ── 4. Redis reachability ──────────────────────────────────────────────
section "Redis reachability"

REDIS_URL_VALUE="${REDIS_URL:-redis://localhost:6379}"
REDIS_HOST=$(printf '%s' "$REDIS_URL_VALUE" | sed -E 's#^redis://([^:/]+).*#\1#')
REDIS_PORT=$(printf '%s' "$REDIS_URL_VALUE" | sed -E 's#^redis://[^:]+:([0-9]+).*#\1#')
[[ "$REDIS_PORT" =~ ^[0-9]+$ ]] || REDIS_PORT=6379

# Detect docker-compose-internal hostnames (bare word, no dots, not an IP).
# Those only resolve from inside the compose network; the operator's host
# cannot probe them. Skip cleanly with a clear message instead of FAILing.
if [[ "$REDIS_HOST" =~ ^[A-Za-z][A-Za-z0-9_-]*$ && ! "$REDIS_HOST" =~ \. ]] \
   && [[ "$REDIS_HOST" != "localhost" ]]; then
    skip "Redis host '$REDIS_HOST' looks docker-compose-internal — host-side probe skipped (will be verified via /health once the stack is up)"
elif command -v redis-cli >/dev/null 2>&1; then
    if redis-cli -h "$REDIS_HOST" -p "$REDIS_PORT" ping 2>/dev/null | grep -q PONG; then
        pass "Redis PING at $REDIS_HOST:$REDIS_PORT"
    else
        fail "Redis did not respond to PING at $REDIS_HOST:$REDIS_PORT"
    fi
elif command -v nc >/dev/null 2>&1; then
    if nc -z -w 2 "$REDIS_HOST" "$REDIS_PORT" 2>/dev/null; then
        pass "Redis port open at $REDIS_HOST:$REDIS_PORT (nc; install redis-cli for PING)"
    else
        fail "Redis port closed at $REDIS_HOST:$REDIS_PORT"
    fi
else
    skip "redis-cli + nc both missing; cannot probe Redis"
fi

# ── 5. Model directory ─────────────────────────────────────────────────
section "model directory"

MODEL_DIR_VALUE="${MODEL_DIR:-$DETECTOR_DIR/data/models}"
# When MODEL_DIR is a container-internal path (starts with /app/), it won't
# exist on the operator's host — that's expected for docker-compose deploys.
# Skip rather than FAILing.
if [[ "$MODEL_DIR_VALUE" == /app/* ]]; then
    skip "model_dir '$MODEL_DIR_VALUE' is container-internal — host-side probe skipped (the detector verifies it at startup)"
elif [[ ! -d "$MODEL_DIR_VALUE" ]]; then
    fail "model_dir missing at $MODEL_DIR_VALUE"
else
    LATEST_PTR="$MODEL_DIR_VALUE/latest.txt"
    pt_count=$(find "$MODEL_DIR_VALUE" -maxdepth 1 -type f -name '*.pt' 2>/dev/null | wc -l | tr -d ' ')
    if [[ -f "$LATEST_PTR" ]]; then
        latest_name=$(tr -d '[:space:]' <"$LATEST_PTR")
        if [[ -n "$latest_name" && -f "$MODEL_DIR_VALUE/$latest_name" ]]; then
            pass "model_dir contains latest.txt → $latest_name"
        else
            fail "latest.txt at $LATEST_PTR points to missing file $latest_name"
        fi
    elif [[ "$pt_count" -gt 0 ]]; then
        skip "model_dir has $pt_count .pt files but no latest.txt — detector will run in fallback"
    else
        skip "no models on disk — detector will run in statistical-fallback mode"
    fi
fi

# ── 6. SMTP login ──────────────────────────────────────────────────────
section "SMTP login"

if [[ -z "${EMAIL_HOST:-}" || -z "${EMAIL_USER:-}" || -z "${EMAIL_PASSWORD:-}" ]]; then
    skip "EMAIL_* env vars missing — cannot probe"
elif [[ "$EMAIL_HOST" =~ ^[A-Za-z][A-Za-z0-9_-]*$ && ! "$EMAIL_HOST" =~ \. ]] \
     && [[ "$EMAIL_HOST" != "localhost" ]]; then
    # Bare-word hostname → docker-compose-internal (e.g. 'mailhog'). Skip
    # the probe with a clear message; SMTP will be verified by the detector
    # itself on the first alert send (see EmailAlerter.send).
    skip "SMTP host '$EMAIL_HOST' looks docker-compose-internal — host-side probe skipped (verified by detector on first alert)"
elif ! command -v python3 >/dev/null 2>&1; then
    skip "python3 not on PATH — cannot probe SMTP"
else
    if EMAIL_HOST="$EMAIL_HOST" \
       EMAIL_PORT="${EMAIL_PORT:-587}" \
       EMAIL_USER="$EMAIL_USER" \
       EMAIL_PASSWORD="$EMAIL_PASSWORD" \
       EMAIL_USE_TLS="${EMAIL_USE_TLS:-true}" \
       python3 - <<'PY' 2>/dev/null; then
import os
import smtplib

host = os.environ["EMAIL_HOST"]
port = int(os.environ.get("EMAIL_PORT", "587"))
user = os.environ["EMAIL_USER"]
password = os.environ["EMAIL_PASSWORD"]
use_tls = os.environ.get("EMAIL_USE_TLS", "true").lower() in {"true", "1", "yes"}

try:
    with smtplib.SMTP(host, port, timeout=10) as smtp:
        smtp.ehlo()
        if use_tls:
            smtp.starttls()
            smtp.ehlo()
        smtp.login(user, password)
except Exception as exc:
    raise SystemExit(f"SMTP login failed: {exc}")
PY
        pass "SMTP login succeeded at $EMAIL_HOST"
    else
        fail "SMTP login failed at $EMAIL_HOST — check credentials + network"
    fi
fi

# ── Summary ────────────────────────────────────────────────────────────
section "summary"
printf '%spass:%s %d  %sfail:%s %d  %sskip:%s %d\n' \
    "$GREEN" "$RESET" "$PASS_COUNT" \
    "$RED" "$RESET" "$FAILURES" \
    "$YELLOW" "$RESET" "$SKIP_COUNT"

if [[ "$FAILURES" -gt 0 ]]; then
    printf '%s[ABORT]%s preflight failed — fix the above before deploying.\n' "$RED" "$RESET"
    exit 1
fi
printf '%s[OK]%s preflight passed — safe to deploy.\n' "$GREEN" "$RESET"
exit 0
