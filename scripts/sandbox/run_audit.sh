#!/usr/bin/env bash
# Full end-to-end sandbox audit harness — one script, one machine.
#
# Stands up a throwaway production-shaped stack in a git worktree,
# trains a baseline model, runs the 12-step smoke verification,
# optionally runs a Locust load test + a Redis-kill chaos test,
# then tears everything down and writes a markdown report.
#
# REQUIREMENTS
#   - docker + docker compose v2
#   - python3 (3.11+) on PATH
#   - a project venv at .venv/ with the trainer + locust installed
#     (created by: cd anomaly-base-model-trainer && pip install -e .[dev])
#
# USAGE
#   bash scripts/sandbox/run_audit.sh                # full ~75 min run
#   bash scripts/sandbox/run_audit.sh --no-locust    # skip the 30-min load test (~5 min total)
#   bash scripts/sandbox/run_audit.sh --no-chaos     # skip the Redis-kill test
#   bash scripts/sandbox/run_audit.sh --keep         # don't tear down on exit (poke at it manually)
#   bash scripts/sandbox/run_audit.sh --locust-time 5m
#
# OUTPUTS
#   /tmp/sandbox-audit-<timestamp>/
#     ├─ trainer/              the 7-file artifact bundle
#     ├─ locust/               CSV stats + log
#     ├─ docker-logs/          per-container log tarballs
#     └─ report.md             single markdown summary of the whole run

set -uo pipefail

# ── flags ───────────────────────────────────────────────────────────────
SKIP_LOCUST=0
SKIP_CHAOS=0
KEEP=0
WITH_FUNNEL=0
LOCUST_TIME="30m"
LOCUST_USERS=10
EPOCHS=2
FUNNEL_DAYS=3
FUNNEL_RATE=50
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-locust)    SKIP_LOCUST=1; shift;;
    --no-chaos)     SKIP_CHAOS=1; shift;;
    --keep)         KEEP=1; shift;;
    --with-funnel)  WITH_FUNNEL=1; shift;;
    --locust-time)  LOCUST_TIME="$2"; shift 2;;
    --locust-users) LOCUST_USERS="$2"; shift 2;;
    --epochs)       EPOCHS="$2"; shift 2;;
    --funnel-days)  FUNNEL_DAYS="$2"; shift 2;;
    --funnel-rate)  FUNNEL_RATE="$2"; shift 2;;
    -h|--help)
      sed -n '2,30p' "$0"; exit 0;;
    *) echo "unknown flag: $1"; exit 2;;
  esac
done

# ── paths ───────────────────────────────────────────────────────────────
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HARNESS_DIR="${REPO_ROOT}/scripts/sandbox"
TS="$(date +%Y%m%d-%H%M%S)"
RUN_DIR="/tmp/sandbox-audit-${TS}"
WORKTREE="${REPO_ROOT}-sandbox-${TS}"
BRANCH="sandbox-audit-${TS}"

mkdir -p "${RUN_DIR}"/{trainer,locust,docker-logs}
REPORT="${RUN_DIR}/report.md"

RED=$'\e[31m'; GREEN=$'\e[32m'; YELLOW=$'\e[33m'; BOLD=$'\e[1m'; RESET=$'\e[0m'
say()  { printf '%s>>%s %s\n' "$BOLD" "$RESET" "$*"; }
pass() { printf '%s[PASS]%s %s\n' "$GREEN" "$RESET" "$*"; }
fail() { printf '%s[FAIL]%s %s\n' "$RED" "$RESET" "$*"; }
skip() { printf '%s[SKIP]%s %s\n' "$YELLOW" "$RESET" "$*"; }

declare -a STEP_NAMES STEP_RESULTS
record() { STEP_NAMES+=("$1"); STEP_RESULTS+=("$2"); }

# ── teardown ────────────────────────────────────────────────────────────
teardown() {
  local rc=$?
  if [[ $KEEP -eq 1 ]]; then
    say "Keeping stack + worktree (--keep). Manual cleanup:"
    echo "    cd \"${WORKTREE}\" && docker compose -f docker-compose.yml -f \"${HARNESS_DIR}/docker-compose.sandbox.yml\" down -v"
    echo "    git -C \"${REPO_ROOT}\" worktree remove --force \"${WORKTREE}\""
    echo "    git -C \"${REPO_ROOT}\" branch -D \"${BRANCH}\""
    return
  fi
  say "Teardown"
  if [[ -d "${WORKTREE}" ]]; then
    for svc in nginx anomaly-detector redis mailhog; do
      cn=$(docker ps -a --filter "name=sandbox-${TS}.*${svc}" --format "{{.Names}}" | head -1 || true)
      [[ -n "$cn" ]] && docker logs "$cn" >"${RUN_DIR}/docker-logs/${svc}.log" 2>&1 || true
    done
    ( cd "${WORKTREE}" && docker compose \
        -f docker-compose.yml \
        -f "${HARNESS_DIR}/docker-compose.sandbox.yml" \
        down -v --remove-orphans >/dev/null 2>&1 || true )
    git -C "${REPO_ROOT}" worktree remove --force "${WORKTREE}" >/dev/null 2>&1 || true
    git -C "${REPO_ROOT}" branch -D "${BRANCH}" >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap teardown EXIT INT TERM

# ── 1. preflight ────────────────────────────────────────────────────────
say "1/12 preflight (docker, ports, resources)"
docker ps >/dev/null 2>&1 || { fail "docker daemon unreachable"; exit 1; }
for p in 8080 8443 1025 8025; do
  if lsof -i ":$p" >/dev/null 2>&1; then
    fail "port $p busy — free it (or change the sandbox overlay)"; exit 1
  fi
done
pass "docker up, ports 8080/8443/1025/8025 all free"
record "preflight" "PASS"

# ── 2. worktree ─────────────────────────────────────────────────────────
say "2/12 worktree create at ${WORKTREE}"
git -C "${REPO_ROOT}" worktree add "${WORKTREE}" -b "${BRANCH}" >/dev/null
pass "worktree ${WORKTREE}"
record "worktree" "PASS"

# ── 3. .env ─────────────────────────────────────────────────────────────
say "3/12 generate throwaway .env"
API_KEY=$(openssl rand -hex 32)
JWT_SECRET=$(openssl rand -hex 32)
# bcrypt-hash the password "test" via the project venv
ADMIN_HASH=$( "${REPO_ROOT}/.venv/bin/python" -c "
from passlib.context import CryptContext
print(CryptContext(schemes=['bcrypt'], deprecated='auto').hash('test'))
" 2>/dev/null )
[[ -n "$ADMIN_HASH" ]] || { fail "bcrypt hash failed — is .venv populated?"; exit 1; }
# Compose expands $ in env_file values; escape $ → $$.
ESCAPED_HASH="${ADMIN_HASH//\$/\$\$}"
cat > "${WORKTREE}/anomaly-detector/.env" <<EOF
ENV=dev
APP_VERSION=0.1.0-sandbox
LOG_LEVEL=INFO
DEVICE=cpu
API_KEY=${API_KEY}
ALLOWED_IPS=127.0.0.1/32,::1/128,172.16.0.0/12,10.0.0.0/8,192.168.0.0/16
TRUST_FORWARDED_FOR=true
JWT_SECRET=${JWT_SECRET}
JWT_EXPIRY_HOURS=24
ADMIN_USER=admin
ADMIN_PASSWORD_HASH=${ESCAPED_HASH}
EMAIL_HOST=mailhog
EMAIL_PORT=1025
EMAIL_USER=alerts@sandbox.test
EMAIL_PASSWORD=unused
EMAIL_TO=oncall@sandbox.test
EMAIL_USE_TLS=false
REDIS_URL=redis://redis:6379
REDIS_MAX_CONNECTIONS=50
REDIS_TIMEOUT_SEC=5.0
MODEL_DIR=/app/data/models
LOG_BUFFER_DIR=/app/data/logs
ALERT_DB_PATH=/app/data/alerts.db
HISTORY_DIR=/app/data/history
# Lowered from the production default 0.85 so the bundled
# data/sample_streams/normal_traffic.jsonl (3k events, 2 epochs) — which
# scores ERROR bursts around ~0.76 — actually trips the threshold and the
# burst flows through the full alert → email pipeline in the sandbox smoke.
# Production .env.example keeps 0.85, where a 14-day training set + weekly
# fine-tune + dynamic threshold tuning yield a properly calibrated model.
ANOMALY_THRESHOLD=0.50
ALERT_COOLDOWN_SEC=60
LOG_WINDOW_SIZE=20
FUNNEL_BUCKET_SEC=60
DYNAMIC_THRESHOLD_WINDOW_DAYS=7
RETRAIN_SCHEDULE=0 2 * * 0
RETRAIN_EPOCHS=2
RETRAIN_LR=1e-4
FUNNEL_EVENTS=page_view,add_to_cart,checkout_started,checkout_completed,purchase,signup,login,feature_used
EOF
pass ".env written (admin password = 'test')"
record ".env" "PASS"

# ── 4. compose config sanity ────────────────────────────────────────────
say "4/12 verify merged compose"
( cd "${WORKTREE}" && docker compose \
    -f docker-compose.yml \
    -f "${HARNESS_DIR}/docker-compose.sandbox.yml" \
    config -q ) && pass "compose config validates" || { fail "compose invalid"; exit 1; }
record "compose-config" "PASS"

# ── 5. build ────────────────────────────────────────────────────────────
say "5/12 docker compose build (~5 min)"
( cd "${WORKTREE}" && docker compose \
    -f docker-compose.yml \
    -f "${HARNESS_DIR}/docker-compose.sandbox.yml" \
    build >"${RUN_DIR}/build.log" 2>&1 ) || { fail "build failed (see ${RUN_DIR}/build.log)"; exit 1; }
IMG_BYTES=$(docker inspect anomaly-detector:latest --format '{{.Size}}')
IMG_GB=$(awk "BEGIN {printf \"%.2f\", ${IMG_BYTES}/1024/1024/1024}")
pass "image built (${IMG_GB} GB)"
record "build" "PASS (${IMG_GB} GB)"

# ── 6. train baseline ───────────────────────────────────────────────────
TRAIN_INPUT="$(mktemp -d)"
if [[ $WITH_FUNNEL -eq 1 ]]; then
  say "6/12 generate ${FUNNEL_DAYS}-day fixture + train log+funnel (epochs=${EPOCHS})"
  # Multi-day synthetic baseline so funnel_trainer has enough minute-buckets
  # to slide a 30-minute window AND build (weekday, hour, event) seasonality.
  "${REPO_ROOT}/.venv/bin/python" \
      "${REPO_ROOT}/anomaly-base-model-trainer/scripts/generate_sample_inputs.py" \
      --out "${TRAIN_INPUT}" \
      --days "${FUNNEL_DAYS}" \
      --rate "${FUNNEL_RATE}" \
      --seed 42 >"${RUN_DIR}/fixture.log" 2>&1 \
    || { fail "fixture generator failed (see ${RUN_DIR}/fixture.log)"; exit 1; }
  ls -la "${TRAIN_INPUT}" >>"${RUN_DIR}/fixture.log"
  "${REPO_ROOT}/.venv/bin/anomaly-trainer" train \
      --input "${TRAIN_INPUT}" \
      --output "${RUN_DIR}/trainer" \
      --run-id sandbox-v0 \
      --epochs "${EPOCHS}" \
      --batch-size 16 >"${RUN_DIR}/trainer.log" 2>&1 \
    || { fail "trainer failed (see ${RUN_DIR}/trainer.log)"; exit 1; }
else
  say "6/12 train baseline (epochs=${EPOCHS}, skip-funnel)"
  cp "${WORKTREE}/anomaly-detector/data/sample_streams/normal_traffic.jsonl" "${TRAIN_INPUT}/"
  "${REPO_ROOT}/.venv/bin/anomaly-trainer" train \
      --input "${TRAIN_INPUT}" \
      --output "${RUN_DIR}/trainer" \
      --run-id sandbox-v0 \
      --epochs "${EPOCHS}" \
      --batch-size 16 \
      --skip-funnel >"${RUN_DIR}/trainer.log" 2>&1 \
    || { fail "trainer failed (see ${RUN_DIR}/trainer.log)"; exit 1; }
fi
# Stage bundle into the detector data volume.
DATA_DIR="${WORKTREE}/data/anomaly"
mkdir -p "${DATA_DIR}/models"
cp "${RUN_DIR}/trainer/sandbox-v0/model_log_base.pt"  "${DATA_DIR}/models/"
cp "${RUN_DIR}/trainer/sandbox-v0/vocab.json"          "${DATA_DIR}/models/"
cp "${RUN_DIR}/trainer/sandbox-v0/drain3_state.bin"    "${DATA_DIR}/models/"
echo "model_log_base.pt" > "${DATA_DIR}/models/latest.txt"
echo "model_log_base.pt" > "${DATA_DIR}/models/latest_log.txt"
if [[ -f "${RUN_DIR}/trainer/sandbox-v0/model_funnel_base.pt" ]]; then
  cp "${RUN_DIR}/trainer/sandbox-v0/model_funnel_base.pt" "${DATA_DIR}/models/"
  echo "model_funnel_base.pt" > "${DATA_DIR}/models/latest_funnel.txt"
  pass "bundle copied (log + funnel) to ${DATA_DIR}/models"
  record "train" "PASS (log + funnel)"
else
  pass "bundle copied (log only) to ${DATA_DIR}/models"
  record "train" "PASS (log only)"
fi

# ── 7. up ──────────────────────────────────────────────────────────────
say "7/12 docker compose up -d"
( cd "${WORKTREE}" && docker compose \
    -f docker-compose.yml \
    -f "${HARNESS_DIR}/docker-compose.sandbox.yml" \
    up -d >>"${RUN_DIR}/build.log" 2>&1 ) || { fail "compose up failed"; exit 1; }
# Wait for /health=ok (max 60 s).
for i in $(seq 1 30); do
  if curl -fsS http://localhost:8080/health >/dev/null 2>&1; then break; fi
  sleep 2
done
curl -fsS http://localhost:8080/health | grep -q '"status":"ok"' \
  && { pass "stack up + /health=ok"; record "up" "PASS"; } \
  || { fail "/health never reached ok"; record "up" "FAIL"; exit 1; }

# ── 8. preflight script (best-effort; F4 known-misleading from host) ───
say "8/12 preflight.sh (host-side; F4: container-internal hostnames will SKIP)"
SANDBOX_DIR="${WORKTREE}" bash "${WORKTREE}/anomaly-detector/scripts/preflight.sh" \
  >"${RUN_DIR}/preflight.log" 2>&1 || true
record "preflight.sh" "PARTIAL (F4)"
pass "preflight log written"

# ── 9. smoke ───────────────────────────────────────────────────────────
say "9/12 12-step smoke (with-funnel=${WITH_FUNNEL})"
SANDBOX_DIR="${WORKTREE}" \
HTTP_PORT=8080 \
MAIL_PORT=8025 \
WITH_FUNNEL="${WITH_FUNNEL}" \
bash "${HARNESS_DIR}/smoke.sh" >"${RUN_DIR}/smoke.log" 2>&1
SMOKE_RC=$?
[[ $SMOKE_RC -eq 0 ]] && { pass "smoke PASS=12 FAIL=0"; record "smoke" "PASS"; } \
                      || { fail "smoke had failures (rc=$SMOKE_RC, see ${RUN_DIR}/smoke.log)"; record "smoke" "FAIL"; }

# ── 10. locust ─────────────────────────────────────────────────────────
if [[ $SKIP_LOCUST -eq 1 ]]; then
  skip "10/12 locust load test (--no-locust)"; record "locust" "SKIPPED"
else
  say "10/12 locust load test (${LOCUST_USERS} users, ${LOCUST_TIME})"
  API_KEY="${API_KEY}" "${REPO_ROOT}/.venv/bin/locust" \
      -f "${WORKTREE}/tests/load/locustfile.py" \
      --host=http://localhost:8080 \
      --headless -u "${LOCUST_USERS}" -r 2 -t "${LOCUST_TIME}" \
      --csv="${RUN_DIR}/locust/audit" \
      --logfile="${RUN_DIR}/locust/audit.log" \
      >"${RUN_DIR}/locust/stdout.log" 2>&1 || true
  if [[ -f "${RUN_DIR}/locust/audit_stats.csv" ]]; then
    # CSV header: Type,Name,Request Count,Failure Count,...,50%,66%,75%,
    #   80%,90%,95%,98%,99%,99.9%,99.99%,100%
    # The aggregated row has empty $1 ("Type") and "Aggregated" in $2.
    REQS=$(awk -F',' '$2=="Aggregated"{print $3}'  "${RUN_DIR}/locust/audit_stats.csv")
    FAILURES=$(awk -F',' '$2=="Aggregated"{print $4}'  "${RUN_DIR}/locust/audit_stats.csv")
    P95=$(awk -F',' '$2=="Aggregated"{print $17}' "${RUN_DIR}/locust/audit_stats.csv")
    P99=$(awk -F',' '$2=="Aggregated"{print $19}' "${RUN_DIR}/locust/audit_stats.csv")
    pass "locust: reqs=${REQS:-?} failures=${FAILURES:-?} p95_ms=${P95:-?} p99_ms=${P99:-?}"
    record "locust" "PASS (reqs=${REQS:-?} fail=${FAILURES:-?} p95=${P95:-?}ms p99=${P99:-?}ms)"
  else
    fail "locust produced no stats csv"; record "locust" "FAIL"
  fi
fi

# ── 11. chaos ──────────────────────────────────────────────────────────
if [[ $SKIP_CHAOS -eq 1 ]]; then
  skip "11/12 chaos (--no-chaos)"; record "chaos" "SKIPPED"
else
  say "11/12 chaos (Redis-kill)"
  SANDBOX_DIR="${WORKTREE}" \
  HTTP_PORT=8080 \
  bash "${HARNESS_DIR}/chaos.sh" >"${RUN_DIR}/chaos.log" 2>&1
  CHAOS_RC=$?
  [[ $CHAOS_RC -eq 0 ]] && { pass "chaos PASS"; record "chaos" "PASS"; } \
                        || { fail "chaos had failures (rc=$CHAOS_RC, see ${RUN_DIR}/chaos.log)"; record "chaos" "FAIL"; }
fi

# ── 12. report ──────────────────────────────────────────────────────────
say "12/12 writing report → ${REPORT}"
{
  echo "# Sandbox audit — ${TS}"
  echo ""
  echo "**Worktree:** \`${WORKTREE}\`"
  echo "**Branch:** \`${BRANCH}\`"
  echo "**Image size:** ${IMG_GB} GB"
  echo "**HTTP port:** 8080  •  MailHog UI: http://localhost:8025"
  echo ""
  echo "## Step results"
  echo ""
  echo "| # | Step | Result |"
  echo "|---|---|---|"
  i=1
  for n in "${!STEP_NAMES[@]}"; do
    echo "| $((i++)) | ${STEP_NAMES[$n]} | ${STEP_RESULTS[$n]} |"
  done
  echo ""
  echo "## Logs"
  echo ""
  for f in build.log trainer.log preflight.log smoke.log chaos.log; do
    [[ -f "${RUN_DIR}/$f" ]] && echo "- \`${RUN_DIR}/$f\` ($(wc -l < "${RUN_DIR}/$f") lines)"
  done
  [[ -f "${RUN_DIR}/locust/audit_stats.csv" ]] && \
    echo "- \`${RUN_DIR}/locust/audit_stats.csv\` (locust stats)"
  echo "- Container logs: \`${RUN_DIR}/docker-logs/\`"
} > "${REPORT}"
pass "report at ${REPORT}"
echo ""
cat "${REPORT}"
