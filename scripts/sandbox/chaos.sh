#!/usr/bin/env bash
# Chaos: kill the sandbox redis container, verify the detector survives,
# restart redis, verify the next ingest succeeds.
#
# Required env:
#     SANDBOX_DIR     — path to worktree with .env (default: $PWD)
#     HTTP_PORT       — nginx host port (default: 8080)
#     DOWNTIME_SEC    — how long to keep redis down (default: 20)
#     REDIS_CT        — redis container name (auto-detected if unset)
set -uo pipefail

SANDBOX_DIR="${SANDBOX_DIR:-$PWD}"
HTTP_PORT="${HTTP_PORT:-8080}"
DOWNTIME_SEC="${DOWNTIME_SEC:-20}"
REDIS_CT="${REDIS_CT:-$(docker ps --filter "name=redis-1$" --format "{{.Names}}" | head -1)}"

BASE="http://localhost:${HTTP_PORT}"
ENV_FILE="${SANDBOX_DIR}/anomaly-detector/.env"

[[ -f "$ENV_FILE" ]] || { echo "✗ .env not found at $ENV_FILE"; exit 2; }
[[ -n "$REDIS_CT" ]] || { echo "✗ couldn't locate redis container"; exit 2; }

API_KEY="$(grep ^API_KEY= "$ENV_FILE" | cut -d= -f2-)"
PASS=0; FAIL=0
mark() { echo "$1 $2"; case "$1" in ✓) PASS=$((PASS+1));; ✗) FAIL=$((FAIL+1));; esac; }

_ingest() {
  local n="${1:-20}"
  python3 - "$n" "$BASE" "$API_KEY" <<'PY'
import json, sys, urllib.request, time
n, base, key = int(sys.argv[1]), sys.argv[2], sys.argv[3]
events = [{"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"), "level":"INFO",
           "service":"chaos", "message":f"chaos {i}"} for i in range(n)]
req = urllib.request.Request(f"{base}/ingest", data=json.dumps(events).encode(),
                              headers={"Content-Type":"application/json",
                                       "Authorization":f"Bearer {key}"}, method="POST")
try:
    with urllib.request.urlopen(req, timeout=5) as r:
        print(json.loads(r.read()).get("accepted", 0))
except Exception:
    print(0)
PY
}

echo "=== STEP 1: baseline ingest ==="
N=$(_ingest 20)
[[ "$N" == "20" ]] && mark ✓ "pre-kill ingest=20" || mark ✗ "pre-kill ingest=$N"

echo "=== STEP 2: docker stop $REDIS_CT ==="
docker stop "$REDIS_CT" >/dev/null

echo "=== STEP 3: /health reachable + reports degraded for ${DOWNTIME_SEC}s ==="
END=$(( $(date +%s) + DOWNTIME_SEC ))
OK=0; DEG=0; SAMP=0
while [[ $(date +%s) -lt $END ]]; do
  SAMP=$((SAMP+1))
  ST=$(curl -fsS "$BASE/health" 2>/dev/null \
       | python3 -c "import json,sys; print(json.load(sys.stdin)['status'])" 2>/dev/null || echo "X")
  case "$ST" in ok) OK=$((OK+1));; degraded) DEG=$((DEG+1));; esac
  sleep 2
done
echo "  /health samples=$SAMP ok=$OK degraded=$DEG"
[[ $DEG -ge 1 ]] && mark ✓ "/health=degraded while redis down" \
                 || mark ✗ "/health never reported degraded"

echo "=== STEP 4: docker start $REDIS_CT ==="
docker start "$REDIS_CT" >/dev/null
sleep 5

echo "=== STEP 5: post-recovery ingest (5 retries) ==="
for _ in 1 2 3 4 5; do
  N=$(_ingest 20); [[ "$N" == "20" ]] && break; sleep 2
done
[[ "$N" == "20" ]] && mark ✓ "post-recovery ingest=20" \
                  || mark ✗ "post-recovery ingest=$N"

echo "=== STEP 6: /health back to ok ==="
sleep 3
ST=$(curl -fsS "$BASE/health" | python3 -c "import json,sys; print(json.load(sys.stdin)['status'])")
[[ "$ST" == "ok" ]] && mark ✓ "/health=ok again" || mark ✗ "/health=$ST after recovery"

echo
echo "==============================================="
echo "CHAOS RESULT: PASS=$PASS  FAIL=$FAIL"
echo "==============================================="
exit "$FAIL"
