# Chaos tests

Heavyweight system-level tests that bring up the production-shaped
docker compose stack and inject failures. They live outside the
detector / shared test trees so a normal `pytest` run doesn't try to
spin up containers.

## Running

```bash
CHAOS_TESTS=1 pytest tests/chaos/ -m chaos -v
```

Requires:

* Docker + `docker compose` v2 on PATH.
* `docker-compose.yml` at the monorepo root.
* `API_KEY` env var matching the detector's configured value.
* `DETECTOR_URL` (optional, defaults to `http://localhost:8000`).

The compose stack is brought up at module scope; each test runs against
the same stack. Stack is torn down (`docker compose down -v`) at the
end of the module regardless of pass/fail.

## test_redis_kill.py

* Posts 20 events to `/ingest` (baseline).
* `docker compose stop redis` (30s downtime).
* Confirms `/health` still returns 200 (status will be `degraded`).
* `docker compose start redis`.
* Waits for `/health` to recover, posts another 20 events.
* Asserts both batches were accepted.

The detector's background tasks (LogRouter, detectors, EmailSubscriber)
already wrap their main loops in try/except + sleep-backoff, so the
expected outcome is *zero process restarts* across the kill — the chaos
test enforces that invariant.
