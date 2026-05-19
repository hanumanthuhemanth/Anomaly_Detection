# Load test — anomaly-detector ingest

Simulates a customer source pushing ~1000 logs/min through
`POST /ingest`. Pass criterion: p95 latency < **100 ms** for the
`POST /ingest` endpoint over a 30-minute run.

## Prerequisites

```bash
source .venv/bin/activate
pip install locust  # already in requirements-dev.txt
```

The detector must be reachable at the URL passed via `--host`. The
`API_KEY` env var must match the configured key on the target.

## Run

Headless, 5 concurrent users at 1 batch/600 ms × 10 events = ~1000
logs/min total. Results land in `tests/load/results_stats.csv` and
`tests/load/results_failures.csv`.

```bash
export API_KEY=<the-detector's-API_KEY>
locust -f tests/load/locustfile.py \
    --host https://your.host \
    --headless -u 5 -r 5 -t 30m \
    --csv=tests/load/results
```

Interactive UI (handy when first writing the scenario):

```bash
locust -f tests/load/locustfile.py --host https://your.host
# open http://localhost:8089
```

## Pass / fail

Open `tests/load/results_stats.csv` after the run. The acceptance
criterion is:

| metric                | threshold |
|-----------------------|----------:|
| `POST /ingest` p95 ms |   < 100   |
| `POST /ingest` p99 ms |   < 250   |
| failure rate          |     0 %   |

Nginx may legitimately return 429 under burst — Locust counts those as
successful for the purpose of the failure rate (the client should
back off, which is the expected behaviour).

## Profiles

The scenario also probes `GET /health` (1/10th of the request mix) so a
backend degradation surfaces as a `/health` failure independent of the
upstream queue depth.
