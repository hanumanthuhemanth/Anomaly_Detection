# Anomaly Detection System

An autonomous, self-hosted anomaly-detection platform for IT product
companies. Ingests application logs and user-behaviour events 24/7,
scores them with a combined **LSTM + Transformer** model trained
offline, classifies anomalies into severity tiers, emails on-call when
severity ≥ MEDIUM, and exposes a web dashboard for review, feedback,
and model management. A weekly fine-tune loop adapts the model to
each customer's traffic without retraining the base model.

```
   POST /ingest                            ┌─────────────┐
   ─────────────►  raw-logs (Redis stream)─►│ LogRouter   │
                                            └─────┬───────┘
                       ┌─ stream:system-logs  ◄───┘
                       │  stream:funnel-events ◄──┘
                       │
       ┌────── LogDetector  ──────┐    ┌── FunnelDetector ──┐
       │      window → Predictor  │    │ buckets → Predictor │
       └─────────────┬────────────┘    └──────────┬──────────┘
                     ▼                            ▼
                  Alert ────► AlertStore (Redis hot + SQLite cold)
                     │
                     ├─► Correlator ───► EmailSubscriber ─► SMTP
                     └─► Dashboard (REST + SSE + React SPA)
                                              ▲
                                              │
                  ┌── APScheduler ────────────┘
                  │   • weekly retrain (Sun 02:00 UTC)
                  │   • nightly retention (daily 03:00 UTC)
```

The full architecture, mandatory engineering rules (R1–R20), and
per-task acceptance criteria live in the implementation plan at
`/Users/hanumanthuhemanth/.claude/plans/anomaly-detection-system-warm-metcalfe.md`
and remain the canonical specification.

---

## Project layout

```
Anomaly_Detection/
├── README.md                       # this file — single source of truth
├── docker-compose.yml              # production stack: detector + redis + nginx
├── .gitlab-ci.yml                  # lint + test + build + release + scan
├── shared/                         # installable Python package consumed by
│   └── anomaly_shared/             # both the detector and the trainer
│       ├── models/                 # HybridAnomalyModel
│       ├── parser/                 # Drain3 wrapper, feature engine, vocab
│       └── schemas/                # LogEvent + helpers
├── anomaly-detector/               # the production FastAPI + React service
│   ├── Dockerfile                  # multi-stage: frontend-builder + runtime
│   ├── app/                        # FastAPI app
│   │   ├── alerting/               # email pipeline (Jinja templates + dedup)
│   │   ├── dashboard/              # JWT-gated REST routers
│   │   ├── detection/              # LogDetector, FunnelDetector, Correlator
│   │   ├── ingest/                 # POST /ingest + validator
│   │   ├── middleware/             # request id, api key, ip allowlist, errors
│   │   ├── models/                 # Predictor + ModelVersionStore + fine_tuner
│   │   ├── parser/                 # LogRouter (raw-logs → fan-out)
│   │   ├── scheduler/              # APScheduler + retrain + retention
│   │   ├── security/               # JWT + bcrypt helpers
│   │   ├── storage/                # Redis wrapper, SQLite archive, AlertStore
│   │   └── utils/                  # retry decorators
│   ├── frontend/                   # Vite + React + TS dashboard SPA
│   ├── nginx/                      # nginx.conf + conf.d/anomaly.conf
│   ├── scripts/                    # operator scripts (preflight, ssl, …)
│   └── tests/                      # detector unit + integration tests
├── anomaly-base-model-trainer/     # offline base-model training CLI
│   ├── src/                        # trainer code (anomaly-trainer entrypoint)
│   ├── scripts/                    # helper scripts (synthetic data, etc.)
│   ├── inputs/                     # operator drops baseline log files here
│   ├── outputs/                    # trainer writes artifact bundles here
│   └── tests/
└── tests/
    ├── chaos/                      # docker compose chaos tests (T8.8)
    └── load/                       # Locust scenarios (T8.7)
```

There are **no per-project READMEs** — this file is the single canonical
operator/developer document.

---

## Prerequisites

| Tool                  | Version  | Notes                                           |
|-----------------------|---------:|-------------------------------------------------|
| Python                |   3.11+  | Strict requirement (CI is 3.11)                 |
| Docker                |   24+    | Required for production install                 |
| Docker Compose v2     |   2.x+   | Bundled with recent Docker Desktop / Engine     |
| Node.js               |    20+   | Frontend dev only — production builds in Docker |
| OpenSSL               |   1.1+   | For `scripts/issue_ssl.sh`                      |
| SMTP account          |          | Gmail app password, SendGrid, Postfix, etc.     |
| Domain + DNS A record |          | For production SSL via Let's Encrypt            |

---

## Quick start (dev, no Docker)

```bash
# 1. Clone + venv
git clone <repo-url> && cd Anomaly_Detection
python3.11 -m venv .venv && source .venv/bin/activate

# 2. Install the three Python projects (editable so changes are live)
pip install -e ./shared
pip install -r anomaly-detector/requirements.txt
pip install -e ./anomaly-base-model-trainer

# 3. Frontend deps
(cd anomaly-detector/frontend && npm ci)

# 4. Minimal .env (placeholder secrets — overwrite before any prod use)
cat > anomaly-detector/.env <<'EOF'
ENV=dev
API_KEY=dev-ingest-key
JWT_SECRET=dev-jwt-secret-please-rotate
ADMIN_USER=admin
ADMIN_PASSWORD_HASH=$2b$12$replace.with.scripts.hash_password.output
EMAIL_HOST=smtp.example.test
EMAIL_USER=u
EMAIL_PASSWORD=p
EMAIL_TO=ops@example.test
REDIS_URL=redis://localhost:6379
MODEL_DIR=./data/models
LOG_BUFFER_DIR=./data/logs
ALERT_DB_PATH=./data/alerts.db
HISTORY_DIR=./data/history
FRONTEND_DIST_DIR=./frontend/dist
ALLOWED_IPS=
EOF

# 5. Generate a real password hash and update ADMIN_PASSWORD_HASH
python anomaly-detector/scripts/hash_password.py 'your-dev-password'

# 6. Start Redis (one terminal)
docker run --rm --name dev-redis -p 6379:6379 redis:7-alpine

# 7. Start the detector (another terminal)
cd anomaly-detector
uvicorn app.main:app --reload --port 8000

# 8. Start the frontend dev server (third terminal)
cd anomaly-detector/frontend
npm run dev   # then open http://localhost:5173/dashboard/login

# 9. (Optional) Push synthetic logs through ingest
python anomaly-detector/scripts/send_sample_logs.py \
    --url http://localhost:8000/ingest --api-key dev-ingest-key
```

The detector boots in **statistical-fallback mode** when no model is
present in `data/models/`. Train a model (see below) to switch to the
neural scorer.

---

## Installation (production, Docker Compose)

```bash
# 1. Clone the repo to /opt/anomaly (or wherever you keep services)
git clone <repo-url> /opt/anomaly && cd /opt/anomaly

# 2. Copy + edit env
cp anomaly-detector/.env.example anomaly-detector/.env
$EDITOR anomaly-detector/.env

# 3. Generate the admin password hash
python anomaly-detector/scripts/hash_password.py 'choose-a-strong-password'
# → copy the printed $2b$… string into ADMIN_PASSWORD_HASH

# 4. Issue an SSL cert (Let's Encrypt via certbot)
sudo bash anomaly-detector/scripts/issue_ssl.sh anomaly.example.com ops@example.com

# 5. Run the preflight checklist
bash anomaly-detector/scripts/preflight.sh   # must exit 0

# 6. Bring up the stack
docker compose up -d

# 7. Tail logs to confirm a clean startup
docker compose logs -f anomaly-detector | head -50
```

Once `/health` returns `{"status":"ok"}` the dashboard is reachable
at `https://anomaly.example.com/dashboard/login`.

---

## Generating sample logs

For development without real traffic:

```bash
# 1. Generate ~3000 lines of baseline INFO + WARN traffic
python anomaly-base-model-trainer/scripts/generate_sample_inputs.py \
    --output anomaly-base-model-trainer/inputs/baseline \
    --hours 24 \
    --rate 100

# 2. Send a curated 'normal' stream into a running detector
python anomaly-detector/scripts/send_sample_logs.py \
    --url http://localhost:8000/ingest \
    --api-key "$API_KEY" \
    --file anomaly-detector/data/sample_streams/normal_traffic.jsonl

# 3. Send the burst — should trigger an alert
python anomaly-detector/scripts/send_sample_logs.py \
    --url http://localhost:8000/ingest \
    --api-key "$API_KEY" \
    --file anomaly-detector/data/sample_streams/anomaly_burst.jsonl
```

---

## Training the base model

The trainer is a separate project — the detector intentionally does NOT
import from `anomaly-base-model-trainer` so production images stay slim.
Train offline, then copy the artifact bundle into the detector volume.

```bash
# 1. Drop ≥ 2 weeks of baseline log files into inputs/
ls anomaly-base-model-trainer/inputs/
# events-2026-05-01.jsonl, …, events-2026-05-14.jsonl

# 2. Run the trainer (CPU is fine; GPU optional via TORCH_DEVICE=cuda)
anomaly-trainer train \
    --input  anomaly-base-model-trainer/inputs/ \
    --output anomaly-base-model-trainer/outputs/ \
    --run-id v1

# 3. Copy the artifact bundle into the detector's data volume
cp -r anomaly-base-model-trainer/outputs/v1/*.pt \
      anomaly-detector/data/models/
echo "model_<date>_v1.pt" > anomaly-detector/data/models/latest.txt

# 4. Hot-swap via the dashboard (Model page → Rollback) OR restart
docker compose restart anomaly-detector
```

Rough heuristics for tuning:
* < 1 day of logs → ignore, the model will overfit
* 2-7 days → `--epochs 5` is enough
* 1-4 weeks → `--epochs 10-20`
* > 4 weeks → `--epochs 20-40`

---

## Dashboard usage

Open `https://your-host/dashboard/` and log in with the `ADMIN_USER` +
the plaintext password whose hash you put in `ADMIN_PASSWORD_HASH`.

* **Dashboard home** — live anomaly-score chart (SSE), stats bar (today
  total / real / false / false-alarm rate / model version), and a
  paginated alert feed.
* **AlertCard feedback** — click *Real*, *False*, or *Ignore* under each
  alert. The label persists immediately (optimistic UI; reverts on
  failure) and feeds the weekly retrain auto-labeler.
* **Live score chart** — log and funnel scores plotted against the
  current dynamic threshold, 24h sliding window in memory.
* **Model page** (`/dashboard/model`) — every saved version on disk
  with size + mtime; click *Rollback* (with confirm) to swap the
  in-memory model atomically without restarting the container.

---

## Deploying updates / new revisions

### Code-only changes

```bash
cd /opt/anomaly
git pull
docker compose build anomaly-detector
docker compose up -d anomaly-detector
```

With a single instance this is ~3 seconds of downtime (uvicorn restart).
With a load-balanced pair, rolling-update via your orchestrator's
strategy of choice; the app's startup probe (`/health` 200) is the
green-light signal.

### Model-only changes (re-trained weights)

1. Train locally — see *Training the base model* above.
2. `scp` the new `.pt` into `anomaly-detector/data/models/` on the
   server.
3. Edit `data/models/latest.txt` to point at the new filename.
4. **Atomic hot-swap (no restart):** `POST /dashboard/model/rollback`
   with `{"version":"model_YYYYMMDD.pt", "confirm": true}` — the
   dashboard's *Model* page is the GUI for this.
5. Alternative: `docker compose restart anomaly-detector` (a few
   seconds of downtime).

### Rolling back a bad weekly fine-tune

The weekly retrain writes `model_<date>_weekly.pt` and updates
`latest.txt` atomically. If the new model regresses (false-alarm rate
spikes, dashboard or email volume jumps, etc.):

1. Open the dashboard → **Model** page.
2. Find the prior `model_*_weekly.pt` row.
3. Click **Rollback** → confirm in the modal. The detector hot-swaps
   without downtime; `latest.txt` is repointed so a future container
   restart picks up the same version.

The orchestrator already includes a guardrail — a candidate is only
saved + swapped when its proxy false-alarm rate beats the incumbent
(`metrics.far_after < metrics.far_before`). Pure regressions are
rejected before the file is ever written.

### Frontend-only changes

Rebuilt automatically when `docker compose build` runs — the multi-stage
Dockerfile has a `frontend-builder` stage that compiles the SPA and
copies `dist/` into the final image. To preview locally:

```bash
cd anomaly-detector/frontend
npm run build
# dist/ is what the runtime image will contain
```

### Configuration changes (`.env`)

```bash
$EDITOR anomaly-detector/.env
docker compose up -d        # recreates containers with new env
```

Some changes (cron schedules, retry settings, threshold tuner bounds)
are picked up only at container restart. The dashboard's threshold
tuner and retrain orchestrator read the env vars at process boot.

---

## Operating the system

### Where state lives

| Location                             | What                                          |
|--------------------------------------|-----------------------------------------------|
| `data/models/`                       | model weights + `latest.txt` pointer          |
| `data/alerts.db`                     | SQLite archive of alerts > 7 days old         |
| `data/history/retrain_log.json`      | JSONL audit trail of every retrain run        |
| `data/logs/detector.log`             | rotating file logs (only when `LOG_TO_FILE=1`)|
| Redis                                | hot-tier alerts + recent score history + auto-labeler workspace |
| `letsencrypt/`                       | TLS certificates (bind-mounted into nginx)    |

### Backups

The only data you need to back up regularly is **`data/`**. Everything
else is rebuildable from the source repo + secrets. A simple
nightly tarball + offsite copy is enough; SQLite is single-file and
Redis state is recoverable from the SQLite cold tier on the next
weekly retrain.

```bash
tar czf /backup/anomaly-data-$(date +%F).tar.gz \
    -C /opt/anomaly anomaly-detector/data
```

### Retention

The nightly retention job (default 03:00 UTC, `retention_schedule` env
var) does four things every run — see
`app/scheduler/retention.py`:

1. Migrates Redis hot-tier alerts > 7 days into SQLite.
2. Deletes SQLite rows > 90 days.
3. Trims `raw-logs` / `stream:system-logs` / `stream:funnel-events`
   to entries newer than 7 days.
4. Trims `feedback_buffer` ZSET to entries newer than 30 days.

All four windows are tuneable via the
`retention_redis_hot_days` / `retention_sqlite_keep_days` /
`retention_stream_keep_days` / `retention_feedback_keep_days` env vars.

### Retrain timing

The weekly fine-tune fires at `retrain_schedule` (default
`0 2 * * 0` — Sundays 02:00 UTC). To force one immediately:

```bash
docker compose exec anomaly-detector python -m app.scheduler.retrain_job
```

The orchestrator prints the resulting `RetrainLogEntry` JSON and exits
0 (or 1 on FAILED outcome). The full audit row is appended to
`data/history/retrain_log.json` regardless of how the job was invoked.

---

## Troubleshooting

| Symptom                                                            | Probable cause + fix                                                                                                          |
|--------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------|
| `/health` reports `"model_version":"fallback"`                     | No `.pt` in `data/models/` or `latest.txt` points at a missing file. Copy a model in, edit `latest.txt`, restart.              |
| Email never arrives                                                | Check `EMAIL_*` env vars, watch out for spam folders, then `bash scripts/preflight.sh` which actually runs an SMTP login probe. |
| Dashboard 401 loop                                                  | JWT expired (default 24h). Log out and back in.                                                                                |
| Redis full                                                          | `docker compose exec redis redis-cli info memory`. Bump `--maxmemory` in `docker-compose.yml`. The retention job evicts nightly. |
| High false-alarm rate                                              | Mark them *False* in the dashboard, then run `docker compose exec anomaly-detector python -m app.scheduler.retrain_job` to force a fine-tune. |
| `/dashboard/...` deep link returns 404                             | The SPA fallback only kicks in for non-API paths. `_SpaStaticFiles` serves `index.html` for unknown sub-paths under `/dashboard`. |
| Detector crashes on startup with `redis_connect_failed`            | Redis isn't up yet. Compose `depends_on: condition: service_healthy` should prevent this; if it fires, your Redis host is down. |
| `pytest --strict-markers` rejects the `chaos` marker               | Run from monorepo root (uses `tests/pytest.ini`), not the detector dir.                                                       |

---

## Running tests

```bash
source .venv/bin/activate

# Per-project unit + integration suites
(cd shared                       && pytest --no-cov -q)
(cd anomaly-detector             && pytest --no-cov -q -p no:randomly)
(cd anomaly-base-model-trainer   && pytest --no-cov -q)

# Frontend
(cd anomaly-detector/frontend    && npm run lint && npm run typecheck && npm test -- --run)

# Load test (interactive)
locust -f tests/load/locustfile.py --host https://your.host

# Chaos test (heavy; requires CHAOS_TESTS=1 + docker)
CHAOS_TESTS=1 pytest tests/chaos -m chaos -v

# Release readiness — the final gate before tagging
bash anomaly-detector/scripts/release_audit.sh
```

The detector enforces `ruff check --select=ALL` and `mypy --strict`
clean across `app/`. Frontend enforces `eslint`, `tsc -b --noEmit` (with
`strict`, `noUncheckedIndexedAccess`, `exactOptionalPropertyTypes`),
and vitest. CI runs all of these (`.gitlab-ci.yml`) plus hadolint +
trivy + coverage thresholds on every commit on a merge request.

---

## Security model

* **Network exposure** — nginx is the only public surface. The
  FastAPI container only exposes 8000 inside the docker network.
* **IP allowlist** — defense in depth: nginx enforces a CIDR allowlist
  in `nginx/conf.d/anomaly.conf` (`allow … ; deny all;`) AND the app
  enforces `ALLOWED_IPS` via `IpAllowlistMiddleware`. Update both
  consistently when adding customer ranges.
* **API key (`/ingest`)** — bearer token, compared in constant time via
  `secrets.compare_digest`. Rotate by editing the env var + recreating
  the container.
* **JWT (dashboard)** — HS256, 24h expiry (`jwt_expiry_hours`),
  ContextVar-bound request id in every log line for trace correlation.
* **Login rate limit** — in-process per-IP sliding window (5 attempts
  per 5 minutes). Failed logins log `login_failed`; successful logins
  log `login_succeeded`.
* **Passwords** — bcrypt cost 12 via passlib. The plaintext is never
  logged or persisted; verification runs in `asyncio.to_thread` to
  keep the event loop responsive.
* **No client storage** — the SPA holds the JWT in zustand state only;
  no `localStorage`, no `sessionStorage`, no cookies. Refreshing the
  browser logs the user out by design.
* **Secrets** — only sourced from `.env` via `pydantic-settings`. The
  release audit script (`scripts/release_audit.sh`) refuses to pass
  if any `.env*` file is tracked or any obvious secret regex matches a
  committed file.

---

## Architecture deep dive

The implementation plan at
`/Users/hanumanthuhemanth/.claude/plans/anomaly-detection-system-warm-metcalfe.md`
is the canonical architecture document. Highlights:

* **Mandatory rules** R1–R20 (type safety, async I/O, specific
  exceptions, resource cleanup, configuration discipline, retries,
  crash prevention, structured logging, secret handling, ML
  correctness, idempotency, no half-built code, tests in the same
  task, frontend rules, documentation, self-audit checklist).
* **Phase 1** — ingest pipeline (API key + IP allowlist + bearer JWT
  middlewares, raw-logs stream).
* **Phase 2** — parsing (Drain3) + feature engineering
  (LogSequenceBuilder + FunnelBucketAggregator).
* **Phase 3** — base-model trainer (HybridAnomalyModel = LSTM +
  Transformer, exporter, CLI).
* **Phase 4** — detection (LogDetector, FunnelDetector, Correlator,
  AlertStore, Predictor + statistical fallback).
* **Phase 5** — email alerting (templates, dedup, retry).
* **Phase 6** — dashboard (JWT login, alerts CRUD, stats + SSE, model
  rollback, full React SPA).
* **Phase 7** — weekly fine-tune (auto-labeler, customer-layer
  fine-tuner, hot-swap, threshold tuner, APScheduler).
* **Phase 8** — this hardening pass (this README).

---

## Contributing / file-by-file ownership

| Folder                                    | Owner / responsible area                            |
|-------------------------------------------|-----------------------------------------------------|
| `shared/anomaly_shared/models/`           | model architecture (changes affect trainer + detector — coordinate) |
| `shared/anomaly_shared/parser/`           | feature engineering + Drain3 wrapper                |
| `shared/anomaly_shared/schemas/`          | `LogEvent` Pydantic shape (breaking changes ripple) |
| `anomaly-detector/app/dashboard/`         | JWT auth + REST endpoints + SSE                     |
| `anomaly-detector/app/detection/`         | LogDetector, FunnelDetector, Correlator             |
| `anomaly-detector/app/scheduler/`         | weekly retrain + nightly retention + APScheduler    |
| `anomaly-detector/app/middleware/`        | API key, IP allowlist, request id, error handler    |
| `anomaly-detector/frontend/`              | React + TS SPA — JWT in zustand, no localStorage    |
| `anomaly-detector/nginx/`                 | rate limits + TLS termination + IP allowlist        |
| `anomaly-detector/scripts/`               | operator scripts (preflight, ssl, hash_password)    |
| `anomaly-base-model-trainer/`             | offline training CLI (one-shot, no Redis dep)       |
| `tests/load/`                             | Locust scenarios                                    |
| `tests/chaos/`                            | docker compose chaos tests                          |

Before opening a PR:

```bash
# Detector
(cd anomaly-detector && ruff check app tests && mypy --strict app && pytest --no-cov -q -p no:randomly)
# Shared
(cd shared            && ruff check anomaly_shared tests && mypy --strict anomaly_shared && pytest --no-cov -q)
# Trainer
(cd anomaly-base-model-trainer && ruff check src tests scripts && mypy --strict src && pytest --no-cov -q)
# Frontend
(cd anomaly-detector/frontend  && npm run lint && npm run typecheck && npm test -- --run)
# Release gate
bash anomaly-detector/scripts/release_audit.sh
```

The PR template (in the GitLab project settings) requires a green
pipeline + a green `release_audit.sh` on the source branch before
merging to `main`.
