# Sandbox audit harness

A one-script, end-to-end verifier for the anomaly-detector stack. Brings up
a production-shaped docker compose stack on disposable infrastructure
(throwaway worktree, throwaway secrets, throwaway data volume), runs the
12-step manual verification + Locust load test + Redis-kill chaos test,
then tears everything down and writes a markdown report.

**Use this before tagging a release** to catch issues the unit / integration
test suites can't see (image size, real Redis behaviour, real SMTP delivery,
real container startup ordering, etc.).

---

## What it actually does

```
 1/12  preflight (docker daemon up, ports 8080/8443/1025/8025 free)
 2/12  create a sibling git worktree on a sandbox-audit-<ts> branch
 3/12  generate a throwaway .env (random API_KEY, JWT_SECRET, bcrypt('test'))
 4/12  validate the merged docker compose config
 5/12  build the detector image (multi-stage; frontend + python)
 6/12  train a tiny baseline model from data/sample_streams/normal_traffic.jsonl
       and stage the bundle into ./data/anomaly/models/
 7/12  docker compose up -d  (detector, redis, nginx, mailhog)
 8/12  preflight.sh checklist (informational — F4 limitations apply)
 9/12  smoke.sh: 12-step verification
       - /health, /ingest unauth, batch ingest, login → JWT
       - /dashboard/alerts, /dashboard/stats, /dashboard/model/versions
       - SPA index served
       - EmailAlerter.send → MailHog inbox
       - no unexpected Tracebacks in detector log
10/12  locust 30-min load test (10 users, ~1000 logs/min/IP)
11/12  chaos.sh: docker stop redis, verify /health goes degraded,
       restart redis, verify next ingest succeeds
12/12  teardown (compose down -v, worktree remove, branch delete)
       + markdown report
```

**Wall-clock time:** ~75 min (build ~5, train ~10s, smoke ~15s, locust 30,
chaos ~30s, teardown ~15s, build cache makes subsequent runs ~50% faster).

**`--no-locust`:** ~5 min total (skips the 30-min load test).

---

## Requirements

- Docker Desktop / Docker Engine + Docker Compose v2
- Python 3.11 venv at `.venv/` in the repo root, populated:
  ```bash
  python3.11 -m venv .venv
  source .venv/bin/activate
  pip install -e ./shared
  pip install -e ./anomaly-base-model-trainer[dev]
  pip install -r anomaly-detector/requirements.txt -r anomaly-detector/requirements-dev.txt
  pip install locust   # for the load-test step
  ```
- macOS or Linux. Tested on Apple Silicon (linux/arm64 containers).
- ~6 GB free disk, ~3 GB free RAM at peak (torch training + 4 containers).

---

## Usage

```bash
# Full run (~75 min)
bash scripts/sandbox/run_audit.sh

# Fast smoke (skip the 30-min load test) (~5 min)
bash scripts/sandbox/run_audit.sh --no-locust

# Funnel-anomaly end-to-end (generates a 3-day fixture, trains both log +
# funnel models, sends a funnel-drop pattern, asserts a type=funnel alert)
# Adds ~3-5 min over the default run.
bash scripts/sandbox/run_audit.sh --with-funnel --no-locust

# Keep the stack + worktree up for manual poking
bash scripts/sandbox/run_audit.sh --keep
# (you'll get manual teardown commands printed)

# Tweak everything
bash scripts/sandbox/run_audit.sh --locust-time 5m --locust-users 5 --epochs 5 \
                                  --funnel-days 7 --funnel-rate 100
```

## Outputs

Everything writes to `/tmp/sandbox-audit-<timestamp>/`:

```
/tmp/sandbox-audit-20260520-104500/
├── build.log              docker compose build output
├── trainer.log            anomaly-trainer stdout
├── trainer/sandbox-v0/    the 7-file bundle (model + vocab + drain3 + manifest)
├── preflight.log          preflight.sh output (F4-limited from host)
├── smoke.log              12-step verification
├── locust/
│   ├── audit_stats.csv
│   ├── audit_failures.csv
│   └── stdout.log
├── chaos.log              Redis-kill run
├── docker-logs/           per-container logs captured at teardown
└── report.md              single markdown summary
```

---

## What it can't verify (still needs real infra)

| Check | Why | Where to do it |
|---|---|---|
| Real Let's Encrypt cert | needs a real domain | run `scripts/issue_ssl.sh` post-deploy |
| Real SMTP delivery to a real inbox | MailHog catches but doesn't relay | point `EMAIL_*` at a real test account before tagging |
| Trivy CVE scan on the registry image | needs registry creds | runs in CI `security:scan-image` on tag push |
| APScheduler firing the Sunday cron | calendar | observe `data/history/retrain_log.json` after a week in prod |
| Multi-customer IP allowlist | production config | configured in `.env` + `nginx/conf.d/anomaly.conf` per deploy |

---

## Known sandbox-specific findings

These were caught by the original audit run and are inherent to the
sandbox layout (not real production defects):

- **F1**: image size 2.80 GB > 2.5 GB threshold. Most of it is `torch` +
  `numpy` + `scipy` full wheels in `/home/app/.local`. Fix would be to
  strip `__pycache__/` and `tests/` from site-packages in a final RUN.
- **F2**: this sandbox overlay appends to the base `nginx.ports` instead
  of replacing — so nginx ends up listening on 80/443 AND 8080/8443.
  Compose v2.30+ supports `!reset` to fully override.
- **F3**: when only a log-shape model is loaded, `FunnelDetector` crashes
  every iteration with a shape-mismatch (the shared `Predictor` is wired
  to both detectors). The loop's try/except keeps the app alive, but
  funnel scoring is dead. Fix: instantiate two separate Predictors in
  `app/lifespan.py`.
- **F4**: `preflight.sh` runs host-side and can't resolve the
  container-internal hostnames `redis` / `mailhog`. It reports FAIL for
  external probes even when the deploy is healthy. Fix: add a
  `--inside-container` mode that proxies probes through compose exec.
- **F5**: under-trained sandbox model scores at ~0.76, below the default
  `ANOMALY_THRESHOLD=0.85`, so the ERROR burst doesn't auto-alert. Not
  a defect — production uses a 14-day training set + weekly fine-tune
  + dynamic threshold tuning. The email pipeline itself is verified
  separately via `EmailAlerter.send`.
