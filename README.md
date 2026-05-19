# Anomaly Detection System

> **Status:** Under active development. This README is a placeholder; the
> canonical operator/developer documentation lands in task T8.9 of the
> implementation plan at
> `/Users/hanumanthuhemanth/.claude/plans/anomaly-detection-system-warm-metcalfe.md`.

An autonomous AI-powered anomaly detection system for IT product companies.
Ingests application logs and user behavior events 24/7, detects anomalies
using a combined LSTM + Transformer model, sends email alerts on
high-severity events, and exposes a web dashboard for review and feedback.

## Monorepo layout

```
Anomaly_Detection/
├── docker-compose.yml                  # at root; build context can see shared/
├── README.md                           # this file (single canonical README)
├── .gitignore
├── .gitlab-ci.yml
├── shared/                             # installable Python package
│   └── anomaly_shared/
│       ├── models/                     # HybridAnomalyModel
│       ├── parser/                     # Drain3, feature engine, vocab
│       └── schemas/                    # LogEvent Pydantic model
├── anomaly-detector/                   # production app (FastAPI + React)
│   ├── app/                            # FastAPI service
│   ├── frontend/                       # Vite + React + TS dashboard
│   ├── data/                           # mounted volume (gitignored)
│   ├── nginx/                          # Nginx config
│   ├── scripts/                        # operator scripts
│   └── tests/
└── anomaly-base-model-trainer/         # offline base-model training CLI
    ├── src/                            # trainer code
    ├── scripts/                        # helper scripts (sample data, etc.)
    ├── inputs/                         # operator drops baseline logs here
    ├── outputs/                        # trainer writes artifact bundles here
    └── tests/
```

## Quick references

- **Plan:** `/Users/hanumanthuhemanth/.claude/plans/anomaly-detection-system-warm-metcalfe.md`
- **Shared package install:** `pip install -e ./shared`
- **Detector install:** `pip install -r anomaly-detector/requirements.txt`
- **Trainer install:** `pip install -e ./anomaly-base-model-trainer`
- **Frontend install:** `cd anomaly-detector/frontend && npm ci`
- **Run full stack:** `docker compose up -d`

Full setup, training, deployment, and operations instructions will replace
this placeholder in task T8.9.
