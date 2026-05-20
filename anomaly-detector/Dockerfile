# syntax=docker/dockerfile:1.7
# Build context: the monorepo root (so we can COPY ./shared and install it
# as an editable dependency for the detector).

# ─── Stage 1: frontend-builder ───────────────────────────────────────────────
# Compiles the React/Vite SPA to anomaly-detector/frontend/dist; the runtime
# stage mounts it at /app/frontend/dist and FastAPI serves it under
# /dashboard via the StaticFiles wired in T6.8.
FROM node:20-alpine AS frontend-builder

WORKDIR /build/frontend

# Lockfile-first layer so `npm ci` only re-runs when deps change.
COPY anomaly-detector/frontend/package.json \
     anomaly-detector/frontend/package-lock.json \
     ./
RUN npm ci --no-audit --no-fund

# Source last so editing a .tsx file does not invalidate the npm-ci layer.
COPY anomaly-detector/frontend/ ./
RUN npm run build

# ─── Stage 2: builder (python) ───────────────────────────────────────────────
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_NO_INPUT=1

# Build-time dependencies for bcrypt, torch wheels, etc.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        libffi-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install shared package first (rarely changes; cache-friendly).
COPY shared/ /build/shared/
RUN pip install --user --no-cache-dir /build/shared

# Install detector deps.
COPY anomaly-detector/requirements.txt /build/anomaly-detector/requirements.txt
WORKDIR /build/anomaly-detector
# Drop the local editable install of ../shared from requirements (already
# installed above) so pip resolves only the public packages here.
RUN sed -i '/^-e \.\.\/shared/d' requirements.txt \
    && pip install --user --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements.txt

# ── Image-size trim ─────────────────────────────────────────────────────
#
# We only do CPU inference, but PyPI's torch wheel on linux/arm64 hard-
# requires the bundled NVIDIA CUDA libraries (~2.9 GB) — torch's
# ``_load_global_deps`` does an unconditional ``ctypes.CDLL("libcudart.so")``
# at import time and crashes if they're missing. We CANNOT uninstall them
# on arm64.
#
# On linux/amd64, pip resolves torch from pytorch.org/whl/cpu which ships
# a CUDA-stub wheel without the nvidia/* deps — that path ends up
# ~1.8 GB, comfortably under the release-audit's 2.5 GB gate. On arm64
# (Apple Silicon dev hosts, ARM cloud) the image is constrained to
# ~2.74 GB by PyPI torch's content; the release_audit threshold should
# be relaxed when CI runs on arm64, OR (preferred) production CI should
# build for linux/amd64 explicitly.
#
# What we CAN safely strip: bytecode caches, test trees, cython source
# files. None of these are read at runtime (Python regenerates .pyc on
# first import). Saves ~60-100 MB on either platform.
RUN find /root/.local -depth -type d \
        \( -name __pycache__ -o -name tests -o -name test \
           -o -name 'test_*' -o -name 'examples' -o -name 'docs' \) \
        -exec rm -rf '{}' + \
    && find /root/.local -depth -type f \
        \( -name '*.pyc' -o -name '*.pyo' -o -name '*.pyx' \
           -o -name '*.c' -o -name '*.h' -o -name '*.a' \) \
        -delete

# ─── Stage 3: runtime ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/home/app/.local/bin:${PATH}"

# Runtime curl is needed by HEALTHCHECK.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --create-home --gid app --shell /sbin/nologin app

COPY --from=builder --chown=app:app /root/.local /home/app/.local

WORKDIR /app
COPY --chown=app:app anomaly-detector/app/      /app/app/
COPY --chown=app:app anomaly-detector/scripts/  /app/scripts/

# Built SPA assets — served by FastAPI's StaticFiles at /dashboard.
COPY --from=frontend-builder --chown=app:app /build/frontend/dist /app/frontend/dist

# /app/data is the mount point for the host bind volume.
RUN mkdir -p /app/data && chown -R app:app /app

USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl --fail --silent http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--proxy-headers", \
     "--no-server-header"]
