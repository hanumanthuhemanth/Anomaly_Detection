# syntax=docker/dockerfile:1.7
# Build context: the monorepo root (so we can COPY ./shared and install it
# as an editable dependency for the detector).

# ─── Stage 1: builder ────────────────────────────────────────────────────────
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

# ─── Stage 2: runtime ────────────────────────────────────────────────────────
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
