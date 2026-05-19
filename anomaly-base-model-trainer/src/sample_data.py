"""Generators for realistic-looking synthetic log streams.

Produces output that conforms to the ``LogEvent`` schema. Two flavors:

  * ``generate_baseline`` — multi-day "normal" traffic with realistic
    diurnal/weekly variation and a small steady drumbeat of WARN/ERROR.
  * ``generate_anomaly_burst`` — a recognizable, time-localized abnormality
    of one of three shapes: error_storm, funnel_drop, latency_spike.

All randomness is seeded — given the same seed, output is reproducible.
"""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal

from anomaly_shared.schemas.log_event import LogEvent

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

# ─── Constants ───────────────────────────────────────────────────────────────

DEFAULT_SERVICES: tuple[str, ...] = (
    "api-gateway",
    "auth-service",
    "payment-service",
    "user-service",
    "search-service",
    "db-pool",
    "cache-layer",
    "notification-service",
)

DEFAULT_FUNNEL_EVENTS: tuple[str, ...] = (
    "page_view",
    "add_to_cart",
    "checkout_started",
    "checkout_completed",
    "purchase",
    "signup",
    "login",
    "feature_used",
)

# Realistic message templates per service. {} fields are filled with synthetic
# values at emit time so each emission is distinct yet recognizable.
_INFO_TEMPLATES: dict[str, tuple[str, ...]] = {
    "api-gateway": (
        "GET /api/v1/{path} 200 in {ms}ms",
        "POST /api/v1/{path} 201 in {ms}ms",
        "request id {req_id} routed to {service}",
    ),
    "auth-service": (
        "user {user} authenticated via password",
        "token issued for user {user} expires in {hours}h",
        "session refreshed for user {user}",
    ),
    "payment-service": (
        "charge succeeded for ${amount}.00 user {user}",
        "refund processed for ${amount}.00 user {user}",
        "wallet balance updated for user {user}",
    ),
    "user-service": (
        "user {user} updated profile fields {fields}",
        "fetched preferences for user {user}",
        "GDPR export requested by user {user}",
    ),
    "search-service": (
        'query "{query}" returned {hits} results in {ms}ms',
        "indexed {n} documents for shard {shard}",
    ),
    "db-pool": (
        "connection acquired pool {pool} held {ms}ms",
        "pool {pool} utilization {pct}%",
    ),
    "cache-layer": (
        "hit ratio for key {key} = {pct}%",
        "key {key} ttl reset to {sec}s",
    ),
    "notification-service": (
        "email sent to user {user} template {template}",
        "push notification delivered to user {user}",
    ),
}

_WARN_TEMPLATES: dict[str, tuple[str, ...]] = {
    "api-gateway": ("slow upstream response {ms}ms exceeds threshold 250ms",),
    "auth-service": ("rate limit hit for user {user}",),
    "payment-service": (
        "retrying gateway call attempt {n}",
        "wallet update lock retry user {user}",
    ),
    "user-service": ("stale cache hit for user {user}",),
    "search-service": ("shard {shard} replication lag {ms}ms",),
    "db-pool": (
        "pool {pool} utilization {pct}%",
        "connection wait {ms}ms exceeds soft cap",
    ),
    "cache-layer": ("eviction storm on shard {shard}",),
    "notification-service": ("email retry attempt {n} for user {user}",),
}

_ERROR_TEMPLATES: dict[str, tuple[str, ...]] = {
    "api-gateway": ("upstream {service} returned 502",),
    "auth-service": ("token signing failed for user {user}",),
    "payment-service": (
        "gateway timeout after {ms}ms",
        "charge declined by acquirer for user {user}",
    ),
    "user-service": ("could not write profile for user {user}: {detail}",),
    "search-service": ("shard {shard} unavailable {detail}",),
    "db-pool": ("connection refused by primary host {host}",),
    "cache-layer": ("connection to cluster {cluster} timed out",),
    "notification-service": ("smtp 5xx for user {user}",),
}

_FUNNEL_SERVICES: dict[str, str] = {
    "page_view": "api-gateway",
    "add_to_cart": "user-service",
    "checkout_started": "payment-service",
    "checkout_completed": "payment-service",
    "purchase": "payment-service",
    "signup": "auth-service",
    "login": "auth-service",
    "feature_used": "user-service",
}

AnomalyKind = Literal["error_storm", "funnel_drop", "latency_spike"]


# ─── Internals ───────────────────────────────────────────────────────────────


def _hour_weight(ts: datetime) -> float:
    """Return a 0.2-1.2 weight modeling diurnal traffic + weekend dip.

    Peak around 11:00-15:00 local-ish (we use UTC); 60% weight on weekends.
    """
    weekend = 0.6 if ts.weekday() >= 5 else 1.0  # noqa: PLR2004
    # Cosine peaks at hour 13 (~1pm), low at 1am.
    diurnal = 0.7 + 0.5 * math.cos((ts.hour - 13) * math.pi / 12)
    return max(0.2, weekend * diurnal)


def _format_template(template: str, rng: random.Random) -> str:
    return template.format(
        path=rng.choice(("users", "orders", "products", "session", "metrics")),
        ms=rng.randint(2, 200),
        req_id=f"r-{rng.randint(100000, 999999)}",
        service=rng.choice(DEFAULT_SERVICES),
        user=f"u_{rng.randint(1, 9999)}",
        hours=rng.choice((1, 6, 12, 24)),
        amount=rng.randint(5, 500),
        fields=rng.choice(("avatar", "email", "name,phone", "addr")),
        query=rng.choice(("shoes", "laptop", "novel", "kitchen knife")),
        hits=rng.randint(0, 500),
        n=rng.randint(1, 50),
        shard=f"s{rng.randint(0, 7)}",
        pool=rng.choice(("primary", "replica", "analytics")),
        pct=rng.randint(10, 95),
        key=rng.choice(("session:*", "feed:*", "search:*")),
        sec=rng.choice((30, 60, 300, 3600)),
        template=rng.choice(("welcome", "receipt", "alert", "weekly")),
        detail=rng.choice(("timeout", "disk full", "lock contention")),
        host=f"db-{rng.randint(1, 6)}.internal",
        cluster=rng.choice(("us-east-1a", "us-east-1b", "us-west-2")),
    )


def _emit_one(
    ts: datetime,
    rng: random.Random,
    services: Sequence[str],
    funnel_events: Sequence[str],
    *,
    force_level: Literal["INFO", "WARN", "ERROR"] | None = None,
    force_service: str | None = None,
    force_event: str | None = None,
) -> LogEvent:
    service = force_service or rng.choice(list(services))
    # 95/4/1 distribution.
    if force_level is not None:
        level = force_level
    else:
        roll = rng.random()
        if roll < 0.95:  # noqa: PLR2004
            level = "INFO"
        elif roll < 0.99:  # noqa: PLR2004
            level = "WARN"
        else:
            level = "ERROR"

    # Pick a message template based on level + service (fall back generically).
    templates_for_level = {
        "INFO": _INFO_TEMPLATES,
        "WARN": _WARN_TEMPLATES,
        "ERROR": _ERROR_TEMPLATES,
    }[level]
    templates = templates_for_level.get(service) or (
        f"event in {service}",
    )
    message = _format_template(rng.choice(templates), rng)

    # Decide event_name: ~10% of INFOs get a funnel event tag.
    event_name: str | None = force_event
    if event_name is None and level == "INFO" and rng.random() < 0.10:  # noqa: PLR2004
        event_name = rng.choice(list(funnel_events))
        # Align service with funnel event when possible.
        service = _FUNNEL_SERVICES.get(event_name, service)

    return LogEvent(
        timestamp=ts,
        level=level,
        service=service,
        message=message,
        user_id=f"u_{rng.randint(1, 9999)}" if rng.random() < 0.7 else None,  # noqa: PLR2004
        session_id=f"s_{rng.randint(1, 999999)}" if rng.random() < 0.5 else None,  # noqa: PLR2004
        event_name=event_name,
        metadata=None,
    )


# ─── Public generators ───────────────────────────────────────────────────────


def generate_baseline(
    *,
    days: int,
    rate_per_min: int,
    services: Sequence[str] = DEFAULT_SERVICES,
    funnel_events: Sequence[str] = DEFAULT_FUNNEL_EVENTS,
    start: datetime | None = None,
    seed: int = 42,
) -> Iterator[LogEvent]:
    """Yield a stream of LogEvents simulating ``days`` of baseline production traffic.

    Args:
        days: Number of days to cover (the last ``days`` ending at ``start``).
        rate_per_min: Mean events per minute at peak; modulated by hour/weekend.
        services: Services to draw from.
        funnel_events: Allowed event_name values.
        start: End of the window (default: now UTC). The generator emits from
            (start - days) up to start.
        seed: Reproducibility seed.
    """
    if days <= 0:
        msg = "days must be > 0"
        raise ValueError(msg)
    if rate_per_min <= 0:
        msg = "rate_per_min must be > 0"
        raise ValueError(msg)

    rng = random.Random(seed)
    end_ts = (start or datetime.now(tz=UTC)).replace(microsecond=0)
    start_ts = end_ts - timedelta(days=days)

    cur = start_ts
    one_min = timedelta(minutes=1)
    while cur < end_ts:
        weight = _hour_weight(cur)
        expected = max(0, int(rng.gauss(mu=rate_per_min * weight, sigma=2.0)))
        for _ in range(expected):
            offset_sec = rng.uniform(0, 60)
            ts = cur + timedelta(seconds=offset_sec)
            yield _emit_one(ts, rng, services, funnel_events)
        cur += one_min


def generate_anomaly_burst(
    *,
    start: datetime,
    service: str,
    kind: AnomalyKind,
    duration_sec: int,
    intensity: int = 200,
    seed: int = 0,
) -> Iterator[LogEvent]:
    """Yield events forming a recognizable anomaly pattern.

    Args:
        start: First event timestamp.
        service: Service name to attribute to the burst.
        kind: error_storm | funnel_drop | latency_spike.
        duration_sec: Length of the burst in seconds.
        intensity: Events emitted (total across the duration).
        seed: Reproducibility seed.
    """
    if duration_sec <= 0:
        msg = "duration_sec must be > 0"
        raise ValueError(msg)
    if intensity <= 0:
        msg = "intensity must be > 0"
        raise ValueError(msg)

    rng = random.Random(seed)
    step = duration_sec / intensity
    for i in range(intensity):
        ts = start + timedelta(seconds=i * step)
        if kind == "error_storm":
            yield _emit_one(
                ts,
                rng,
                DEFAULT_SERVICES,
                DEFAULT_FUNNEL_EVENTS,
                force_level="ERROR",
                force_service=service,
            )
        elif kind == "funnel_drop":
            # Drop = mostly start events with no completions.
            event = rng.choice(["checkout_started", "add_to_cart"])
            yield _emit_one(
                ts,
                rng,
                DEFAULT_SERVICES,
                DEFAULT_FUNNEL_EVENTS,
                force_level="WARN",
                force_service=service,
                force_event=event,
            )
        elif kind == "latency_spike":
            yield _emit_one(
                ts,
                rng,
                DEFAULT_SERVICES,
                DEFAULT_FUNNEL_EVENTS,
                force_level="WARN" if rng.random() < 0.7 else "ERROR",  # noqa: PLR2004
                force_service=service,
            )


__all__ = [
    "DEFAULT_FUNNEL_EVENTS",
    "DEFAULT_SERVICES",
    "AnomalyKind",
    "generate_anomaly_burst",
    "generate_baseline",
]
