"""Canonical Alert model used by every downstream consumer (email, dashboard, store)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, ClassVar, Literal
from uuid import UUID, uuid4

import orjson
from pydantic import BaseModel, ConfigDict, Field

AlertType = Literal["log", "funnel", "correlated"]
AlertSeverity = Literal["HIGH", "MEDIUM", "LOW"]
AlertLabel = Literal["real", "false", "ignore"]
AutoLabel = Literal["real", "false"]


# Severity thresholds. Mirrored in Settings via overridable env vars in T8.x.
HIGH_THRESHOLD: float = 0.90
MEDIUM_THRESHOLD: float = 0.75
LOW_THRESHOLD: float = 0.60


def derive_severity(score: float) -> AlertSeverity | None:
    """Map a 0-1 score to a severity tier; returns None when below LOW_THRESHOLD."""
    if score >= HIGH_THRESHOLD:
        return "HIGH"
    if score >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    if score >= LOW_THRESHOLD:
        return "LOW"
    return None


class Alert(BaseModel):
    """An anomaly alert. UUID id, severity-tiered, with optional human label."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        frozen=False,
    )

    id: UUID = Field(default_factory=uuid4)
    timestamp: datetime
    type: AlertType
    service: str
    score: float = Field(ge=0.0, le=1.0)
    severity: AlertSeverity
    description: str
    affected_users: int | None = None
    sample_logs: list[str] = Field(default_factory=list, max_length=10)
    funnel_breakdown: dict[str, float] | None = None
    label: AlertLabel | None = None
    auto_label: AutoLabel | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    model_version: str | None = None
    request_ids: list[str] = Field(default_factory=list, max_length=100)
    correlated_into: UUID | None = None

    # ── Convenience ──────────────────────────────────────────────────────

    @property
    def confidence_pct(self) -> int:
        """Score rendered as 0-100 percent (rounded)."""
        return round(self.score * 100)

    @property
    def effective_label(self) -> AlertLabel | None:
        """Human label wins over auto_label."""
        return self.label if self.label is not None else self.auto_label

    # ── Factory ──────────────────────────────────────────────────────────

    @classmethod
    def from_score(  # noqa: PLR0913
        cls,
        *,
        type: AlertType,  # noqa: A002  (matches field name)
        service: str,
        score: float,
        description: str,
        timestamp: datetime,
        sample_logs: list[str] | None = None,
        funnel_breakdown: dict[str, float] | None = None,
        affected_users: int | None = None,
        model_version: str | None = None,
        request_ids: list[str] | None = None,
    ) -> Alert | None:
        """Build an Alert from a score, deriving severity. None if below threshold."""
        sev = derive_severity(score)
        if sev is None:
            return None
        return cls(
            timestamp=timestamp,
            type=type,
            service=service,
            score=score,
            severity=sev,
            description=description,
            sample_logs=(sample_logs or [])[:10],
            funnel_breakdown=funnel_breakdown,
            affected_users=affected_users,
            model_version=model_version,
            request_ids=(request_ids or [])[:100],
        )

    # ── Serializers ──────────────────────────────────────────────────────

    def to_redis_fields(self) -> dict[bytes, bytes]:
        """All-bytes payload suitable for HSET into ``alerts:{id}``."""
        return {
            b"id": str(self.id).encode(),
            b"timestamp": self.timestamp.isoformat().encode(),
            b"type": self.type.encode(),
            b"service": self.service.encode(),
            b"score": f"{self.score:.6f}".encode(),
            b"severity": self.severity.encode(),
            b"description": self.description.encode(),
            b"affected_users": str(self.affected_users or 0).encode(),
            b"sample_logs": orjson.dumps(self.sample_logs),
            b"funnel_breakdown": orjson.dumps(self.funnel_breakdown or {}),
            b"label": (self.label or "").encode(),
            b"auto_label": (self.auto_label or "").encode(),
            b"created_at": self.created_at.isoformat().encode(),
            b"model_version": (self.model_version or "").encode(),
            b"request_ids": orjson.dumps(self.request_ids),
            b"correlated_into": (
                str(self.correlated_into) if self.correlated_into else ""
            ).encode(),
        }

    @classmethod
    def from_redis_fields(cls, fields: dict[bytes, bytes]) -> Alert:
        """Inverse of ``to_redis_fields``."""
        return cls(
            id=UUID(fields[b"id"].decode()),
            timestamp=datetime.fromisoformat(fields[b"timestamp"].decode()),
            type=fields[b"type"].decode(),  # type: ignore[arg-type]
            service=fields[b"service"].decode(),
            score=float(fields[b"score"]),
            severity=fields[b"severity"].decode(),  # type: ignore[arg-type]
            description=fields[b"description"].decode(),
            affected_users=int(fields.get(b"affected_users", b"0")) or None,
            sample_logs=orjson.loads(fields.get(b"sample_logs", b"[]")),
            funnel_breakdown=orjson.loads(fields.get(b"funnel_breakdown", b"{}")) or None,
            label=(fields.get(b"label", b"").decode() or None),  # type: ignore[arg-type]
            auto_label=(fields.get(b"auto_label", b"").decode() or None),  # type: ignore[arg-type]
            created_at=datetime.fromisoformat(fields[b"created_at"].decode()),
            model_version=fields.get(b"model_version", b"").decode() or None,
            request_ids=orjson.loads(fields.get(b"request_ids", b"[]")),
            correlated_into=(
                UUID(fields[b"correlated_into"].decode())
                if fields.get(b"correlated_into", b"").decode()
                else None
            ),
        )

    def to_sqlite_row(self) -> tuple[Any, ...]:
        """Tuple matching the alerts table column order (id..payload_json)."""
        return (
            str(self.id),
            self.timestamp.isoformat(),
            self.type,
            self.service,
            self.score,
            self.severity,
            self.description,
            self.affected_users,
            orjson.dumps(self.sample_logs).decode(),
            orjson.dumps(self.funnel_breakdown).decode() if self.funnel_breakdown else None,
            self.label,
            self.auto_label,
            self.created_at.isoformat(),
            self.model_version,
            orjson.dumps(self.model_dump(mode="json")).decode(),
        )


__all__ = [
    "HIGH_THRESHOLD",
    "LOW_THRESHOLD",
    "MEDIUM_THRESHOLD",
    "Alert",
    "AlertLabel",
    "AlertSeverity",
    "AlertType",
    "AutoLabel",
    "derive_severity",
]
