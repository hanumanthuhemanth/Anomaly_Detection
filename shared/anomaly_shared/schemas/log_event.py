"""Canonical log event schema used by ingest, trainer, and downstream consumers."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, ClassVar, Literal, Self

import orjson
from pydantic import BaseModel, ConfigDict, Field, field_validator

_logger = logging.getLogger(__name__)

# Maximum allowed length of a log message before truncation. Mirrors
# `model_config.str_max_length` on the LogEvent model. Kept as a module-level
# constant so it is accessible without instantiating the model.
MAX_MESSAGE_LENGTH: int = 10_000
TRUNCATION_SUFFIX: str = "__truncated__"
SERVICE_REGEX: str = r"^[a-zA-Z0-9_.\-]+$"
SERVICE_MAX_LENGTH: int = 128

LogLevel = Literal["DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"]
_ALLOWED_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"})


class LogEvent(BaseModel):
    """A single structured log event consumed by the anomaly detection system."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        str_max_length=MAX_MESSAGE_LENGTH,
        frozen=False,
        populate_by_name=True,
    )

    timestamp: datetime
    level: LogLevel
    service: str = Field(min_length=1, max_length=SERVICE_MAX_LENGTH, pattern=SERVICE_REGEX)
    message: str
    user_id: str | None = Field(default=None, max_length=256)
    session_id: str | None = Field(default=None, max_length=256)
    event_name: str | None = Field(default=None, max_length=128)
    metadata: dict[str, Any] | None = None

    @field_validator("timestamp", mode="before")
    @classmethod
    def _coerce_timestamp(cls, value: Any) -> datetime:  # noqa: ANN401  (Pydantic boundary)
        """Accept ISO 8601 strings or datetime objects; coerce naive datetimes to UTC."""
        if isinstance(value, datetime):
            return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError as exc:
                msg = f"timestamp is not a valid ISO 8601 string: {value!r}"
                raise ValueError(msg) from exc
            return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
        # Pydantic v2 only wraps ValueError/AssertionError into ValidationError, not TypeError.
        msg = f"timestamp must be a datetime or ISO 8601 string, got {type(value).__name__}"
        raise ValueError(msg)

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: Any) -> Any:  # noqa: ANN401  (Pydantic boundary)
        """Uppercase the level string so {info, Info, INFO} all map to INFO."""
        if isinstance(value, str):
            upper = value.strip().upper()
            if upper in _ALLOWED_LEVELS:
                return upper
        return value

    @field_validator("message", mode="before")
    @classmethod
    def _truncate_message(cls, value: Any) -> Any:  # noqa: ANN401  (Pydantic boundary)
        """Truncate oversized messages and emit a structured warning (no body in log)."""
        if isinstance(value, str) and len(value) > MAX_MESSAGE_LENGTH:
            original_length = len(value)
            truncated = value[: MAX_MESSAGE_LENGTH - len(TRUNCATION_SUFFIX)] + TRUNCATION_SUFFIX
            _logger.warning(
                "log_event_message_truncated",
                extra={
                    "original_length": original_length,
                    "truncated_to": len(truncated),
                },
            )
            return truncated
        return value

    @classmethod
    def from_jsonl_line(cls, line: str, line_number: int | None = None) -> Self:
        """Parse a single JSONL line into a LogEvent.

        Raises ValueError with line-number context on malformed input so the caller
        can log + skip without losing track of where the bad data was.
        """
        line = line.strip()
        if not line:
            msg = f"empty line{'' if line_number is None else f' at {line_number}'}"
            raise ValueError(msg)
        try:
            payload = orjson.loads(line)
        except orjson.JSONDecodeError as exc:
            context = "" if line_number is None else f" at line {line_number}"
            msg = f"invalid JSON{context}: {exc.msg}"
            raise ValueError(msg) from exc
        if not isinstance(payload, dict):
            context = "" if line_number is None else f" at line {line_number}"
            msg = f"expected JSON object{context}, got {type(payload).__name__}"
            raise ValueError(msg)  # noqa: TRY004  (caller treats malformed JSONL uniformly)
        return cls.model_validate(payload)


__all__ = [
    "MAX_MESSAGE_LENGTH",
    "SERVICE_MAX_LENGTH",
    "SERVICE_REGEX",
    "LogEvent",
    "LogLevel",
]
