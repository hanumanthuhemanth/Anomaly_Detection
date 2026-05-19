"""Structlog + stdlib-logging bridge with a ContextVar-bound request id.

``configure_logging()`` must be the first call in ``app.main`` so every
later import that does ``logging.getLogger(__name__)`` receives the
JSON-formatted handler.

Output goes to stdout (operators handle rotation via the docker logging
driver, syslog, or any other downstream consumer). When ``LOG_TO_FILE``
is set in the environment we additionally attach a
``TimedRotatingFileHandler`` writing to ``settings.log_buffer_dir /
detector.log`` with 30-day retention.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import uuid
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import structlog
from structlog.types import EventDict, Processor

if TYPE_CHECKING:
    from app.config import Settings

# Bound for the lifetime of one request/task; the middleware sets this on
# entry and clears it on exit. Background tasks can set their own ids via
# ``bind_request_id``.
request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_ROTATION_BACKUPS: int = 30  # 30 daily files
_DEFAULT_LOG_LEVEL: str = "INFO"

_configured: bool = False


def new_request_id() -> str:
    """Return a hex uuid4 — used by the middleware when no header is present."""
    return uuid.uuid4().hex


def bind_request_id(request_id: str | None) -> None:
    """Bind the current request id into ContextVar; passing None clears it."""
    request_id_var.set(request_id)


def _request_id_processor(
    _logger: logging.Logger,
    _method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Structlog processor that adds the current ContextVar request id."""
    rid = request_id_var.get()
    if rid is not None:
        event_dict.setdefault("request_id", rid)
    return event_dict


_STDLIB_RESERVED: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", None, None).__dict__,
) | {"message", "asctime", "color_message"}


def _extra_from_record(
    _logger: logging.Logger,
    _method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Lift LogRecord ``extra={}`` fields into the structlog event_dict."""
    record = event_dict.get("_record")
    if record is None:
        return event_dict
    for key, value in record.__dict__.items():
        if key in _STDLIB_RESERVED or key.startswith("_"):
            continue
        event_dict.setdefault(key, value)
    return event_dict


def _shared_processors() -> list[Processor]:
    """Processors used by BOTH structlog-native and stdlib-bridged events."""
    return [
        structlog.contextvars.merge_contextvars,
        _extra_from_record,
        _request_id_processor,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]


def configure_logging(settings: Settings | None = None) -> None:
    """Wire up structlog + stdlib logging to emit JSON to stdout.

    Idempotent: callable multiple times in the same process (tests do this
    repeatedly via the settings-reset fixture).
    """
    global _configured  # noqa: PLW0603
    level_name = settings.log_level if settings is not None else _DEFAULT_LOG_LEVEL
    level = logging.getLevelName(level_name)
    if not isinstance(level, int):
        level = logging.INFO

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_shared_processors(),
        processor=structlog.processors.JSONRenderer(),
    )

    root = logging.getLogger()
    # Drop any handlers already installed (uvicorn / pytest install their own).
    for handler in list(root.handlers):
        root.removeHandler(handler)
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    root.addHandler(stdout_handler)

    if os.environ.get("LOG_TO_FILE") and settings is not None:
        log_path = settings.log_buffer_dir / "detector.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.TimedRotatingFileHandler(
            log_path,
            when="midnight",
            backupCount=_ROTATION_BACKUPS,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    root.setLevel(level)

    structlog.configure(
        processors=[
            *_shared_processors(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    _configured = True


def get_logger(name: str | None = None) -> Any:  # noqa: ANN401
    """Return a structlog-bound logger; configures logging on first call."""
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)


__all__ = [
    "bind_request_id",
    "configure_logging",
    "get_logger",
    "new_request_id",
    "request_id_var",
]
