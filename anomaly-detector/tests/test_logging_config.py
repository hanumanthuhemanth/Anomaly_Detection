"""Tests for app/logging_config.py + the request id middleware."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

import pytest
import structlog

from app.logging_config import (
    _shared_processors,
    bind_request_id,
    configure_logging,
    get_logger,
    new_request_id,
    request_id_var,
)


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import app.config

    app.config._settings = None
    monkeypatch.setenv("API_KEY", "test-api-key-32-hex-chars-AAAAAAAAAAAAAAAAA")
    monkeypatch.setenv("JWT_SECRET", "test-jwt-secret-32-hex-chars-AAAAAAAAAAA")
    monkeypatch.setenv("ADMIN_USER", "admin")
    monkeypatch.setenv(
        "ADMIN_PASSWORD_HASH",
        "$2b$12$placeholderhashforunittests0000000000000000000000",
    )
    monkeypatch.setenv("EMAIL_HOST", "smtp.example.test")
    monkeypatch.setenv("EMAIL_USER", "u")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")
    monkeypatch.setenv("EMAIL_TO", "to@example.test")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("LOG_BUFFER_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALERT_DB_PATH", str(tmp_path / "alerts.db"))
    monkeypatch.setenv("HISTORY_DIR", str(tmp_path / "hist"))
    monkeypatch.setenv("ALLOWED_IPS", "")
    request_id_var.set(None)


@pytest.fixture
def capture_logs() -> io.StringIO:
    """Replace the root JSON handler with one writing to a captured buffer."""
    configure_logging()
    buf = io.StringIO()
    root = logging.getLogger()
    for h in list(root.handlers):
        root.removeHandler(h)
    new_handler = logging.StreamHandler(buf)
    new_handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=_shared_processors(),
            processor=structlog.processors.JSONRenderer(),
        ),
    )
    root.addHandler(new_handler)
    root.setLevel(logging.INFO)
    return buf


def _last_json(buf: io.StringIO) -> dict[str, object]:
    out = buf.getvalue().strip().splitlines()
    assert out, "no log output captured"
    return json.loads(out[-1])


def test_log_record_is_json(capture_logs: io.StringIO) -> None:
    logging.getLogger("mod-a").info("plain_stdlib_event", extra={"foo": "bar"})
    record = _last_json(capture_logs)
    assert record["event"] == "plain_stdlib_event"
    assert record["level"] == "info"
    assert record["foo"] == "bar"
    assert "timestamp" in record


def test_logger_name_in_record(capture_logs: io.StringIO) -> None:
    logging.getLogger("svc.module").info("named_event")
    record = _last_json(capture_logs)
    assert record["logger"] == "svc.module"


def test_structlog_native_call_renders_json(capture_logs: io.StringIO) -> None:
    log = get_logger("native")
    log.info("native_event", svc="svc-a")
    record = _last_json(capture_logs)
    assert record["event"] == "native_event"
    assert record["svc"] == "svc-a"


def test_request_id_propagates_into_record(capture_logs: io.StringIO) -> None:
    bind_request_id("rid-12345")
    try:
        logging.getLogger(__name__).info("with_rid")
        record = _last_json(capture_logs)
        assert record["request_id"] == "rid-12345"
    finally:
        bind_request_id(None)


def test_request_id_absent_when_not_bound(capture_logs: io.StringIO) -> None:
    request_id_var.set(None)
    logging.getLogger(__name__).info("no_rid")
    record = _last_json(capture_logs)
    assert "request_id" not in record


async def test_context_var_survives_awaits(capture_logs: io.StringIO) -> None:
    """The ContextVar binding must persist through asyncio.sleep + child tasks."""
    bind_request_id("ctx-abc")
    try:
        await asyncio.sleep(0)

        async def _inner() -> None:
            logging.getLogger(__name__).info("inside_inner")

        await asyncio.create_task(_inner())
        rid = request_id_var.get()
    finally:
        bind_request_id(None)
    assert rid == "ctx-abc"
    record = _last_json(capture_logs)
    assert record["request_id"] == "ctx-abc"


def test_new_request_id_returns_hex_uuid() -> None:
    rid = new_request_id()
    assert isinstance(rid, str)
    assert len(rid) == 32
    int(rid, 16)


def test_log_to_file_handler_added_when_env_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOG_TO_FILE", "1")
    import app.config

    app.config._settings = None
    settings = app.config.get_settings()
    configure_logging(settings)
    root = logging.getLogger()
    file_handlers = [h for h in root.handlers if isinstance(h, TimedRotatingFileHandler)]
    assert len(file_handlers) == 1
    assert Path(file_handlers[0].baseFilename).name == "detector.log"
    # Cleanup so other tests don't keep the file handler.
    for h in file_handlers:
        root.removeHandler(h)
        h.close()


def _raise_boom() -> None:
    msg = "boom"
    raise RuntimeError(msg)


def test_exception_traceback_renders_into_record(capture_logs: io.StringIO) -> None:
    log = logging.getLogger(__name__)
    try:
        _raise_boom()
    except RuntimeError:
        log.exception("boom_event")
    record = _last_json(capture_logs)
    assert "exception" in record
    assert "RuntimeError" in record["exception"]


def test_unrelated_loggers_share_the_handler(capture_logs: io.StringIO) -> None:
    """Every child logger inherits the root JSON handler."""
    logging.getLogger("svc.alerting").info("a")
    logging.getLogger("svc.ingest").info("b")
    lines = [
        json.loads(line) for line in capture_logs.getvalue().splitlines() if line.strip()
    ]
    assert {r["logger"] for r in lines} == {"svc.alerting", "svc.ingest"}
