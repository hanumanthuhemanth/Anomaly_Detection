"""Tests for the Click-based CLI in src/cli.py.

Uses click.testing.CliRunner to drive the trainer programmatically with
minimum-size synthetic input. Covers train / inspect, error paths, and
logging configuration.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import orjson
import pytest
from click.testing import CliRunner

from src.cli import _configure_logging, main

# ─── helpers ───────────────────────────────────────────────────────────────────


def _write_jsonl_fixture(path: Path, count: int = 150) -> None:
    """Write a small but valid JSONL log stream to ``path``.

    Enough events that ``train_log_model`` produces a usable training set, with
    rotating message templates so Drain3 produces > 1 template.
    """
    templates = [
        "GET /api/v1/items 200 in 12ms",
        "POST /api/v1/orders 201 in 34ms",
        "auth-service issued token for user {u}",
        "payment charge ${a} succeeded",
        "payment gateway retry attempt {n}",
        "cache hit ratio {p} percent",
    ]
    base = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    lines: list[str] = []
    for i in range(count):
        msg = templates[i % len(templates)].format(u=f"u{i}", a=10 + i, n=i % 3, p=80 + i % 20)
        rec = {
            "timestamp": (base + timedelta(seconds=i)).isoformat(),
            "level": "INFO",
            "service": "payment-service",
            "message": msg,
        }
        lines.append(json.dumps(rec))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ─── _configure_logging ────────────────────────────────────────────────────────


def test_configure_logging_verbose_sets_debug(caplog: pytest.LogCaptureFixture) -> None:
    import logging

    _configure_logging(verbose=True)
    assert logging.getLogger().level == logging.DEBUG


def test_configure_logging_normal_sets_info() -> None:
    import logging

    _configure_logging(verbose=False)
    assert logging.getLogger().level == logging.INFO


# ─── train command ─────────────────────────────────────────────────────────────


def test_train_command_success_produces_bundle(
    tmp_inputs: Path,
    tmp_outputs: Path,
) -> None:
    _write_jsonl_fixture(tmp_inputs / "baseline.jsonl", count=180)
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "train",
            "--input",
            str(tmp_inputs),
            "--output",
            str(tmp_outputs),
            "--run-id",
            "cli-test",
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--skip-funnel",
        ],
        obj={},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    bundle = tmp_outputs / "cli-test"
    assert (bundle / "model_log_base.pt").exists()
    assert (bundle / "vocab.json").exists()
    assert (bundle / "manifest.sha256").exists()
    assert (bundle / "README.txt").exists()
    # Non-skipped funnel artefact must NOT be present given --skip-funnel.
    assert not (bundle / "model_funnel_base.pt").exists()


def test_train_command_no_events_exits_non_zero(tmp_inputs: Path, tmp_outputs: Path) -> None:
    # Inputs dir present but completely empty.
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "train",
            "--input",
            str(tmp_inputs),
            "--output",
            str(tmp_outputs),
            "--run-id",
            "empty",
            "--epochs",
            "1",
            "--skip-funnel",
        ],
        obj={},
    )
    assert result.exit_code != 0
    assert "no events found" in result.output


def test_train_command_existing_run_id_fails(tmp_inputs: Path, tmp_outputs: Path) -> None:
    _write_jsonl_fixture(tmp_inputs / "baseline.jsonl", count=180)
    (tmp_outputs / "dup").mkdir()
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "train",
            "--input",
            str(tmp_inputs),
            "--output",
            str(tmp_outputs),
            "--run-id",
            "dup",
            "--epochs",
            "1",
            "--skip-funnel",
        ],
        obj={},
    )
    assert result.exit_code != 0


def test_train_command_skipped_funnel_emits_skipped_message(
    tmp_inputs: Path,
    tmp_outputs: Path,
) -> None:
    # Default --no-skip-funnel: trainer will try funnel training, find no funnel
    # data, log "skipped", and finish with the log model only.
    _write_jsonl_fixture(tmp_inputs / "baseline.jsonl", count=180)
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "train",
            "--input",
            str(tmp_inputs),
            "--output",
            str(tmp_outputs),
            "--run-id",
            "no-funnel-data",
            "--epochs",
            "2",
            "--batch-size",
            "16",
        ],
        obj={},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    # Funnel model file should not be present because the input has no funnel events.
    assert not (tmp_outputs / "no-funnel-data" / "model_funnel_base.pt").exists()


def test_train_command_requires_input_directory() -> None:
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "train",
            "--input",
            "/nonexistent/path/abc123",
            "--output",
            "/tmp/out",
            "--run-id",
            "missing",
            "--skip-funnel",
        ],
        obj={},
    )
    assert result.exit_code != 0


def test_train_command_with_verbose_flag(tmp_inputs: Path, tmp_outputs: Path) -> None:
    _write_jsonl_fixture(tmp_inputs / "baseline.jsonl", count=180)
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "-v",
            "train",
            "--input",
            str(tmp_inputs),
            "--output",
            str(tmp_outputs),
            "--run-id",
            "v-test",
            "--epochs",
            "1",
            "--batch-size",
            "16",
            "--skip-funnel",
        ],
        obj={},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output


# ─── inspect command ───────────────────────────────────────────────────────────


def test_inspect_command_prints_metrics(tmp_outputs: Path) -> None:
    # Set up a minimal run-dir manually with a train_metrics.json + README.
    run_dir = tmp_outputs / "for-inspect"
    run_dir.mkdir()
    metrics = {
        "log": {
            "final_train_loss": 0.5,
            "final_val_loss": 0.55,
            "epochs": [{"epoch": 1, "train_loss": 0.5, "val_loss": 0.55}],
        },
    }
    (run_dir / "train_metrics.json").write_bytes(orjson.dumps(metrics))
    (run_dir / "README.txt").write_text("copy instructions here", encoding="utf-8")

    runner = CliRunner()
    result = runner.invoke(main, ["inspect", "--run", str(run_dir)], obj={})
    assert result.exit_code == 0, result.output
    assert "log model" in result.output
    assert "copy instructions" in result.output


def test_inspect_command_missing_metrics_file_fails(tmp_outputs: Path) -> None:
    run_dir = tmp_outputs / "no-metrics"
    run_dir.mkdir()
    runner = CliRunner()
    result = runner.invoke(main, ["inspect", "--run", str(run_dir)], obj={})
    assert result.exit_code != 0
    assert "train_metrics.json not found" in result.output


def test_inspect_command_handles_funnel_section(tmp_outputs: Path) -> None:
    run_dir = tmp_outputs / "with-funnel"
    run_dir.mkdir()
    metrics = {
        "log": {"final_train_loss": 1.0, "final_val_loss": 1.1, "epochs": []},
        "funnel": {"final_train_loss": 0.7, "final_val_loss": 0.8, "epochs": []},
    }
    (run_dir / "train_metrics.json").write_bytes(orjson.dumps(metrics))
    runner = CliRunner()
    result = runner.invoke(main, ["inspect", "--run", str(run_dir)], obj={})
    assert result.exit_code == 0, result.output
    assert "funnel model" in result.output
