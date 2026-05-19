"""End-to-end test for the trainer CLI (T3.12).

Runs the full `anomaly-trainer train` against a synthetic JSONL fixture
that contains both system log lines (varied templates) and funnel events
in sufficient quantity to populate at least one 30-minute window. Asserts
the resulting bundle is complete and the saved state_dict can be loaded
into a freshly-instantiated HybridAnomalyModel.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import orjson
import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.feature_engine import FEAT_DIM
from click.testing import CliRunner

from src.cli import main


def _write_full_fixture(path: Path, *, log_lines: int = 500, funnel_minutes: int = 90) -> None:
    """Write a JSONL stream covering both system logs and funnel events.

    Funnel events span ``funnel_minutes`` consecutive minutes so the funnel
    trainer has at least WINDOW_MINUTES + buffer to slide a window.
    """
    base = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
    templates = [
        "GET /api/v1/items 200 in 12ms",
        "POST /api/v1/orders 201 in 34ms",
        "auth-service issued token for user {u}",
        "payment charge ${a} succeeded",
        "payment gateway retry attempt {n}",
        "cache hit ratio {p} percent",
    ]
    funnel_names = ["page_view", "add_to_cart", "purchase"]
    records: list[dict[str, object]] = []

    for i in range(log_lines):
        msg = templates[i % len(templates)].format(u=f"u{i}", a=10 + i, n=i % 3, p=80 + i % 20)
        records.append(
            {
                "timestamp": (base + timedelta(seconds=i)).isoformat(),
                "level": "INFO",
                "service": "payment-service",
                "message": msg,
            },
        )
    for m in range(funnel_minutes):
        for k in range(6):
            ev = funnel_names[k % len(funnel_names)]
            records.append(
                {
                    "timestamp": (base + timedelta(minutes=m, seconds=k * 10)).isoformat(),
                    "level": "INFO",
                    "service": "frontend",
                    "message": f"user clicked {ev}",
                    "event_name": ev,
                },
            )

    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def test_full_cli_e2e_produces_loadable_bundle(
    tmp_inputs: Path,
    tmp_outputs: Path,
) -> None:
    _write_full_fixture(tmp_inputs / "baseline.jsonl")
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
            "e2e",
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

    bundle = tmp_outputs / "e2e"

    # Every expected file is present.
    required = [
        "model_log_base.pt",
        "vocab.json",
        "drain3_state.bin",
        "train_metrics.json",
        "run_config.json",
        "README.txt",
        "manifest.sha256",
    ]
    for name in required:
        assert (bundle / name).exists(), f"missing {name}"

    # Manifest checksums match.
    manifest_text = (bundle / "manifest.sha256").read_text(encoding="utf-8")
    for line in manifest_text.strip().splitlines():
        expected_hash, name = line.split("  ", 1)
        actual = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        assert actual == expected_hash, f"checksum mismatch for {name}"

    # The saved state_dict loads cleanly into a fresh HybridAnomalyModel.
    state = torch.load(bundle / "model_log_base.pt", weights_only=True)
    fresh = HybridAnomalyModel(input_dim=FEAT_DIM)
    fresh.load_state_dict(state)
    fresh.eval()
    with torch.no_grad():
        x = torch.zeros(1, 20, FEAT_DIM)
        score = fresh(x)
    assert score.shape == (1, 1)
    assert torch.isfinite(score).all()

    # train_metrics.json shape sanity.
    metrics = orjson.loads((bundle / "train_metrics.json").read_bytes())
    assert "log" in metrics
    assert "epochs" in metrics["log"]
    assert len(metrics["log"]["epochs"]) == 2

    # run_config.json captures the CLI args verbatim.
    cfg = orjson.loads((bundle / "run_config.json").read_bytes())
    assert cfg["run_id"] == "e2e"
    assert cfg["args"]["epochs"] == 2


@pytest.mark.parametrize("epochs", [1, 2])
def test_full_cli_e2e_under_varied_epoch_counts(
    tmp_inputs: Path,
    tmp_outputs: Path,
    epochs: int,
) -> None:
    """Smoke check that varying --epochs doesn't break end-to-end serialization."""
    _write_full_fixture(tmp_inputs / "baseline.jsonl")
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
            f"e2e-{epochs}",
            "--epochs",
            str(epochs),
            "--batch-size",
            "16",
            "--skip-funnel",
        ],
        obj={},
        catch_exceptions=False,
    )
    assert result.exit_code == 0, result.output
    assert (tmp_outputs / f"e2e-{epochs}" / "model_log_base.pt").exists()
