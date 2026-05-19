"""Tests for the export_bundle() artifact writer.

Covers: round-trip, manifest correctness, refusal to overwrite, run-id
validation, atomic write under failure injection, funnel-omission path.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import patch

import orjson
import pytest
import torch
from anomaly_shared.models.hybrid_model import HybridAnomalyModel
from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.feature_engine import FEAT_DIM
from anomaly_shared.parser.vocab import Vocab

from src.baseline_computer import InMemoryBaselineStore
from src.exporter import (
    BundleResult,
    _atomic_write_bytes,
    _sha256_of,
    export_bundle,
)
from src.log_trainer import EpochMetrics, TrainMetrics

# ─── fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture
def log_model() -> HybridAnomalyModel:
    return HybridAnomalyModel(input_dim=FEAT_DIM, hidden_dim=32, n_heads=2, lstm_layers=1)


@pytest.fixture
def funnel_model() -> HybridAnomalyModel:
    return HybridAnomalyModel(input_dim=4, hidden_dim=32, n_heads=2, lstm_layers=1)


@pytest.fixture
def parser(tmp_path: Path) -> Drain3Parser:
    vocab = Vocab()
    return Drain3Parser(tmp_path / "drain3_state.bin", vocab)


@pytest.fixture
def vocab() -> Vocab:
    v = Vocab()
    v.add_template("hello world")
    v.add_template("payment gateway timeout")
    v.add_service("payment-service")
    return v


@pytest.fixture
def log_metrics() -> TrainMetrics:
    m = TrainMetrics(total_sequences=42)
    m.epochs.append(
        EpochMetrics(epoch=1, train_loss=1.5, val_loss=1.4, epoch_time_sec=2.1, lr=1e-3),
    )
    m.epochs.append(
        EpochMetrics(epoch=2, train_loss=1.2, val_loss=1.1, epoch_time_sec=2.0, lr=1e-3),
    )
    m.final_train_loss = 1.2
    m.final_val_loss = 1.1
    return m


@pytest.fixture
def funnel_metrics() -> TrainMetrics:
    m = TrainMetrics(total_sequences=10)
    m.epochs.append(
        EpochMetrics(epoch=1, train_loss=0.8, val_loss=0.9, epoch_time_sec=1.5, lr=1e-3),
    )
    m.final_train_loss = 0.8
    m.final_val_loss = 0.9
    return m


@pytest.fixture
def baseline() -> InMemoryBaselineStore:
    return InMemoryBaselineStore({(0, 0, "page_view"): (10.0, 2.0)})


# ─── happy-path round-trip ─────────────────────────────────────────────────────


def test_bundle_writes_all_files_with_funnel(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    funnel_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
    funnel_metrics: TrainMetrics,
    baseline: InMemoryBaselineStore,
) -> None:
    result = export_bundle(
        tmp_outputs,
        "v1",
        log_model=log_model,
        funnel_model=funnel_model,
        vocab=vocab,
        drain3_parser=parser,
        baseline=baseline,
        log_metrics=log_metrics,
        funnel_metrics=funnel_metrics,
        run_config={"epochs": 2, "batch_size": 16},
    )
    assert isinstance(result, BundleResult)
    expected = {
        "model_log_base.pt",
        "model_funnel_base.pt",
        "vocab.json",
        "drain3_state.bin",
        "train_metrics.json",
        "run_config.json",
        "README.txt",
        "manifest.sha256",
    }
    assert expected.issubset(set(result.files))
    for name in expected:
        assert (result.run_dir / name).exists()


def test_bundle_omits_funnel_model_when_skip(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
) -> None:
    result = export_bundle(
        tmp_outputs,
        "no-funnel",
        log_model=log_model,
        funnel_model=None,
        vocab=vocab,
        drain3_parser=parser,
        baseline=None,
        log_metrics=log_metrics,
        funnel_metrics=None,
        run_config={"epochs": 1},
    )
    assert "model_funnel_base.pt" not in result.files
    assert not (result.run_dir / "model_funnel_base.pt").exists()
    # README must indicate funnel was skipped.
    readme = (result.run_dir / "README.txt").read_text(encoding="utf-8")
    assert "--skip-funnel" in readme


def test_manifest_hashes_match_files(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
) -> None:
    result = export_bundle(
        tmp_outputs,
        "hash-check",
        log_model=log_model,
        funnel_model=None,
        vocab=vocab,
        drain3_parser=parser,
        baseline=None,
        log_metrics=log_metrics,
        funnel_metrics=None,
        run_config={},
    )
    manifest_text = (result.run_dir / "manifest.sha256").read_text(encoding="utf-8")
    for line in manifest_text.strip().splitlines():
        expected_hash, name = line.split("  ", 1)
        actual = hashlib.sha256((result.run_dir / name).read_bytes()).hexdigest()
        assert actual == expected_hash, f"hash mismatch for {name}"


def test_run_config_json_includes_args_and_versions(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
) -> None:
    result = export_bundle(
        tmp_outputs,
        "cfg",
        log_model=log_model,
        funnel_model=None,
        vocab=vocab,
        drain3_parser=parser,
        baseline=None,
        log_metrics=log_metrics,
        funnel_metrics=None,
        run_config={"epochs": 5, "lr": 1e-3},
    )
    cfg = orjson.loads((result.run_dir / "run_config.json").read_bytes())
    assert cfg["run_id"] == "cfg"
    assert cfg["args"]["epochs"] == 5
    assert cfg["args"]["lr"] == 1e-3
    assert "python" in cfg["versions"]
    assert "torch" in cfg["versions"]


def test_metrics_json_includes_funnel_baseline_when_present(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    funnel_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
    funnel_metrics: TrainMetrics,
    baseline: InMemoryBaselineStore,
) -> None:
    result = export_bundle(
        tmp_outputs,
        "metrics",
        log_model=log_model,
        funnel_model=funnel_model,
        vocab=vocab,
        drain3_parser=parser,
        baseline=baseline,
        log_metrics=log_metrics,
        funnel_metrics=funnel_metrics,
        run_config={},
    )
    metrics = orjson.loads((result.run_dir / "train_metrics.json").read_bytes())
    assert "log" in metrics
    assert "funnel" in metrics
    assert "funnel_baseline" in metrics
    # Keys serialized as "weekday|hour|event" strings.
    assert any("|" in key for key in metrics["funnel_baseline"])


def test_state_dict_round_trip(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
) -> None:
    result = export_bundle(
        tmp_outputs,
        "roundtrip",
        log_model=log_model,
        funnel_model=None,
        vocab=vocab,
        drain3_parser=parser,
        baseline=None,
        log_metrics=log_metrics,
        funnel_metrics=None,
        run_config={},
    )
    loaded = torch.load(result.run_dir / "model_log_base.pt", weights_only=True)
    # Fresh model must use the same hyperparameters the fixture was built with
    # (see ``log_model`` fixture above) or state_dict shapes won't match.
    fresh = HybridAnomalyModel(input_dim=FEAT_DIM, hidden_dim=32, n_heads=2, lstm_layers=1)
    fresh.load_state_dict(loaded)
    # Forward pass should succeed without shape errors.
    x = torch.zeros(1, 20, FEAT_DIM)
    out = fresh(x)
    assert out.shape == (1, 1)


# ─── failure modes ─────────────────────────────────────────────────────────────


def test_existing_run_dir_refuses_overwrite(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
) -> None:
    (tmp_outputs / "dup").mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        export_bundle(
            tmp_outputs,
            "dup",
            log_model=log_model,
            funnel_model=None,
            vocab=vocab,
            drain3_parser=parser,
            baseline=None,
            log_metrics=log_metrics,
            funnel_metrics=None,
            run_config={},
        )


@pytest.mark.parametrize("bad_run_id", ["../escape", "with/slash", "back\\slash"])
def test_invalid_run_id_rejected(
    tmp_outputs: Path,
    log_model: HybridAnomalyModel,
    parser: Drain3Parser,
    vocab: Vocab,
    log_metrics: TrainMetrics,
    bad_run_id: str,
) -> None:
    with pytest.raises(ValueError, match="invalid run_id"):
        export_bundle(
            tmp_outputs,
            bad_run_id,
            log_model=log_model,
            funnel_model=None,
            vocab=vocab,
            drain3_parser=parser,
            baseline=None,
            log_metrics=log_metrics,
            funnel_metrics=None,
            run_config={},
        )


def test_atomic_write_removes_tmp_on_failure(tmp_path: Path) -> None:
    target = tmp_path / "out.json"

    # Force the replace() step to fail; the .tmp file should be cleaned up.
    def boom(self: Path, target: Path) -> Path:
        msg = "simulated rename failure"
        raise OSError(msg)

    with patch.object(Path, "replace", boom), pytest.raises(OSError, match="simulated"):
        _atomic_write_bytes(target, b"payload")

    # Neither the target nor the .tmp should exist after the failure.
    assert not target.exists()
    assert not (target.with_suffix(target.suffix + ".tmp")).exists()


def test_sha256_streaming_matches_hashlib(tmp_path: Path) -> None:
    payload = b"abc" * 100_000
    f = tmp_path / "blob.bin"
    f.write_bytes(payload)
    assert _sha256_of(f) == hashlib.sha256(payload).hexdigest()
