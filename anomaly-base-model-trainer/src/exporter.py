"""Write the trainer's 7-file artifact bundle that the detector consumes.

Bundle layout (under ``outputs/<run-id>/``):

    model_log_base.pt        state_dict of the log-anomaly model
    model_funnel_base.pt     state_dict of the funnel model (omitted if skip-funnel)
    vocab.json               template + service vocab
    drain3_state.bin         Drain3 mining tree (continued in the detector)
    train_metrics.json       per-epoch metrics + baseline + sample counts
    run_config.json          exact CLI args + library versions used
    manifest.sha256          per-file sha256 sums
    README.txt               copy-instructions for the operator
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

import orjson
import torch

if TYPE_CHECKING:
    from pathlib import Path

    from anomaly_shared.models.hybrid_model import HybridAnomalyModel
    from anomaly_shared.parser.drain3_parser import Drain3Parser
    from anomaly_shared.parser.vocab import Vocab

    from src.baseline_computer import InMemoryBaselineStore
    from src.log_trainer import TrainMetrics

_logger = logging.getLogger(__name__)

_LOG_MODEL_FILE: str = "model_log_base.pt"
_FUNNEL_MODEL_FILE: str = "model_funnel_base.pt"
_VOCAB_FILE: str = "vocab.json"
_DRAIN3_FILE: str = "drain3_state.bin"
_METRICS_FILE: str = "train_metrics.json"
_CONFIG_FILE: str = "run_config.json"
_MANIFEST_FILE: str = "manifest.sha256"
_README_FILE: str = "README.txt"

_HASH_BUF_SIZE: int = 1024 * 1024  # 1 MiB read buffer


@dataclass
class BundleResult:
    """Summary of an export operation, returned to the CLI."""

    run_dir: Path
    files: list[str]
    sha256: dict[str, str]


def _sha256_of(path: Path) -> str:
    """Streamed sha256 of a (potentially large) file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_BUF_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    """Write ``data`` to a temp file then rename atomically over ``target``."""
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        tmp.write_bytes(data)
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _lib_versions() -> dict[str, str]:
    out: dict[str, str] = {"python": sys.version.split(" ", maxsplit=1)[0]}
    for pkg in ("torch", "numpy", "pydantic", "drain3", "anomaly-shared"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "unknown"
    return out


def export_bundle(  # noqa: PLR0913
    out_root: Path,
    run_id: str,
    *,
    log_model: HybridAnomalyModel,
    funnel_model: HybridAnomalyModel | None,
    vocab: Vocab,
    drain3_parser: Drain3Parser,
    baseline: InMemoryBaselineStore | None,
    log_metrics: TrainMetrics,
    funnel_metrics: TrainMetrics | None,
    run_config: dict[str, object],
) -> BundleResult:
    """Write the artifact bundle. Raises if ``run_id`` directory already exists.

    Returns a ``BundleResult`` with each filename + sha256 sum.
    """
    if "/" in run_id or "\\" in run_id or ".." in run_id:
        msg = f"invalid run_id: {run_id!r}"
        raise ValueError(msg)

    run_dir = out_root / run_id
    if run_dir.exists():
        msg = f"output directory already exists, refusing to overwrite: {run_dir}"
        raise FileExistsError(msg)
    run_dir.mkdir(parents=True, exist_ok=False)

    # ── Model state_dicts ────────────────────────────────────────────────
    torch.save(log_model.state_dict(), run_dir / _LOG_MODEL_FILE)
    files = [_LOG_MODEL_FILE]
    if funnel_model is not None:
        torch.save(funnel_model.state_dict(), run_dir / _FUNNEL_MODEL_FILE)
        files.append(_FUNNEL_MODEL_FILE)

    # ── Vocab ────────────────────────────────────────────────────────────
    vocab.save(run_dir / _VOCAB_FILE)
    files.append(_VOCAB_FILE)

    # ── Drain3 state ─────────────────────────────────────────────────────
    drain3_parser.save()
    # Copy the parser's state file into the bundle.
    src_state = drain3_parser._state_file  # noqa: SLF001  (purpose-built accessor)
    if src_state.exists():
        shutil.copy2(src_state, run_dir / _DRAIN3_FILE)
        files.append(_DRAIN3_FILE)

    # ── Metrics ──────────────────────────────────────────────────────────
    metrics_payload: dict[str, object] = {"log": log_metrics.to_dict()}
    if funnel_metrics is not None and baseline is not None:
        metrics_payload["funnel"] = funnel_metrics.to_dict()
        # Serialize seasonality keys as 'weekday|hour|event' strings (JSON-safe).
        metrics_payload["funnel_baseline"] = {
            f"{wk}|{hr}|{ev}": list(stats)
            for (wk, hr, ev), stats in baseline.export_for_seeding().items()
        }
    _atomic_write_bytes(
        run_dir / _METRICS_FILE,
        orjson.dumps(metrics_payload, option=orjson.OPT_INDENT_2),
    )
    files.append(_METRICS_FILE)

    # ── Run config ───────────────────────────────────────────────────────
    config = {"run_id": run_id, "args": run_config, "versions": _lib_versions()}
    _atomic_write_bytes(
        run_dir / _CONFIG_FILE,
        orjson.dumps(config, option=orjson.OPT_INDENT_2),
    )
    files.append(_CONFIG_FILE)

    # ── README ───────────────────────────────────────────────────────────
    readme = _generate_readme(run_id, files, has_funnel=funnel_model is not None)
    (run_dir / _README_FILE).write_text(readme, encoding="utf-8")
    files.append(_README_FILE)

    # ── Manifest (sha256 sums) ───────────────────────────────────────────
    hashes: dict[str, str] = {}
    for name in files:
        hashes[name] = _sha256_of(run_dir / name)
    manifest_lines = [f"{hashes[name]}  {name}\n" for name in files]
    (run_dir / _MANIFEST_FILE).write_text("".join(manifest_lines), encoding="utf-8")
    files.append(_MANIFEST_FILE)
    hashes[_MANIFEST_FILE] = _sha256_of(run_dir / _MANIFEST_FILE)

    return BundleResult(run_dir=run_dir, files=files, sha256=hashes)


def _generate_readme(run_id: str, files: list[str], *, has_funnel: bool) -> str:
    """Produce the operator-facing copy instructions printed alongside the bundle."""
    funnel_line = (
        f"    {_FUNNEL_MODEL_FILE}  → anomaly-detector/data/models/{_FUNNEL_MODEL_FILE}\n"
        if has_funnel
        else "    (funnel model omitted — --skip-funnel was passed)\n"
    )
    return (
        f"Anomaly Detection — base model bundle\n"
        f"Run ID: {run_id}\n"
        f"Files: {len(files)}\n\n"
        "To deploy this bundle into a running detector:\n\n"
        "  1. Stop the detector (or have a coordinator ready to rollback if it fails).\n"
        "  2. Copy the model files into the detector's data/models/ directory:\n\n"
        f"    {_LOG_MODEL_FILE}     → anomaly-detector/data/models/{_LOG_MODEL_FILE}\n"
        f"{funnel_line}"
        f"    {_VOCAB_FILE}        → anomaly-detector/data/models/{_VOCAB_FILE}\n"
        f"    {_DRAIN3_FILE}  → anomaly-detector/data/models/{_DRAIN3_FILE}\n"
        f"    {_METRICS_FILE}  → anomaly-detector/data/history/train_log.json\n\n"
        "  3. Edit anomaly-detector/data/models/latest.txt to point at the\n"
        f"     new {_LOG_MODEL_FILE}.\n"
        "  4. Restart the detector (or trigger POST /dashboard/model/rollback).\n\n"
        "Verify the sha256 sums in manifest.sha256 if you copied the files\n"
        "between hosts.\n"
    )


__all__ = ["BundleResult", "export_bundle"]
