"""CLI entry point for the anomaly base-model trainer.

Subcommands:
    train         — train both log + funnel models and export a bundle.
    train-log     — log model only.
    train-funnel  — funnel model only.
    inspect       — print metrics + copy instructions for an existing run.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from time import perf_counter

import click
import orjson
from anomaly_shared.parser.drain3_parser import Drain3Parser
from anomaly_shared.parser.vocab import Vocab

from src.exporter import export_bundle
from src.funnel_trainer import NoFunnelEventsError, train_funnel_model
from src.loader import load_directory
from src.log_trainer import train_log_model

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


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[anomaly-trainer] %(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )


def _materialize_run_config(ctx: click.Context) -> dict[str, object]:
    """Snapshot Click params for inclusion in run_config.json."""
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in ctx.params.items()}


@click.group()
@click.option("-v", "--verbose", is_flag=True, help="Enable DEBUG logging.")
@click.pass_context
def main(ctx: click.Context, verbose: bool) -> None:
    """Anomaly Detection — base model trainer."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose
    _configure_logging(verbose)


def _common_train_options(func: click.decorators.FC) -> click.decorators.FC:
    """Set of CLI options shared by every train* subcommand."""
    func = click.option(
        "--input",
        "input_path",
        type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
        required=True,
        help="Directory containing baseline log files (.jsonl / .log; auto-detected).",
    )(func)
    func = click.option(
        "--output",
        "output_path",
        type=click.Path(file_okay=False, dir_okay=True, path_type=Path),
        required=True,
        help="Directory under which the run-id subfolder will be created.",
    )(func)
    func = click.option("--run-id", required=True, help="Unique name for this run.")(func)
    func = click.option("--epochs", type=int, default=50, show_default=True)(func)
    func = click.option("--batch-size", type=int, default=64, show_default=True)(func)
    func = click.option("--lr", type=float, default=1e-3, show_default=True)(func)
    func = click.option(
        "--device",
        type=click.Choice(["cpu", "cuda"]),
        default="cpu",
        show_default=True,
    )(func)
    func = click.option("--seed", type=int, default=42, show_default=True)(func)
    return click.option(
        "--log-format",
        default=None,
        help="Override regex for plain-text .log files (see loader.py).",
    )(func)


@main.command("train")
@_common_train_options
@click.option(
    "--skip-funnel/--no-skip-funnel",
    default=False,
    help="Skip funnel-model training even if funnel events are present.",
)
@click.pass_context
def cmd_train(
    ctx: click.Context,
    input_path: Path,
    output_path: Path,
    run_id: str,
    epochs: int,
    batch_size: int,
    lr: float,
    device: str,
    seed: int,
    log_format: str | None,
    skip_funnel: bool,
) -> None:
    """Train both log + funnel models end to end and export the bundle."""
    overall_start = perf_counter()

    click.echo(f"→ Loading events from {input_path}")
    events = list(load_directory(input_path, pattern=log_format))
    if not events:
        click.echo("no events found in input — nothing to train", err=True)
        sys.exit(2)
    click.echo(f"  loaded {len(events):,} events")

    vocab = Vocab()
    drain3_state = output_path / "_state" / f"{run_id}.drain3"
    drain3_state.parent.mkdir(parents=True, exist_ok=True)
    parser = Drain3Parser(drain3_state, vocab)

    click.echo("→ Training log model")
    log_model, log_metrics = train_log_model(
        events,
        parser,
        vocab,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
        seed=seed,
    )
    click.echo(
        f"  final train/val loss: "
        f"{log_metrics.final_train_loss:.4f} / {log_metrics.final_val_loss:.4f}",
    )

    funnel_model = None
    funnel_metrics = None
    baseline = None
    if not skip_funnel:
        click.echo("→ Training funnel model")
        try:
            funnel_model, baseline, funnel_metrics = train_funnel_model(
                events,
                funnel_events=list(DEFAULT_FUNNEL_EVENTS),
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                device=device,
                seed=seed,
            )
            click.echo(
                f"  final train/val loss: "
                f"{funnel_metrics.final_train_loss:.4f} / "
                f"{funnel_metrics.final_val_loss:.4f}",
            )
        except NoFunnelEventsError as exc:
            click.echo(f"  skipped (no funnel data): {exc}", err=True)

    click.echo(f"→ Writing bundle to {output_path / run_id}")
    result = export_bundle(
        output_path,
        run_id,
        log_model=log_model,
        funnel_model=funnel_model,
        vocab=vocab,
        drain3_parser=parser,
        baseline=baseline,
        log_metrics=log_metrics,
        funnel_metrics=funnel_metrics,
        run_config=_materialize_run_config(ctx),
    )

    click.echo(f"\n✓ Bundle ready: {result.run_dir}")
    click.echo(f"  files: {len(result.files)}")
    click.echo(f"  total time: {perf_counter() - overall_start:.1f}s")
    click.echo(f"\nNext steps: see {result.run_dir / 'README.txt'}")


@main.command("inspect")
@click.option(
    "--run",
    "run_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    required=True,
)
def cmd_inspect(run_dir: Path) -> None:
    """Print metrics and copy instructions for an existing run."""
    metrics_path = run_dir / "train_metrics.json"
    if not metrics_path.exists():
        click.echo(f"train_metrics.json not found in {run_dir}", err=True)
        sys.exit(2)
    metrics = orjson.loads(metrics_path.read_bytes())
    click.echo(f"Run dir: {run_dir}")
    log_section = metrics.get("log", {})
    if log_section:
        click.echo(
            f"  log model — final train: {log_section.get('final_train_loss')!s:.10}, "
            f"val: {log_section.get('final_val_loss')!s:.10}, "
            f"epochs: {len(log_section.get('epochs', []))}",
        )
    funnel_section = metrics.get("funnel")
    if funnel_section:
        click.echo(
            f"  funnel model — final train: {funnel_section.get('final_train_loss')!s:.10}, "
            f"val: {funnel_section.get('final_val_loss')!s:.10}",
        )
    readme = run_dir / "README.txt"
    if readme.exists():
        click.echo("\n" + readme.read_text(encoding="utf-8"))


if __name__ == "__main__":  # pragma: no cover
    main(obj={})
