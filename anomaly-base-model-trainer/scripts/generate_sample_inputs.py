#!/usr/bin/env python
"""CLI: populate inputs/baseline/ with synthetic logs (both .jsonl and .log).

Replaces the contents of the output dir with freshly generated synthetic
baseline traffic. Operators replace these files with their real logs when
ready; the trainer auto-detects file format by extension.

Usage:
    python scripts/generate_sample_inputs.py \
        --out ./inputs/baseline/ --days 14 --rate 200 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import orjson

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sample_data import generate_baseline

if TYPE_CHECKING:
    from anomaly_shared.schemas.log_event import LogEvent

_LOG_LINE_FMT: str = "{ts} {level:<8} {service:<24} {message}"


def _write_jsonl(events: list[LogEvent], path: Path) -> None:
    with path.open("wb") as fh:
        for ev in events:
            fh.write(orjson.dumps(ev.model_dump(mode="json")) + b"\n")


def _write_logfmt(events: list[LogEvent], path: Path) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(
                _LOG_LINE_FMT.format(
                    ts=ev.timestamp.isoformat(),
                    level=ev.level,
                    service=ev.service,
                    message=ev.message,
                )
                + "\n",
            )


def _write_funnel_only(events: list[LogEvent], path: Path) -> None:
    with path.open("wb") as fh:
        for ev in events:
            if ev.event_name is not None:
                fh.write(orjson.dumps(ev.model_dump(mode="json")) + b"\n")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point — write synthetic baseline files into ``--out``."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic baseline log files for the anomaly trainer.",
    )
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument("--days", type=int, default=14, help="number of days to cover")
    parser.add_argument("--rate", type=int, default=200, help="peak events per minute")
    parser.add_argument("--seed", type=int, default=42, help="reproducibility seed")
    parser.add_argument(
        "--end",
        type=datetime.fromisoformat,
        default=None,
        help="end timestamp (ISO 8601). Default: current UTC time.",
    )
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)

    end_ts = args.end if args.end is not None else datetime.now(tz=UTC)
    print(
        f"Generating {args.days} days of baseline at {args.rate} ev/min peak (seed={args.seed}) "
        f"ending at {end_ts.isoformat()}",
    )
    events = list(generate_baseline(
        days=args.days,
        rate_per_min=args.rate,
        start=end_ts,
        seed=args.seed,
    ))
    print(f"  generated {len(events):,} events")

    jsonl_path = args.out / "baseline_logs.jsonl"
    log_path = args.out / "baseline_logs.log"
    funnel_path = args.out / "funnel_events.jsonl"

    _write_jsonl(events, jsonl_path)
    _write_logfmt(events, log_path)
    _write_funnel_only(events, funnel_path)

    print(f"  wrote {jsonl_path}  ({jsonl_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  wrote {log_path}   ({log_path.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"  wrote {funnel_path} ({funnel_path.stat().st_size / 1024 / 1024:.1f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
