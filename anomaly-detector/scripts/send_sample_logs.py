#!/usr/bin/env python
"""CLI: replay a JSONL file of LogEvents to a running detector's POST /ingest.

Useful for smoke testing the running stack without real production traffic.

Usage:
    python scripts/send_sample_logs.py \
        --file data/sample_streams/normal_traffic.jsonl \
        --url https://localhost \
        --api-key "$API_KEY" \
        --rate 50

Set ``--loop`` to replay forever.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

import httpx
import orjson


async def _send_event(client: httpx.AsyncClient, url: str, line: bytes, headers: dict[str, str]) -> None:
    try:
        payload = orjson.loads(line)
    except orjson.JSONDecodeError as exc:
        print(f"skipping malformed line: {exc.msg}", file=sys.stderr)
        return

    try:
        resp = await client.post(f"{url}/ingest", json=payload, headers=headers, timeout=10.0)
    except httpx.HTTPError as exc:
        print(f"send failed: {exc}", file=sys.stderr)
        return
    if resp.status_code >= 400:
        print(f"server {resp.status_code}: {resp.text[:200]}", file=sys.stderr)


async def _replay(args: argparse.Namespace) -> int:
    path = Path(args.file)
    if not path.exists():
        print(f"file not found: {path}", file=sys.stderr)
        return 2

    headers = {"Authorization": f"Bearer {args.api_key}"}
    interval = 1.0 / max(args.rate, 1)

    async with httpx.AsyncClient(verify=not args.insecure) as client:
        loop_count = 0
        while True:
            loop_count += 1
            sent = 0
            start = time.perf_counter()
            with path.open("rb") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line:
                        continue
                    await _send_event(client, args.url, line, headers)
                    sent += 1
                    await asyncio.sleep(interval)
                    if args.limit and sent >= args.limit:
                        break
            elapsed = time.perf_counter() - start
            print(f"loop #{loop_count}: sent {sent} events in {elapsed:.1f}s")
            if not args.loop:
                return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Replay sample logs to /ingest.")
    parser.add_argument("--file", required=True, help="Path to JSONL of LogEvents.")
    parser.add_argument(
        "--url",
        default="https://localhost",
        help="Base URL of the detector (default: https://localhost).",
    )
    parser.add_argument("--api-key", required=True, help="Bearer token (matches API_KEY in .env).")
    parser.add_argument("--rate", type=int, default=50, help="Events per second.")
    parser.add_argument("--loop", action="store_true", help="Replay forever.")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Allow self-signed TLS (development only).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum events to send per loop (0 = no limit).",
    )
    args = parser.parse_args(argv)

    try:
        return asyncio.run(_replay(args))
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
