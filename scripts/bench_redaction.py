#!/usr/bin/env python3
"""Measure redact_secrets cost with many credentials in one payload.

A shared artifact or diagnostics payload can hold thousands of credential-shaped
strings. Rebuilding the whole text once per finding makes redaction quadratic in
findings times payload size. Run this before and after changes to
``kolega_code/security/secrets.py``:

    uv run python scripts/bench_redaction.py
    uv run python scripts/bench_redaction.py --count 5000 --repeat 5
"""

from __future__ import annotations

import argparse
import statistics
import time

from kolega_code.security.secrets import redact_secrets

_FINDING_LINE = "export SERVICE_TOKEN=sk-abcdefghijklmnopqrstuvwxyz0123456789 value=ok\n"


def _median_ms(action, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        action()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=2_000)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.count <= 0 or args.repeat <= 0:
        parser.error("--count and --repeat must be positive")

    text = _FINDING_LINE * args.count
    cleaned = redact_secrets(text)
    if "sk-abcdefgh" in cleaned:
        raise SystemExit("benchmark payload was not redacted as expected")

    elapsed_ms = _median_ms(lambda: redact_secrets(text), args.repeat)
    print(f"secret redaction — {args.count:,} findings over {len(text):,} bytes, median of {args.repeat} runs")
    print(f"  redact_secrets            {elapsed_ms:9.2f} ms")


if __name__ == "__main__":
    main()
