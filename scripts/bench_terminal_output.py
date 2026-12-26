#!/usr/bin/env python3
"""Measure TerminalOutputAccumulator throughput on a multi-line terminal stream.

Every PTY read and detached-session poll feeds ``TerminalOutputAccumulator``.
The accumulator enforces a per-line cap, caps the preview head/tail, and spills
complete output; normal short lines that never truncate still pass through the
string-splitting line-capper per chunk. Run this before and after changes to
``kolega_code/services/terminal_buffer.py``:

    uv run python scripts/bench_terminal_output.py
    uv run python scripts/bench_terminal_output.py --megabytes 16 --repeat 5
"""

from __future__ import annotations

import argparse
import statistics
import time

from kolega_code.services.terminal_buffer import TerminalOutputAccumulator

_LOG_LINE = "tests/agent/services/test_terminal_buffer.py::test_headtail_no_truncation PASSED [ 12%]\n"


def _median_ms(action, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        action()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--megabytes", type=int, default=8)
    parser.add_argument("--chunk-bytes", type=int, default=4096)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.megabytes <= 0 or args.chunk_bytes <= 0 or args.repeat <= 0:
        parser.error("--megabytes, --chunk-bytes and --repeat must be positive")

    target = args.megabytes * 1024 * 1024
    encoded_line = _LOG_LINE.encode("utf-8")
    payload = (encoded_line * (target // len(encoded_line) + 1))[:target]
    chunks = [payload[start : start + args.chunk_bytes] for start in range(0, len(payload), args.chunk_bytes)]

    def run() -> None:
        accumulator = TerminalOutputAccumulator(None)
        for chunk in chunks:
            accumulator.append_bytes(chunk)
        accumulator.finalize()
        result = accumulator.read_delta(10_000)
        if accumulator.total_bytes != len(payload) or result.original_token_count <= 0:
            raise SystemExit("benchmark payload was not accumulated as expected")

    elapsed_ms = _median_ms(run, args.repeat)
    throughput = len(payload) / (elapsed_ms / 1000.0) / (1024 * 1024)
    print(
        f"terminal output — {len(payload):,} bytes in {len(chunks):,} chunks of up to {args.chunk_bytes:,}, "
        f"median of {args.repeat} runs"
    )
    print(f"  append + finalize + delta {elapsed_ms:9.2f} ms  ({throughput:6.1f} MiB/s)")


if __name__ == "__main__":
    main()
