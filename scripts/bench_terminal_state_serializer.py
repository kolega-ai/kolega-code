#!/usr/bin/env python3
"""Measure TerminalStateSerializer cost with many output entries.

``serialize_to_model`` walks a terminal's output list newest-first to keep the
most recent bytes under the per-terminal cap. Inserting each retained entry at
the front of a list copies the accumulated result per entry, which is quadratic
in the number of output chunks. Run this before and after changing
``kolega_code/sandbox/serializer.py``:

    uv run python scripts/bench_terminal_state_serializer.py
    uv run python scripts/bench_terminal_state_serializer.py --outputs 80000 --chunk-bytes 3

All content is synthetic and the manager is an in-memory namespace; nothing is
written to disk.
"""

from __future__ import annotations

import argparse
import statistics
import time
from datetime import datetime, timezone
from types import SimpleNamespace

from kolega_code.sandbox.serializer import TerminalStateSerializer


def _median_ms(action, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        action()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outputs", type=int, default=20_000)
    parser.add_argument("--chunk-bytes", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    outputs = [{"type": "stdout", "data": "x" * args.chunk_bytes, "timestamp": now} for _ in range(args.outputs)]
    manager = SimpleNamespace(
        terminals={
            "term1": {
                "created_at": now,
                "cwd": "/workspace",
                "env": {},
                "last_command": "cat build.log",
                "last_command_purpose": "Read the build log",
            }
        },
        outputs={"term1": outputs},
        _default_terminal_id="term1",
    )

    state = TerminalStateSerializer.serialize_to_model(manager, "workspace", "sandbox")
    serialize_ms = _median_ms(
        lambda: TerminalStateSerializer.serialize_to_model(manager, "workspace", "sandbox"),
        args.repeat,
    )
    kept = len(state.outputs["term1"])

    print(
        f"terminal state serializer — {args.outputs:,} outputs of "
        f"{args.chunk_bytes} bytes ({kept:,} retained), median of {args.repeat} runs"
    )
    print(f"  serialize_to_model        {serialize_ms:9.2f} ms")


if __name__ == "__main__":
    main()
