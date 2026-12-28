#!/usr/bin/env python3
"""Measure SessionJournal append throughput.

Every recorded session event is JSON-encoded and appended to ``events.jsonl``.
The journal also enforces owner-only permissions on its directory and file.
Run this before and after changing that write path:

    uv run python scripts/bench_session_journal_append.py
    uv run python scripts/bench_session_journal_append.py --events 10000 --repeat 5

All content is synthetic and the journal lives in a temporary directory that is
removed afterwards.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
import time
from pathlib import Path

from kolega_code.cli.session_journal import SessionJournal


def _median_ms(action, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        action()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--events", type=int, default=5_000)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()
    if args.events <= 0 or args.repeat <= 0:
        parser.error("--events and --repeat must be positive")

    def run() -> None:
        with tempfile.TemporaryDirectory() as tmp:
            journal = SessionJournal("bench", Path(tmp) / "session")
            journal.start_epoch("bench")
            payload = {"event": {"type": "assistant_delta", "content": {"text": "x" * 100}}}
            for _ in range(args.events):
                journal.append("ui.assistant_delta", actor="assistant", payload=payload)
            lines = journal.events_path.read_bytes().splitlines()
            if len(lines) != args.events + 1:
                raise SystemExit("benchmark journal did not record every event")

    run()
    elapsed_ms = _median_ms(run, args.repeat)
    rate = args.events / (elapsed_ms / 1000.0)
    print(f"session journal append — {args.events:,} events, median of {args.repeat} runs")
    print(f"  append                    {elapsed_ms:9.2f} ms  ({rate:9.0f} events/s)")


if __name__ == "__main__":
    main()
