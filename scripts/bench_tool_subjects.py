#!/usr/bin/env python3
"""Measure tool-subject sanitization cost.

Every tool call and tool result sanitizes its display subject for the transcript
(``sanitize_tool_subject``), and its structured display metadata goes through
``sanitize_tool_display``; the producer sanitizes both once more before the event
is emitted. The sanitizer shells out to ``shlex`` twice and inspects every token,
so a long search query or command is re-tokenized on each pass, while a plain
path pays the fixed cost of both passes. A command display redacts every token,
which re-scans the configured and environment secret values unless the caller
snapshots them once.

Run this before and after changing ``kolega_code/tool_subjects.py``:

    uv run python scripts/bench_tool_subjects.py
    uv run python scripts/bench_tool_subjects.py --repeat 15

Workloads are synthetic but shaped like real subjects: paths, short and long
commands, a URL-bearing command, a heredoc, and plain prose at the work-limit
sizes, plus the same shapes through the structured command-display path. "out
chars" and the short digest let a before/after run confirm the output did not
change, not just the timing.
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
from typing import Callable

from kolega_code.tool_subjects import sanitize_tool_display, sanitize_tool_subject

PROSE = "ordinary search words without shell punctuation and more of it "


def _repeat_to(text: str, size: int) -> str:
    return (text * (size // len(text) + 1))[:size]


def _workloads() -> list[tuple[str, str]]:
    return [
        ("path", "src/kolega_code/session/projection.py"),
        ("command", "pytest -q tests/test_tool_subjects.py"),
        ("quoted command", "rg -n 'hello world' src/kolega_code"),
        ("long command", _repeat_to("rg -n 'needle' src --exclude-dir=node_modules ", 1_500)),
        ("url command", _repeat_to("curl https://example.test/path?x=1 --data value ", 2_000)),
        ("heredoc", "cat <<'EOF'\n" + _repeat_to("body line with no secrets\n", 4_000) + "EOF\n"),
        ("plain query 1 KB", _repeat_to(PROSE, 1_024)),
        ("plain query 4 KB", _repeat_to(PROSE, 4_096)),
        ("plain query 16 KB", _repeat_to(PROSE, 16_384)),
    ]


def _median_ms(action: Callable[[], object], *, repeat: int, iterations: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        for _ in range(iterations):
            action()
        samples.append((time.perf_counter() - started) / iterations * 1000.0)
    return statistics.median(samples)


def _display_workloads() -> list[tuple[str, str]]:
    return [
        ("short command", "pytest -q tests/test_tool_subjects.py"),
        ("plain long", _repeat_to("rg -n needle src --exclude-dir=node_modules ", 1_500)),
        ("quoted long", _repeat_to("rg -n 'needle' src --exclude-dir=node_modules ", 1_500)),
        ("heredoc", "cat <<'EOF'\n" + "body line with no secrets\n" * 150 + "EOF\n"),
        ("unicode command", _repeat_to("echo héllo café ✓ ", 1_000)),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=9)
    args = parser.parse_args()

    print(f"{'workload':>18} {'chars':>7} {'out chars':>10} {'digest':>9} {'ms/call':>9}")
    for label, subject in _workloads():
        result = sanitize_tool_subject(subject)
        digest = hashlib.sha256(result.encode("utf-8")).hexdigest()[:8]
        iterations = max(1, min(2_000, 2_000_000 // max(len(subject), 1)))
        elapsed = _median_ms(
            lambda subject=subject: sanitize_tool_subject(subject),
            repeat=args.repeat,
            iterations=iterations,
        )
        print(f"{label:>18} {len(subject):>7} {len(result):>10} {digest:>9} {elapsed:>9.4f}")

    print()
    print(f"{'command display':>18} {'chars':>7} {'out chars':>10} {'digest':>9} {'ms/call':>9}")
    for label, command in _display_workloads():
        value = {"command": command}
        result = str(sanitize_tool_display(value).get("command", ""))
        digest = hashlib.sha256(result.encode("utf-8")).hexdigest()[:8]
        iterations = max(1, min(200, 200_000 // max(len(command), 1)))
        elapsed = _median_ms(
            lambda value=value: sanitize_tool_display(value),
            repeat=args.repeat,
            iterations=iterations,
        )
        print(f"{label:>18} {len(command):>7} {len(result):>10} {digest:>9} {elapsed:>9.4f}")


if __name__ == "__main__":
    main()
