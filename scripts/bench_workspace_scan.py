#!/usr/bin/env python3
"""Measure the bounded workspace traversal used by LSP language detection.

``scan_workspace_sync`` walks ``**/*`` for every workspace-scoped feature. The
default pattern matches everything, so compiling a pathspec and constructing a
``PurePosixPath`` per entry only adds work to the walk. Run this before and
after changes to ``kolega_code/services/workspace_scan.py``:

    uv run python scripts/bench_workspace_scan.py
    uv run python scripts/bench_workspace_scan.py --files 20000 --repeat 7

All content is synthetic; the tree lives in a temporary directory that is
removed afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import tempfile
import time
from pathlib import Path

from kolega_code.services.lsp.detector import detect_languages
from kolega_code.services.lsp.registry import LspRegistry
from kolega_code.services.workspace_scan import ScanLimits, scan_workspace_sync


def build_tree(root: Path, files: int) -> None:
    packages = max(1, files // 100)
    for package in range(packages):
        directory = root / f"pkg_{package:03d}" / "src"
        directory.mkdir(parents=True)
        for index in range(files // packages):
            (directory / f"mod_{index:03d}.py").write_text("VALUE = 1\n", encoding="utf-8")
    for index in range(50):
        (root / f"top_{index:03d}.json").write_text('{"ok": true}\n', encoding="utf-8")


def _median_ms(action, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        action()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=int, default=4_000)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "workspace"
        root.mkdir()
        build_tree(root, args.files)
        limits = ScanLimits(timeout_seconds=30.0, max_entries=50_000)

        def scan() -> None:
            outcome = scan_workspace_sync(
                root,
                pattern="**/*",
                exclude_directories=frozenset({".git"}),
                limits=limits,
            )
            assert outcome.complete

        scan()  # warm pathspec and filesystem caches
        scan_ms = _median_ms(scan, args.repeat)

        registry = LspRegistry()

        async def detect() -> None:
            report = await detect_languages(root, registry)
            assert report.detected

        asyncio.run(detect())
        detect_times = []
        for _ in range(args.repeat):
            started = time.perf_counter()
            asyncio.run(detect())
            detect_times.append(time.perf_counter() - started)
        detect_ms = statistics.median(detect_times) * 1000.0

        print(f"workspace scan — {args.files:,} files, median of {args.repeat} runs")
        print(f"  scan_workspace_sync (**/*) {scan_ms:9.2f} ms")
        print(f"  detect_languages           {detect_ms:9.2f} ms")


if __name__ == "__main__":
    main()
