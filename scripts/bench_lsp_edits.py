#!/usr/bin/env python3
"""Measure WorkspaceEditApplier.apply_text_edits cost with many edits.

An LSP rename or format operation returns a WorkspaceEdit with one text edit per
occurrence. Applying it resolves each edit's (line, character) position by
splitting the whole document and summing the preceding line lengths, then
rebuilds the whole document once per edit; both are quadratic in edits times
file size. Run this before and after changes to
``kolega_code/services/lsp/edits.py``:

    uv run python scripts/bench_lsp_edits.py
    uv run python scripts/bench_lsp_edits.py --lines 50000 --edits 1000 --repeat 3
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

from kolega_code.services.file_system import LocalFileSystem
from kolega_code.services.lsp.edits import WorkspaceEditApplier


def _median_ms(action, repeat: int) -> float:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        action()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples) * 1000.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lines", type=int, default=10_000)
    parser.add_argument("--edits", type=int, default=500)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.lines <= 0 or args.edits <= 0 or args.repeat <= 0:
        parser.error("--lines, --edits, and --repeat must be positive")
    if args.edits > args.lines:
        parser.error("--edits must not exceed --lines")

    line_text = "value = old_name + 1\n"
    content = line_text * args.lines
    character_start = line_text.index("old_name")
    character_end = character_start + len("old_name")
    step = max(1, args.lines // args.edits)
    edits = tuple(
        {
            "range": {
                "start": {"line": index * step, "character": character_start},
                "end": {"line": index * step, "character": character_end},
            },
            "newText": "new_name",
        }
        for index in range(args.edits)
    )

    applier = WorkspaceEditApplier(Path.cwd(), LocalFileSystem(root_path=Path.cwd()))
    updated = applier.apply_text_edits(content, edits)
    if updated.count("new_name") != args.edits:
        raise SystemExit("benchmark edit set did not apply as expected")

    elapsed_ms = _median_ms(lambda: applier.apply_text_edits(content, edits), args.repeat)
    print(
        f"LSP workspace edit — {args.edits:,} edits over {args.lines:,} lines "
        f"({len(content):,} bytes), median of {args.repeat} runs"
    )
    print(f"  apply_text_edits          {elapsed_ms:9.2f} ms")


if __name__ == "__main__":
    main()
