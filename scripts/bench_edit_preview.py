#!/usr/bin/env python3
"""Measure how long an edit's inline diff preview blocks the event loop.

Every file-mutating tool call builds a preview payload for the transcript by
diffing the old and new content with ``difflib``.  That happens on the caller's
thread: in the TUI that is the Textual event loop, so a large rewrite stalls
every interaction (and cancellation) for the duration of the diff.  The diff is
computed even though the payload shows at most ``MAX_DIFF_LINES`` rows.

This drives the real ``EditTool.write`` path on a source-shaped large file while
a ticker measures the longest gap between event-loop turns.  The total tool time
is reported too, because moving the work off the loop should not make it slower
in practice.

    uv run python scripts/bench_edit_preview.py
    uv run python scripts/bench_edit_preview.py --lines 8000 --changed 0.5
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import AsyncMock, Mock

from kolega_code.agent.prompt_provider import AgentMode
from kolega_code.agent.tool_backend.edit_tool import EditTool
from kolega_code.config import AgentConfig, ModelConfig, ModelProvider, RateLimitConfig

STATEMENTS = (
    "return self._value",
    "if not items:",
    'raise ValueError(f"unexpected {name!r}")',
    'logger.debug("%s finished in %.2f ms", name, elapsed)',
    "self._cache[path] = baseline",
    "for index, entry in enumerate(entries):",
    'assert definition.input_kind == "json"',
    'with open(path, "r", encoding="utf-8") as handle:',
    "result.append((score, entry))",
    "else:",
)


def _source(lines: int) -> str:
    return "\n".join(f"{STATEMENTS[i % len(STATEMENTS)]}  # {i:06d}" for i in range(lines)) + "\n"


def _rewrite(content: str, changed: float) -> str:
    step = max(1, int(round(1 / changed))) if changed > 0 else 0
    out = []
    for index, line in enumerate(content.splitlines()):
        out.append(f"{line}  # rewritten" if step and index % step == 0 else line)
    return "\n".join(out) + "\n"


def _tool(root: Path) -> tuple[EditTool, Any]:
    connection = AsyncMock()
    caller = Mock()
    caller.agent_name = "bench"
    caller.sub_agent = False
    caller.current_tool_execution_id = "call-1"
    caller.agent_mode = AgentMode.CLI.value
    caller.protected_files = None
    config = AgentConfig(
        anthropic_api_key="test",
        openai_api_key="test",
        long_context_config=ModelConfig(
            provider=ModelProvider.ANTHROPIC, model="test-model", rate_limits=RateLimitConfig()
        ),
        fast_config=ModelConfig(provider=ModelProvider.ANTHROPIC, model="test-model", rate_limits=RateLimitConfig()),
    )
    return EditTool(root, "workspace", str(uuid.uuid4()), connection, config, caller), connection


async def _sample(lines: int, changed: float) -> tuple[float, float]:
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        original = _source(lines)
        (root / "big.py").write_text(original, encoding="utf-8")
        updated = _rewrite(original, changed)
        tool, connection = _tool(root)

        gaps: list[float] = []
        stop = False

        async def ticker() -> None:
            last = time.perf_counter()
            while not stop:
                await asyncio.sleep(0.002)
                now = time.perf_counter()
                gaps.append(now - last)
                last = now

        task = asyncio.create_task(ticker())
        await asyncio.sleep(0.02)
        started = time.perf_counter()
        await tool.write("big.py", updated)
        elapsed = time.perf_counter() - started
        stop = True
        await task
        previews = [call.args[0] for call in connection.broadcast_event.await_args_list]
        if updated != original:
            assert previews and previews[0].event_type == "file_edit_preview"
        assert (root / "big.py").read_text(encoding="utf-8") == updated
        return max(gaps) * 1000, elapsed * 1000


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lines", type=int, default=8000)
    parser.add_argument("--changed", type=float, default=0.5, help="fraction of lines rewritten")
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    results = [await _sample(args.lines, args.changed) for _ in range(args.repeat)]
    gaps = [gap for gap, _ in results]
    totals = [total for _, total in results]
    print(f"{args.lines} lines, {args.changed:.0%} rewritten, {args.repeat} runs")
    print(f"  tool wall       median {statistics.median(totals):8.1f} ms")
    print(
        f"  max loop gap    median {statistics.median(gaps):8.1f} ms   min {min(gaps):8.1f} ms   max {max(gaps):8.1f} ms"
    )


if __name__ == "__main__":
    asyncio.run(main())
